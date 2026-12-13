"""Patch dllm.cpp block control and optionally stage selected GGML expert projections."""

from difflib import unified_diff
from pathlib import Path
import re
import shutil
import subprocess
from textwrap import indent

from clover_offload.paths import NATIVE_DIR
from clover_offload.runtime import instrument

RUNNER = "examples/speculative-self/speculative-self.cpp"
CMAKE = "examples/speculative-self/CMakeLists.txt"
CPU = "ggml/src/ggml-cpu/ggml-cpu.c"
STEP = "common/speculative-self.cpp"
HEADER = "common/speculative-self.h"
KV_HEADER = "src/llama-kv-cache.h"
KV_SOURCE = "src/llama-kv-cache.cpp"
NATIVE = NATIVE_DIR


API = """struct ggml_tensor;
typedef int (*clover_stage_fn)(int, struct ggml_tensor *);
static clover_stage_fn clover_stage = 0;
#ifdef __cplusplus
extern "C"
#endif
void clover_set_stage(clover_stage_fn hook);
#ifdef __cplusplus
extern "C"
#endif
void clover_set_stage(clover_stage_fn hook) { clover_stage = hook; }
"""


def once(source, pattern, edit):
    source, count = re.subn(pattern, edit, source, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"Expected one insertion point for {pattern}, found {count}")
    return source


def patch_cpu(source):
    if "clover_set_stage" in source:
        raise ValueError("Already staged")
    pattern = r"^(\s*)ggml_compute_forward_mul_mat_id\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*;"

    def insert(m):
        indent, params, dst = m.groups()
        return (
            f"{indent}if (!clover_stage || !clover_stage({params}->ith, {dst})) {{\n"
            f"{indent}    ggml_compute_forward_mul_mat_id({params}, {dst});\n{indent}}}"
        )

    return API + once(source, pattern, insert)


def patch_header(source):
    # Keep the original five-argument overload for all other upstream clients.
    declaration = re.search(r"self_spec_round common_self_spec_step\([^;]+\);", source)
    if not declaration:
        raise ValueError("Missing common_self_spec_step declaration")
    overload = once(
        declaration.group(),
        r"penalties = nullptr\);",
        "penalties, clover::BlockState & control, clover::KvProbe & kv);",
    )
    return (
        source.rstrip()
        + "\n\nnamespace clover { class BlockState; class KvProbe; }\n"
        + overload
        + "\n"
    )


def patch_verifier(source):
    """Retain the original CPU/device selector for a single verification pass."""
    source = once(
        source,
        r"auto logits = \[&\]\(int row, bool preview\)",
        "auto logits = [&](int row, bool preview, int global_row = -1)",
    )
    source = once(
        source,
        r"penalties->apply\(adjusted\.data\(\), row, width, preview\);",
        "penalties->apply(adjusted.data(), global_row < 0 ? row : global_row, width, preview);",
    )

    def branch(match):
        original = once(match.group(), r"^    int n = 0;\n", "")
        split = (NATIVE / "verify_chunks.inc").read_text(encoding="utf-8")
        return (
            "    int n = 0;\n    if (control.segmented()) {\n"
            + indent(split, "        ")
            + "    } else {\n"
            + indent(original, "    ")
            + "    }\n"
        )

    source = once(
        source,
        r"^    const bool device_selected = self_decode\([\s\S]*?(?=^    result\.verify_s =)",
        branch,
    )
    return once(
        source,
        r"^    // Keep block\[0\][^\n]*\n    // so trim[^\n]*\n    if \(n \+ 1 < width\) \{",
        "    // Only the decoded suffix needs rollback. Untouched blocks have no KV entries.\n"
        "    if (n + 1 < control.verify_end()) {",
    )


def patch_step(source):
    signature = r"^self_spec_round common_self_spec_step\([^{]+\) \{"

    def overload(match):
        original = match.group()
        return (
            original + "\n    clover::BlockState control(pos);\n    clover::KvProbe kv;\n"
            "    return common_self_spec_step(ctx, pos, pending, opt, penalties, control, kv);\n}\n\n"
            + original.removesuffix(") {")
            + ", clover::BlockState & control, clover::KvProbe & kv) {"
        )

    source = patch_verifier(once(source, signature, overload))
    source = once(
        source,
        r"^    llama_set_n_expert_used\(ctx, 0\);$",
        "    llama_set_n_expert_used(ctx, control.draft_k());\n"
        "    if (control.draft_k() && llama_n_expert_used(ctx) != control.draft_k())\n"
        '        throw std::runtime_error("draft top-k override did not take effect");',
    )
    source = once(
        source,
        r"^    llama_set_n_expert_used\(ctx, opt.verify_experts\);$",
        r"\g<0>" + "\n    if (control.draft_k() && llama_n_expert_used(ctx) != 8)\n"
        '        throw std::runtime_error("verification must restore top-8");',
    )
    # Enter verify only after the non-causal preview has been discarded.
    for anchor, action in (
        (
            "    const int width = opt.width;",
            'if (control.chunk() && !opt.exact) throw std::invalid_argument("chunk verification requires greedy acceptance");\n    '
            "control.draft(pos, width);\n    kv.visit(ctx, control);",
        ),
        ("    result.draft_s = seconds(t);", "control.verify();\n    kv.visit(ctx, control);"),
        ("    result.verify_s = seconds(t);", "control.accept(n, opt.rollback);"),
        ("    result.commit_s = seconds(t);", "control.commit();\n    kv.visit(ctx, control);"),
    ):
        source = once(source, "^" + re.escape(anchor) + "$", anchor + "\n    " + action)
    source = once(
        source,
        r"^([ \t]*)common_self_decode\(ctx, \{ block\.begin\(\),",
        r"\1kv.visit(ctx, control);\n\g<0>",
    )
    return '#include "kv_probe.h"\n' + source


def patch_control(source):
    edits = [
        (
            r"^([ \t]*)common_params params;",
            r'\1if (argc == 2 && std::string(argv[1]) == "--clover-control-check") {\n'
            r"\1    clover::check_block_control();\n\1    clover::check_kv_cells();\n\1    return 0;\n\1}\n\g<0>",
        ),
        (
            r"^([ \t]*)bool done = emit\(pending\);",
            r'\1clover::BlockState control(pos, env_int("CLOVER_VERIFY_CHUNK", 0), env_int("CLOVER_DRAFT_K", 0));\n'
            r"\1if (control.draft_k() && (!width || !exact || verify_experts != 8))\n"
            r'\1    throw std::invalid_argument("draft top-k requires speculative greedy decoding with top-8 verification");\n'
            r'\1clover::KvProbe kv(std::getenv("CLOVER_KV"));\n\g<0>',
        ),
        (
            r"^([ \t]*)if \(common_self_decode\(ctx, \{ pending \},",
            r"\1control.ar(pos);\n\1kv.visit(ctx, control);\n\g<0>",
        ),
        (
            r"^([ \t]*)done = emit\(pending\);",
            r"\1control.commit();\n\1kv.visit(ctx, control);\n\g<0>",
        ),
        (
            r"common_self_spec_step\(ctx, pos, pending, opt, &penalties\);",
            "common_self_spec_step(ctx, pos, pending, opt, &penalties, control, kv);",
        ),
        (
            r'^([ \t]*)\{\s*"accepted_lengths"\s*,\s*accepted_lengths\s*\},',
            r'\1{ "draft_k", control.draft_k() },\n'
            r'\1{ "committed_prefix", control.prefix() },\n'
            r'\1{ "verification", {{"chunk",control.reported_chunk()}, {"calls",control.stats().calls},\n'
            r'\1     {"rows",control.stats().rows}, {"replay_rows",control.stats().replay_rows},\n'
            r'\1     {"trimmed_rows",control.stats().trimmed_rows}} },\n'
            r'\1{ "kv", {{"mode",kv.mode()}, {"checks",kv.checks}, {"windows",kv.windows},\n'
            r'\1         {"eligible_bytes",kv.eligible_bytes}, {"hinted_bytes",kv.hinted_bytes()}} },\n\g<0>',
        ),
    ]
    for pattern, replacement in edits:
        source = once(source, pattern, replacement)
    return '#include "kv_probe.h"\n#include "block_check.h"\n#include "kv_check.h"\n' + source


def patch_runner(source):
    if 'include "stage_check.h"' in source:
        raise ValueError("Already staged")
    source = patch_control(source)
    edits = [
        (
            r"^([ \t]*)common_params params;",
            r'\1if (argc == 3 && std::strcmp(argv[1], "--clover-layout") == 0) {\n'
            r"\1    clover::stage::print_layout(argv[2]);\n\1    return 0;\n\1}\n"
            r'\1if (argc == 2 && std::strcmp(argv[1], "--clover-check") == 0) {\n'
            r"\1    common_init();\n\1    llama_backend_init();\n"
            r"\1    clover::stage::self_test();\n\1    llama_backend_free();\n"
            r"\1    return 0;\n\1}\n\g<0>",
        ),
        (
            r"^([ \t]*)params\.warmup\s*=\s*false;",
            r"\g<0>\n\1params.no_op_offload = true;\n\1params.no_extra_bufts = true;",
        ),
        (
            r"^([ \t]*)std::ofstream results;",
            r"\1clover::stage::Session stage_session;\n\1std::ofstream results;",
        ),
        (
            r"^([ \t]*)llama_memory_clear\(llama_get_memory\(ctx\), true\);",
            r"\1clover::stage::Session::begin_request();\n\g<0>",
        ),
        (
            r"^([ \t]*)if \(common_self_decode\(ctx, \{ pending \},",
            r"\1clover::stage::Session::begin_round(control);\n\g<0>",
        ),
        (
            r"^([ \t]*)const auto round = common_self_spec_step\(ctx, pos, pending, opt, &penalties, control, kv\);",
            r"\1clover::stage::Session::begin_round(control);\n"
            r"\1auto step_opt = opt;\n"
            r"\1step_opt.width = clover::stage::Session::step_width(opt.width, limit - int(generated.size()), control);\n"
            r"\1const auto round = common_self_spec_step(ctx, pos, pending, step_opt, &penalties, control, kv);",
        ),
        (
            r"^([ \t]*)drafted\s*\+=\s*width\s*-\s*1;",
            r"\1clover::stage::Session::end_step(step_opt.width, n);\n\1drafted += step_opt.width - 1;",
        ),
        (
            r'^([ \t]*)\{\s*"accepted_lengths"\s*,\s*accepted_lengths\s*\},',
            r'\1{ "stage_rounds", clover::stage::Session::round_log() },\n'
            r'\1{ "stage", clover::stage::Session::finish_request() },\n\g<0>',
        ),
    ]
    for pattern, replacement in edits:
        source = once(source, pattern, replacement)
    return '#include "stage_check.h"\n' + source


def patch_kv_header(source):
    return once(
        source,
        r"^    uint32_t get_n_stream\(\) const;$",
        r"\g<0>\n    size_t clover_visit(int prefix, bool hint) const;",
    )


def patch_kv_source(source):
    if "llama_kv_cache::clover_visit" in source:
        raise ValueError("KV probe already installed")
    return source.rstrip() + "\n\n" + (NATIVE / "kv_cache.inc").read_text(encoding="utf-8")


def paths(cpu_control):
    runner = (RUNNER,) if cpu_control else (RUNNER, CMAKE, CPU)
    return (*runner, STEP, HEADER, KV_HEADER, KV_SOURCE)


def audit(checkout, cpu_control=False):
    """Check committed upstream source, even if its working tree is instrumented."""

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(checkout), *args], text=True, encoding="utf-8"
        )

    commit = git("rev-parse", "HEAD").strip()
    runner = git("show", commit + ":" + RUNNER)
    if cpu_control:
        patch_control(runner)
    else:
        check_hooks(runner, git("show", commit + ":" + CPU))
    patch_step(git("show", commit + ":" + STEP))
    patch_header(git("show", commit + ":" + HEADER))
    patch_kv_header(git("show", commit + ":" + KV_HEADER))
    patch_kv_source(git("show", commit + ":" + KV_SOURCE))
    print(f"{commit}  dllm.cpp patch anchors matched (cpu_control={cpu_control})")
    return commit


def preview(source, root, cpu_control=False):
    """Export only affected files without touching the source checkout."""
    commit = audit(source, cpu_control)
    before = {
        path: subprocess.check_output(["git", "-C", str(source), "show", f"{commit}:{path}"])
        for path in paths(cpu_control)
    }
    render(before, root, commit, cpu_control)


def render(before, root, commit, cpu_control=False):
    root.mkdir(parents=True, exist_ok=False)
    for path, data in before.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    install(root, cpu_control)
    diff = []
    for target in sorted(
        root.rglob("*"),
        key=lambda p: (p.relative_to(root).as_posix().lower(), p.relative_to(root).as_posix()),
    ):
        if not target.is_file():
            continue
        path = target.relative_to(root).as_posix()
        old = "a/" + path if path in before else "/dev/null"
        original = before.get(path, b"").decode("utf-8").splitlines(keepends=True)
        after = target.read_text(encoding="utf-8").splitlines(keepends=True)
        for line in unified_diff(original, after, old, "b/" + path):
            diff.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    filename = "dllm-control.patch" if cpu_control else "dllm-stage.patch"
    (root / filename).write_text("".join(diff), encoding="utf-8", newline="\n")
    (root / "revision.txt").write_text(commit + "\n", encoding="ascii")


def check_hooks(runner, cpu):
    """Source compatibility only. The upstream decoder and CPU fallback must survive."""
    for edit in (instrument.instrument, instrument.adaptive, patch_runner):
        result = edit(runner)
        if result.count("common_self_spec_step(") != 1 or "common_init_from_params(" not in result:
            raise ValueError(f"{edit.__name__}: unexpected dllm.cpp inference entry points")
    patch_cpu(cpu)


def install(checkout, cpu_control=False):
    example = checkout / "examples/speculative-self"
    edits = {
        RUNNER: patch_control if cpu_control else patch_runner,
        STEP: patch_step,
        HEADER: patch_header,
        KV_HEADER: patch_kv_header,
        KV_SOURCE: patch_kv_source,
    }
    copies = {
        "block_state.h": checkout / "common",
        "kv_probe.h": checkout / "common",
        "kv_window.h": checkout / "src",
        "block_check.h": example,
        "kv_check.h": example,
    }
    if not cpu_control:
        edits[CPU] = patch_cpu
        edits[CMAKE] = patch_cmake
        for name in (
            "expert_cache.h",
            "width_policy.h",
            "offload_policy.h",
            "chunk_policy.h",
            "file_cache.h",
            "routed_batch.h",
            "ggml_stage.h",
            "stage_check.h",
        ):
            copies[name] = example
    # Resolve every anchor before modifying the checkout.
    patched = {
        checkout / path: edit((checkout / path).read_text(encoding="utf-8"))
        for path, edit in edits.items()
    }
    for path, text in patched.items():
        path.write_text(text, encoding="utf-8", newline="\n")
    for name, dest in copies.items():
        shutil.copyfile(NATIVE / name, dest / name)


def patch_cmake(source):
    return (
        source
        + """
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
set_property(TARGET llama-speculative-self APPEND PROPERTY LINK_LIBRARIES CUDA::cudart Threads::Threads)
"""
    )
