"""Patch dllm.cpp block control and optionally stage selected GGML expert projections."""

from difflib import unified_diff
from pathlib import Path
import re
import shutil
import subprocess

import instrument

RUNNER = "examples/speculative-self/speculative-self.cpp"
CMAKE = "examples/speculative-self/CMakeLists.txt"
CPU = "ggml/src/ggml-cpu/ggml-cpu.c"
STEP = "common/speculative-self.cpp"
HEADER = "common/speculative-self.h"
NATIVE = Path(__file__).parent / "native"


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
        declaration.group(), r"penalties = nullptr\);", "penalties, clover::BlockState & control);"
    )
    return source.rstrip() + "\n\nnamespace clover { class BlockState; }\n" + overload + "\n"


def patch_step(source):
    signature = r"^self_spec_round common_self_spec_step\([^{]+\) \{"

    def overload(match):
        original = match.group()
        return (
            original + "\n    clover::BlockState control(pos);\n"
            "    return common_self_spec_step(ctx, pos, pending, opt, penalties, control);\n}\n\n"
            + original.removesuffix(") {")
            + ", clover::BlockState & control) {"
        )

    source = once(source, signature, overload)
    # Enter verify only after the non-causal preview has been discarded.
    for anchor, action in (
        ("    const int width = opt.width;", "control.draft(pos, width);"),
        ("    result.draft_s = seconds(t);", "control.verify();"),
        ("    result.verify_s = seconds(t);", "control.accept(n, opt.rollback);"),
        ("    result.commit_s = seconds(t);", "control.commit();"),
    ):
        source = once(source, "^" + re.escape(anchor) + "$", anchor + "\n    " + action)
    return '#include "block_state.h"\n' + source


def patch_control(source):
    edits = [
        (
            r"^([ \t]*)common_params params;",
            r'\1if (argc == 2 && std::string(argv[1]) == "--clover-control-check") {\n'
            r"\1    clover::check_block_control();\n\1    return 0;\n\1}\n\g<0>",
        ),
        (r"^([ \t]*)bool done = emit\(pending\);", r"\1clover::BlockState control(pos);\n\g<0>"),
        (r"^([ \t]*)if \(common_self_decode\(ctx, \{ pending \},", r"\1control.ar(pos);\n\g<0>"),
        (r"^([ \t]*)done = emit\(pending\);", r"\1control.commit();\n\g<0>"),
        (
            r"common_self_spec_step\(ctx, pos, pending, opt, &penalties\);",
            "common_self_spec_step(ctx, pos, pending, opt, &penalties, control);",
        ),
        (
            r'^([ \t]*)\{\s*"accepted_lengths"\s*,\s*accepted_lengths\s*\},',
            r'\1{ "committed_prefix", control.prefix() },\n\g<0>',
        ),
    ]
    for pattern, replacement in edits:
        source = once(source, pattern, replacement)
    return '#include "block_check.h"\n' + source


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
            r"^([ \t]*)const auto round = common_self_spec_step\(ctx, pos, pending, opt, &penalties, control\);",
            r"\1clover::stage::Session::begin_round(control);\n"
            r"\1auto step_opt = opt;\n"
            r"\1step_opt.width = clover::stage::Session::step_width(opt.width, limit - int(generated.size()));\n"
            r"\1const auto round = common_self_spec_step(ctx, pos, pending, step_opt, &penalties, control);",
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


def paths(cpu_control):
    return (RUNNER, STEP, HEADER) if cpu_control else (RUNNER, CMAKE, CPU, STEP, HEADER)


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
    for target in sorted(root.rglob("*")):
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
    runner = example / "speculative-self.cpp"
    cpu = checkout / "ggml/src/ggml-cpu/ggml-cpu.c"
    cmake = example / "CMakeLists.txt"
    step = checkout / STEP
    header = checkout / HEADER
    patch = patch_control if cpu_control else patch_runner
    patched = patch(runner.read_text(encoding="utf-8"))
    body = patch_step(step.read_text(encoding="utf-8"))
    declaration = patch_header(header.read_text(encoding="utf-8"))
    shutil.copyfile(NATIVE / "block_state.h", header.with_name("block_state.h"))
    shutil.copyfile(NATIVE / "block_check.h", example / "block_check.h")
    header.write_text(declaration, encoding="utf-8", newline="\n")
    step.write_text(body, encoding="utf-8", newline="\n")
    runner.write_text(patched, encoding="utf-8", newline="\n")
    if cpu_control:
        return
    dispatch = patch_cpu(cpu.read_text(encoding="utf-8"))
    build = (
        cmake.read_text(encoding="utf-8")
        + """
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
set_property(TARGET llama-speculative-self APPEND PROPERTY LINK_LIBRARIES CUDA::cudart Threads::Threads)
"""
    )
    for header in (
        "expert_cache.h",
        "width_policy.h",
        "offload_policy.h",
        "file_cache.h",
        "routed_batch.h",
        "ggml_stage.h",
        "stage_check.h",
    ):
        shutil.copyfile(NATIVE / header, example / header)
    cpu.write_text(dispatch, encoding="utf-8")
    cmake.write_text(build, encoding="utf-8")
