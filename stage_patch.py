"""Install a single CPU dispatch hook into a separate static dllm.cpp checkout."""

from difflib import unified_diff
from pathlib import Path
import re
import shutil
import subprocess

import instrument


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


def patch_runner(source):
    if 'include "stage_check.h"' in source:
        raise ValueError("Already staged")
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
            r"\1clover::stage::Session::begin_round(false);\n\g<0>",
        ),
        (
            r"^([ \t]*)const auto round = common_self_spec_step\(ctx, pos, pending, opt, &penalties\);",
            r"\1clover::stage::Session::begin_round(true);\n"
            r"\1auto step_opt = opt;\n"
            r"\1step_opt.width = clover::stage::Session::step_width(opt.width, limit - int(generated.size()));\n"
            r"\1const auto round = common_self_spec_step(ctx, pos, pending, step_opt, &penalties);",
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


def audit(checkout):
    """Check committed upstream source, even if its working tree is instrumented."""

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(checkout), *args], text=True, encoding="utf-8"
        )

    commit = git("rev-parse", "HEAD").strip()
    runner = git("show", commit + ":examples/speculative-self/speculative-self.cpp")
    cpu = git("show", commit + ":ggml/src/ggml-cpu/ggml-cpu.c")
    check_hooks(runner, cpu)
    print(f"{commit}  trace, adaptive, staged runner and CPU dispatch anchors matched")
    return commit


def preview(source, root):
    """Export only affected files and an apply-ready patch without touching the checkout."""
    commit = audit(source)
    before = {}
    for path in (
        "examples/speculative-self/speculative-self.cpp",
        "examples/speculative-self/CMakeLists.txt",
        "ggml/src/ggml-cpu/ggml-cpu.c",
    ):
        data = subprocess.check_output(["git", "-C", str(source), "show", f"{commit}:{path}"])
        before[path] = data.decode("utf-8").splitlines(keepends=True)
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    install(root)
    diff = []
    for target in sorted(root.rglob("*")):
        if not target.is_file():
            continue
        path = target.relative_to(root).as_posix()
        old = "a/" + path if path in before else "/dev/null"
        after = target.read_text(encoding="utf-8").splitlines(keepends=True)
        for line in unified_diff(before.get(path, []), after, old, "b/" + path):
            diff.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    (root / "dllm-stage.patch").write_text("".join(diff), encoding="utf-8", newline="\n")
    (root / "revision.txt").write_text(commit + "\n", encoding="ascii")


def check_hooks(runner, cpu):
    """Source compatibility only. The upstream decoder and CPU fallback must survive."""
    for edit in (instrument.instrument, instrument.adaptive, patch_runner):
        result = edit(runner)
        if result.count("common_self_spec_step(") != 1 or "common_init_from_params(" not in result:
            raise ValueError(f"{edit.__name__}: unexpected dllm.cpp inference entry points")
    patch_cpu(cpu)


def install(checkout):
    example = checkout / "examples/speculative-self"
    runner = example / "speculative-self.cpp"
    cpu = checkout / "ggml/src/ggml-cpu/ggml-cpu.c"
    cmake = example / "CMakeLists.txt"
    patched = patch_runner(runner.read_text(encoding="utf-8"))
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
        shutil.copyfile(Path(__file__).parent / "native" / header, example / header)
    runner.write_text(patched, encoding="utf-8")
    cpu.write_text(dispatch, encoding="utf-8")
    cmake.write_text(build, encoding="utf-8")
