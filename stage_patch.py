"""Install a single CPU dispatch hook into a separate static dllm.cpp checkout."""

from pathlib import Path
import re
import shutil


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
            r"^([ \t]*)const auto round = common_self_spec_step\(",
            r"\1clover::stage::Session::begin_round(true);\n\g<0>",
        ),
        (
            r'^([ \t]*)\{\s*"accepted_lengths"\s*,\s*accepted_lengths\s*\},',
            r'\1{ "stage", clover::stage::Session::finish_request() },\n\g<0>',
        ),
    ]
    for pattern, replacement in edits:
        source = once(source, pattern, replacement)
    return '#include "stage_check.h"\n' + source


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
        "file_cache.h",
        "routed_batch.h",
        "ggml_stage.h",
        "stage_check.h",
    ):
        shutil.copyfile(Path(__file__).parent / "native" / header, example / header)
    runner.write_text(patched, encoding="utf-8")
    cpu.write_text(dispatch, encoding="utf-8")
    cmake.write_text(build, encoding="utf-8")
