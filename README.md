# Clover Offload (`v13`)

单张消费级 GPU（如 RTX 3090 / 4090）上的 **Clover 混合扩散语言模型（Hybrid Block-Diffusion MoE）** 块级推理控制面、分层专家/KV 卸载与离线回放工具包。

> 当前代码里程碑为 **`v13`**：在保持 Verify、因果前缀回放与 AR 使用 Top-8 的前提下，支持在非因果 Draft 阶段单独降低 MoE Top-K（`CLOVER_DRAFT_K`），评估专家搬运成本与接受率之间的盈亏平衡。

---

## 目录结构

| 路径 | 职责 |
| --- | --- |
| `clover_offload/runtime/` | 上游 `dllm.cpp` 插桩（`instrument`）、补丁注入（`stage_patch`）、基准测试（`bench`）、GPU/CPU 编排（`deploy`、`stage`） |
| `clover_offload/models/` | 专家缓存容量规划（`allocation`）、PCIe/复制代价模型（`offload`）、主机缓存（`storage`）与宽度先验（`widths`） |
| `clover_offload/studies/` | 对比实验调度与结果校验（`report`、`draft_study`、`chunk_study`、`width_study`、`verify_study`、`kv_study`） |
| `clover_offload/replay/` | 确定性合成路由生成（`demo`）及各阶段离线回放与绘图工具（`draft_replay`、`reuse`、`io_replay`、`charts` 等） |
| `clover_offload/cli.py` | 统一命令行入口：`python -m clover_offload <command> ...` |
| `native/` | C++17 核心调度/缓存/KV 检查头、CUDA 带宽检查与独立 `CMakeLists.txt` 单测 |
| `patches/` | 面向锁定版 `dllm.cpp` 生成的参考补丁（`dllm-control.patch`、`dllm-stage.patch`） |
| `data/` | 固定测试题集（`prompts.jsonl`） |
| `examples/` | 合成参数配置与离线验证基线表 |
| `tests/` | Python 单元测试与上游补丁一致性夹具（133 项测试） |
| `docs/` | 实验方案、实测后决策树与 `v1`–`v13` 历史说明 |

---

## 快速开始（无 GPU 本机验证）

在仓库根目录（Python 3.11+）运行：

```bash
# 1. 运行全部 Python 单元测试（133 项）
python -B -m unittest discover -s tests

# 2. 编译并运行纯 C++17 原生控制面/缓存单元测试（需 GCC/Clang/MSVC + CMake）
cmake -S native -B build-native -G Ninja
cmake --build build-native
ctest --test-dir build-native --output-on-failure

# 3. 查看统一 CLI 帮助与 v13 离线降 K 回放示例
python -B -m clover_offload --help
python -B -m clover_offload draft-replay --demo --out runs/draft-demo

# 4. 审计上游 dllm.cpp 源码补丁锚点（需先克隆到 build-clover/trace）
python -B -m clover_offload stage audit --source build-clover/trace
```

可选安装为可编辑包（安装后可直接使用 `clover-offload` 命令）：

```bash
pip install -e .
```

---

## Linux 单卡 GPU 实测流程（`v13`）

在具备 CUDA 的 Linux 环境按顺序执行（正式实验去掉两处 `--smoke` 并使用新输出目录）：

```bash
# 1. 准备 token 化请求并采集真实 MoE 路由轨迹（--fetch 允许自动下载缺失 GGUF）
python -B -m clover_offload deploy all --stage-trace 8 --trace-ar --fetch --smoke --out runs/v13-inputs

# 2. 注入 CUDA staging 补丁并编译 llama-speculative-self
python -B -m clover_offload stage build --source build-clover/trace --checkout build-clover/stage-v13

# 3. 实测 Draft Top-K = 2, 4, 6 对照 AR 与 Top-8 Draft
python -B -m clover_offload stage run --checkout build-clover/stage-v13 --routes runs/v13-inputs/routes \
    --width 8 --layers 0 1 --cache-mib 48 --dram-mib 256 --draft-k 2 4 6 --smoke --out runs/check-v13

# 4. 校验输出一致性与汇总加速比/权重搬运字节
python -B -m clover_offload stage report runs/check-v13
```

---

## 文档导航

* [Clover_Offload_Plan.md](docs/Clover_Offload_Plan.md) — 单卡块级推理与分层存储总体实验方案
* [Post_Measurement_Plan.md](docs/Post_Measurement_Plan.md) — 单卡实测后数据验收闸门、四象限分支决策与双线演进计划（`dllm.cpp` Hybrid Offload / `Diffulex` C++ 控制面与 KV Prefetch）
* [CHANGELOG_v1_v13.md](docs/CHANGELOG_v1_v13.md) — `v1` 至 `v13` 完整实验迭代说明与合成回放细节
