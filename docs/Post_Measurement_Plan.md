# Clover 单卡实测后决策与双线演进计划

> 本文档衔接 [Clover_Offload_Plan.md](./Clover_Offload_Plan.md) 与 `v13` 实验设计，约定拿到真实单卡 GPU 实测数据后的验收门槛、分支决策与双线代码质量演进路线。

## 核心研究问题

在端侧或单张消费级 GPU（如 RTX 3090 / 4090 24 GB + 主存 + 本地 NVMe）等显存受限、需做 DRAM / SSD 分层卸载（Offload）与 KV 预取的场景下，**块粒度推理（Block Diffusion / Multi-Block Diffusion）相对传统 token 粒度自回归（AR）究竟有哪些真实优势与系统边界？**

---

## 阶段 0：数据验收闸门（拿到实测结果后的第一件事）

跑完 Linux 单卡的 A–D 基线矩阵与 `v13`（`--draft-k 2 4 6`）实验后，必须先通过以下三项校验，未通过前不采信加速比：

1. **输出一致性闸门**：核对 `draft_pairs.csv` 中每一行的 `valid == True`、`first_difference == None`（逐请求严格对齐第 0 次 greedy AR 与 Top-8 Draft）。出现分歧时立即排查恢复/回放路径或数值误差，禁止将不一致配置计入无损结果。
2. **瓶颈占比核算**：结合 `draft_summary.csv` 的 `tok_s`、`draft_s`、`verify_s`、`commit_s` 与 `wait_us_per_token`，核算 **I/O 等待占端到端每 token 解码时间的比例**，并拆分 `draft_bytes_per_token`、`verify_bytes_per_token`、`replay_bytes_per_token`。
3. **离线-真机对齐校验**：将真机采集的 `routes/` 回灌 `draft_replay` 与 `reuse`，确认离线 LRU / 载入计数模型能够复现真机的专家载入排序与相对趋势。

---

## 阶段 1：四象限诊断与分支决策树

根据实测落入的具体象限直接选择后续动作：

### 情景 A：降 Draft Top-K 有效，且搬运确实是主要瓶颈
* **触发条件**：存在 `K ∈ {2, 4, 6}` 使 `acceptance` / `decoded_per_round` 降幅可控，`weight_bytes_per_token` 显著低于 `draft-8`（逼近或低于 `ar`），`speedup_vs_full > 1.05`，且 I/O 等待占比 ≥ 5%。
* **后续动作（推进 `v14` 主线落地）**：
  1. 将 `v13` 离线回放已验证有效的 **`prefer_hits`（Draft 阶段优先选择已驻留设备槽的专家）** 真正实现进 C++/CUDA 路径，重点检验其对真实 `acceptance` 的影响。
  2. 从 `--layers 0 1` 扩展到全 40 层及全部 MoE 投影权重，扫描 25% / 50% / 75% 专家驻留预算，绘制相对强 AR 基线的真实显存拐点曲线。
  3. 在最优 `draft_k` 上逐项消融叠加分段验证（chunked verify）、`first-tile` 预取与 `rollback=1` 快速路径（每次均复核输出一致性）。
  4. 将测试集扩至数学 / 代码 / 对话每类 50 条独立请求，报告配对 bootstrap 95% 置信区间以及非零输出间隔 P95。

### 情景 B：搬运确实下降，但接受率掉得过多导致端到端变慢
* **触发条件**：`draft_bytes_per_token` 明显下降，但 `acceptance` 塌方引起 `rounds` 激增、Verify 与 Replay 开销反弹，`speedup_vs_full < 1.0`。
* **后续动作（改为自适应 K / 宽度策略）**：
  1. **层自适应 K（Layer-wise Draft K）**：统计各层路由集中度与接受率敏感度，首尾与高敏感层维持 Top-6/8，仅对冗余层降 K。
  2. **按近期接受长度动态选 K 与块宽 `W`**：高接受率段落放宽块宽或降低 K，低接受率段落自动回退到高 K / 窄块。
  3. 重点评估 **K=6 + `prefer_hits`**，在保住接受率的前提下靠降低缓存驱逐抖动省流量。

### 情景 C：搬运与接受率均正常，但端到端几乎无提速
* **触发条件**：`weight_bytes_per_token` 下降显著，但 `speedup_vs_ar` / `speedup_vs_full` 提升不足 5%，且 `wait_us_per_token` 占端到端时间 < 5%。
* **后续动作（重新定位真瓶颈）**：
  1. 排除“仅 stage 少数层被其余层稀释”的影响——扩到全层再测一遍；
  2. 若全层卸载下等待占比仍 < 5%，拆解 `draft_s` / `verify_s` / `commit_s` 与 GPU/CPU profile，将优化转向计算算子、小 batch kernel 启动或状态快照/回滚开销（如启用 `rollback=1`、减少重放行数）。

### 情景 D：触及止损门槛（分块自投机卸载整体打不过强 AR 基线）
* **触发条件**：A–D 基线矩阵中 `(D/C)/(B/A) ≤ 1`，且在真实内存预算下相对强基线（静态热门放置 / LRU AR）提速仍不足 10%（参见 [Clover_Offload_Plan.md](./Clover_Offload_Plan.md) 的止损门槛）。
* **后续动作（优雅收口主线 + 切换支线）**：
  1. **保留负结果并定稿定量边界报告**：用真实数据给出“Verify 跨 token 复用收益”与“非因果 Draft 额外专家膨胀”的盈亏平衡点（`draft_break_even`）。
  2. **转向支线 1 — 长上下文 KV 分层与双缓冲**：将上下文拉至 16K / 32K / 64K，保持 30 层 BD-GDN 递归状态常驻显存，针对 10 层全注意力 KV 评测按需同步、提前 1–2 层双缓冲与跨轮复用页。
  3. **转向支线 2 — Diffulex MultiBD 与 C++ 控制面**：在 `SJTU-DENG-Lab/Diffulex` 上推进 C++ 控制面与 KV Prefetch。

---

## 阶段 2：双线并进架构与工程化要求

两条研究路线在实验周期上错峰推进，**代码质量按可直接做代码评审 / 合入上游仓库的标准执行**：

### 路线 A：`dllm.cpp` + Clover Hybrid Model Offload
* **定位**：探索混合架构（BD-GDN + 全注意力 + MoE）在单卡显存受限下的专家与 KV 联合分层卸载。
* **工程化迁移**：在实测确定长期主攻方向（专家缓存或 KV 预取）后，**停止用正则脚本往上游源码硬插 `.inc` 片段**，改为维护干净的 `dllm.cpp` fork 分支 + 独立 C++ 模块与 `CMakeLists.txt`。
* **扩展维度**（仅在阶段 1 拿到正收益或切入长上下文 KV 线后展开）：
  * 专家槽位与 10 层全注意力 KV 页的统一显存预算分配；
  * VRAM ↔ Host DRAM ↔ 本地 NVMe SSD 三层存储（显式限制 `dram_mib`，冷启动与稳态分报，核对进程与块设备真实物理读字节，排除 OS Page Cache 干扰）。

### 路线 B：`Diffulex` + `DeepInfer` 风格 C++17 控制面 + MBD + KV Prefetch
* **定位**：面向 `SJTU-DENG-Lab/Diffulex` 实验平台的高工程质量产出，验证多块并行解码（MultiBD）在控制面开销与 **KV Prefetch** 上相对逐 token 调度的独特优势（不依赖大算力资源）。
* **推进步骤**：
  1. **源码研读与接口设计（无卡可完成）**：精读 `SJTU-DENG-Lab/Diffulex`（Block Buffer、MultiBD 状态机、Paged KV 与 `preempt-rebuild`）与 `deepseek-ai/DeepInfer/csrc/engine/scheduler.hpp`，明确 C++ 控制面与 Python/Triton 前向的 FFI 边界（单步尽量只跨一次边界）。
  2. **高标准 C++17 实现与离线对拍（本机 GCC + CMake + Ninja）**：
     * 独立工程骨架，开启 `-Wall -Wextra -Werror`；
     * 强类型 ID（`ReqId` / `BlockId` / `PageId`）、显式块状态机（`Dummy` / `Active` / `ToCache` / `InCache`）与不变量断言；
     * 完整可回放单测：覆盖乱序完成、EOS 截断、抢占与取消、前缀复用、空槽与 KV 页耗尽，并与 Diffulex Python 调度器做逐步状态/页表一致性对拍；
     * **KV Prefetch 计划器**：利用 MultiBD 已知未来活跃块与待写入块状态转移的特性，每步输出 `(prefetch_pages, evict_pages, writeback_pages)` 清单。
  3. **单卡实测验证**：在单张 3090/4090 上用 SDAR / MBD-SDAR 实测控制面加速与受限显存 + 长上下文（4K / 16K / 32K）下的双缓冲 KV Prefetch 收益。

---

## 阶段 3：代码质量规范、Git 归档与最终交付

* **Git 归档**：每轮正式上卡实验打独立 Git tag（如 `exp-v13-gpu-baseline`、`v14-prefer-hits`）；小体积汇总表（`draft_summary.csv`、`stage_comparison.csv`、硬件与环境记录 `gpu.txt` / `cpu.txt` / `commit.txt`）可随实验报告入库，大体积原始 trace 保留在 `.gitignore` 覆盖的 `runs/` 下。
* **最终交付清单**：
  1. 主对照表（AR vs Top-8 self vs 最优策略，按任务分报吞吐、TTFT、P95 非零输出间隔与 95% CI）；
  2. 显存预算 / 上下文长度拐点曲线与离线回放校准误差；
  3. 逐项消融表与典型失败案例；
  4. 清晰可复现的模块入口、固定上游 commit hash 及干净的 C++/Python 工程实现。
