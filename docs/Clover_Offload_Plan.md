# Clover 在单卡上的块级推理与分层存储实验

**研究问题**　同一份 Clover 权重、相同的输出规则和内存预算下，分块起草与验证能否降低每个最终输出 token 的搬运量和等待时间？显存、带宽、上下文长度、任务类型或接受率在哪个范围会使结论反转？

**实验状态**　2026-12-12 制定。以下给出执行方案、对照组和停止条件。没有填入任何未经测量的性能数据。建议先用一张 24 GB RTX 3090 或 4090、64 GB 主存和本地 NVMe。第一轮固定单请求，无需训练。

## 1　先分清三种解码过程

| 过程 | 一轮做什么 | 应计入的成本 |
|---|---|---|
| Clover AR | 按因果顺序输出下一个 token | 逐步读取权重、状态和历史 KV |
| Clover self | 同一个模型先并行提议多个位置，再因果验证，保留连续通过的前缀 | 起草、验证、保存和恢复状态、提交、拒绝后浪费的工作 |
| Diffulex MultiBD | 同时维护多个连续块，允许已完成块写缓存时后续块继续去噪 | 活动块数、无效槽、每轮去噪与 KV 写入 |

Clover 的 self 宽度含一个待处理 token。宽度 16 对应最多 15 个候选，实际产出以输出流为准。Diffulex 的单块长度和并行块数量是两个独立变量。不能把调宽 Clover 的草稿当成已经实现 MultiBD。

Clover 共有 40 层，每 3 层 BD-GDN 后接 1 层全注意力。30 层的历史主要由递归状态与卷积历史表示，10 层的全注意力有按长度增长的 KV。每层还有一个共享专家和 256 个路由专家。起草使用块级候选专家集合，再做逐位置选择，因果验证使用逐 token 路由。两次专家集合有多大交集是要测的问题。

只估算全注意力 K、V，双字节存储时每 token 为 10 × 2 × 2 × 256 × 2 = 20 KiB。4K、32K、128K 分别约 80 MiB、640 MiB、2.5 GiB。实际另有状态快照、激活、权重和工作区。按已分配缓存与实际有效长度分别记录，避免把预分配当成已访问流量。

## 2　第一天的最小对照

在 Linux + CUDA 环境运行。以下使用官方 standalone runner 的参数，不使用 HTTP server 的默认近似验证。先对照当前提交的帮助信息确认参数。保存 Git 版本、GPU、CPU、线程、PCIe 链路和日志。对外报告时注明是否启用 thinking。

```bash
set -euo pipefail
git clone https://github.com/DiffuSpace/dllm.cpp.git
cd dllm.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DGGML_CUDA=ON
cmake --build build --parallel 8 --target llama-speculative-self
python3 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub
hf download Diffuspace/Clover-35B-A3B-Preview-GGUF Clover-35B-A3B-Preview-Q4_0.gguf --local-dir models
model=models/Clover-35B-A3B-Preview-Q4_0.gguf
runner=build/bin/llama-speculative-self
out=$(mktemp -d ./baseline.XXXXXX)
echo "$out"
git rev-parse HEAD > "$out/commit.txt"
nvidia-smi -q > "$out/gpu.txt"
lscpu > "$out/cpu.txt"
sha256sum "$model" > "$out/model.txt"
"$runner" --help > "$out/help.txt" 2>&1
prompt='Prove that the sum of two odd numbers is even.'
for width in 0 16; do
  SPEC_SELF_WIDTH="$width" SPEC_SELF_VERIFY_EXPERTS=0 \
  SPEC_SELF_ACCEPTANCE=greedy SPEC_SELF_ROLLBACK=0 \
  SPEC_SELF_RESULTS="$out/$width.json" \
  "$runner" -m "$model" -ngl 99 -c 4096 -p "$prompt" -n 128 \
      --spec-self-think-end-bias 0 --spec-self-length-bias 0 \
      > "$out/$width.stdout" 2> "$out/$width.stderr"
done
python3 - "$out" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
seq = []
for w in (0, 16):
    d = json.loads((root / f"{w}.json").read_text())
    ids, t = d["tokens"], d["times"]
    assert len(ids) == len(t) and ids, "empty or inconsistent result"
    seq.append(ids)
    rate = (len(ids)-1)/(t[-1]-t[0]) if t[-1] > t[0] else None
    print(w, "tokens", len(ids), "TTFT_s", t[0], "decode_tok_s", rate)
    print({k:d.get(k) for k in ("draft_s","verify_s","commit_s","drafted","accepted")})
a, b = seq
first = next((i for i,(x,y) in enumerate(zip(a,b)) if x != y), min(len(a),len(b)))
print("equal", a == b, "first_diff_zero_based", None if a == b else first)
PY
```

这是单条输入的正确性检查。若显存不足，先降低上下文或改用双方一致的 CPU MoE 放置，记录为另一组，切勿只改其中一侧。检查日志中权重实际放置、KV 类型和上下文大小。验证专家数 0 表示沿用模型默认值，Clover 为 8。rollback=0 是官方比对用的恢复和重放路径，性能测试需另测 rollback=1。仅在 token 序列检查通过后使用更快路径。核对 runner 对宽度和放置参数的支持，若不支持某个中间宽度，则单独标注需要修改的代码。

## 3　第一周的对照矩阵

| 编号 | 放置 | 解码 | 能回答的问题 |
|---|---|---|---|
| A | 尽可能全 GPU，核实是否完全驻留 | AR，width=0 | 不卸载时的参照速度 |
| B | 同 A | self，width=16 | 分块本身的收益 |
| C | 路由专家放主存，其他同 A | AR | 逐 token 对 CPU 分担的敏感性 |
| D | 同 C | self，width=16 | 分块能否缓和 CPU 分担带来的降速 |
| E | 固定 GPU 专家容量，DRAM 保留副本，缺失时按需传入 GPU | AR 与 self | 实际权重传输场景的对照，需要额外实现或先回放 |
| F | 同 E，加入保留和异步预取 | AR 用历史策略，self 另加草稿信号 | 预取相对各自基线的增益 |

对 C、D，先在帮助中确认 `--cpu-moe`，并核对 CPU 算子时间与实际 H2D/D2H 流量。CPU 负责计算时主要跨设备传输的是激活和结果。E、F 才专门测专家权重搬运。若 A、B 无法完全驻留，应把它们标成最高可用 GPU 驻留率，不能称为全显存结果。

1. 先做 A–D。数学、代码补全、普通对话各 10 条固定输入，输出上限 256。每组先热身 3 条，测 3 轮，轮换配置顺序，重置请求状态。长上下文压力测试另做。批量输入可用 `SPEC_SELF_REQUESTS` 指向 token 化 JSON，格式见官方 runner 说明。
2. 保持权重、提示词 token、上下文分配、线程、温度、停止规则和惩罚一致。先用 greedy、默认验证专家数、两项动态 bias 均为 0。不同硬件或批形状可能造成数值差异，记录首个分歧步骤、候选分差和异常提前终止。不要把近似策略的加速算入无损结果。
3. 报告解码速度、首 token 时间、请求总时长、P95 输出间隔、峰值显存、主存、CPU 时间和传输量。多个请求按首 token 之后的输出数之和除以对应解码时间之和。输出间隔要看块间空档，单独报告非零间隔的 P95。保留逐请求配对结果。
4. 设四组吞吐为 A、B、C、D。对比 B/A 与 D/C，并计算 (D/C)/(B/A)。大于 1 说明该负载下分块的相对加速在 CPU 分担时更大。还要看 D/C 是否大于 1 和绝对延迟是否能接受。A–D 不能证明专家权重预取有效。
5. 若有信号，扩展至每类 50 条独立测试输入，按请求配对 bootstrap 95% 置信区间。数学按最终答案评估，代码按测试通过率评估，对话查重复和提前终止。按任务报告，校准专家热度的样本与测试样本分开。

## 4　第二周的轨迹与离线回放

在 `common_self_spec_step()` 周围标注轮次、起草、验证、提交和状态恢复。路由 ID 在 MoE 选择后按层记录，区分最终选中与候选集合。单独运行采集版和计时版，避免逐层同步读回污染性能。

| 记录粒度 | 建议字段 |
|---|---|
| 请求 | run_id, request_id, task, prompt_len, emitted, ttft_s, decode_s, peak_vram, peak_rss |
| 每轮 | round, width, drafted, accepted, emitted_delta, draft_s, verify_s, commit_s, restore_s |
| 每层 | phase, layer, token_pos, routed_ids, resident_before, hit_ids, miss_ids, evicted_ids |
| 传输 | tier, object_id, size_bytes, enqueue_ts, ready_ts, first_use_ts, wait_us, used |

保留原始计时字段定义。官方 draft_s 已含部分恢复时间，三个阶段之和不一定等于整轮时间。用整轮墙钟时间做总账。跨流取时间用统一时间线。不要把所有异步拷贝时长相加当成 GPU 等待。

- **每个实际输出 token 的传输量** = 所有轮实际传输字节之和 / 实际新增输出数。专家权重、激活、KV、SSD 读取分项。算上被拒绝的候选引起的所有传输。
- **草稿能否预测验证**　令 D、V 为同轮同层草稿和验证的专家集合，R 为发起决策前已驻留集合。测 |D∩V|/|V|，再测对 V−R 的覆盖。已经加载的 D∩V 可直接保留，单独统计新预取价值。空分母标为缺测。
- **及时性**　报告按字节计的有效预取比例、需求缺失覆盖率、晚到比例和无效字节。只有首次使用前完成且尚未被驱逐才算及时命中。报告不可隐藏的 I/O 等待毫秒数 / 输出 token。
- **回放**　按专家字节预算的 25%、50%、75% 扫描。对比固定热门、LRU、仅保留本轮草稿专家、历史频率预测、草稿条件预测及已知未来访问的理想上界。固定缓存、缓冲区和带宽，计入替换成本。上界可看未来，在线方法只能看决策时已经出现的信号。回放估计需要实机验证。

## 5　第三至四周的实施决策

### 主线　分块起草能否改善专家调度

以路由热度静态放置和 LRU 中表现较好的为基线。先保护本轮草稿访问且预计验证会复用的驻留专家，再按校准集统计的条件频率找验证可能新增的专家。优先搬运预计能在使用前完成、且节省的等待超过带宽和驱逐代价的对象。缺失时走原始按需加载或 CPU 执行，不能少算验证专家。

逐项打开保留、异步加载、基于时间预算的限流，最后再试宽度 4、8、16 和按近期接受长度选宽度。先保持固定宽度隔离系统收益。若运行时不支持中间宽度，先以 0、16 两点完成主对照。一次只改变一个因素。对最终方案与基线核对显存预算、输出一致性、绝对吞吐和尾延迟。

### 支线　KV 预取与 C++ 控制面

1. 在 Diffulex 选择已支持的 SDAR 或 MBD-SDAR 检查点，先固定原生块长，分别测一个活动块与多个活动块。论文复现用 mbd-lms 分支，新开发记录 main 提交及 CUDA 环境。不要直接用两分支的速度差估计算法收益。
2. 仿照论文附录 C.3 和算法 5，把固定槽位的 dummy、active、to-cache、in-cache 状态和缓存所有权写成可回放的 C++ 逻辑，输入每步采样结果，输出下轮活动块、写入、释放和预取清单。先复用 Python 的前向。覆盖乱序完成、EOS、取消、复用、空槽和缓存不足，逐步比对状态及页表。只把 CPU 独占的调度时间算作迁移上限。
3. 在模型支持范围内扫 4K、16K、32K 输入，限制 GPU 上的 KV 页预算。比较全驻留、按需同步、提前 1 或 2 层双缓冲、按块状态保留跨轮复用页。对全注意力保持所有必需页可见，禁止用丢页换速度。分开报告减少传输与隐藏传输。递归状态单独管理，推测失败后恢复到已确认前缀。
4. 如果控制面只占端到端关键路径 3%，即便完全消掉也只能加速约 1.031 倍。此时优先做能减少真实等待的改动。

### 可选　SSD 分层存储

先测真实专家大小与访问模式下的随机读、合并读、队列深度和尾延迟。将主存专家缓存显式限额，比较 DRAM 足够、受限按需读、受限异步预读三组。冷启动与稳态分报，记录进程和块设备物理读取字节，确认未被文件页缓存全部吸收。优先让 SSD 作为冷层，先读到 DRAM，再决定 CPU 计算或上传。若稳态没有物理读，只能说明主存缓存有效。

**建议的决策门槛**　若等待时间占比小于 5%，先改变真实内存压力或转向其他瓶颈。若回放上界相对强基线仍不足 10%，暂停复杂预取。若至少两类任务在相同预算下实测提速约 10% 以上、配对置信区间排除零收益，且正确性和尾延迟可接受，再扩展至第二张卡或 SSD。这些是项目取舍建议，负结果同样保留。

## 6　每周交付

| 时间 | 交付 | 下一个决策 |
|---|---|---|
| 第 1 周 | 四组对照表、token 一致性记录、按任务的块加速比 | 瓶颈在 CPU、传输还是验证与回滚 |
| 第 2 周 | 每轮专家并集、可复用比例、每 token 字节与缓存容量曲线 | 选择保留、预取、KV 或结束该假设 |
| 第 3 周 | 一项最有潜力的真实实现和逐项消融 | 确认回放收益能否转化为实际减少等待 |
| 第 4 周 | 跨任务复验、显存与长度拐点、可复现命令和失败案例 | 后续扩展到 SSD 或 Diffulex 多块执行 |

## 7　阅读顺序

1. [dllm.cpp 单序列运行器](https://github.com/DiffuSpace/dllm.cpp/tree/main/examples/speculative-self) 与 [计时定义](https://github.com/DiffuSpace/dllm.cpp/blob/main/docs/performance.md)。
2. [Clover 技术报告](https://arxiv.org/abs/2611.24636) 第 3.1、3.3、3.5 和 4.2 节。其消费卡实验用 SGLang + KTransformers，按热度放置已经做过。
3. [Multi-Block Diffusion Language Models](https://arxiv.org/abs/2606.29215) 附录 C 与 [Diffulex 文档](https://sjtu-deng-lab.github.io/Diffulex/)。另参照 [DeepInfer 调度器](https://github.com/deepseek-ai/DeepInfer/blob/main/csrc/engine/scheduler.hpp)。
4. 相关方法有 [OLED-MoE](https://arxiv.org/abs/2609.33385)、[DraftExpert](https://arxiv.org/abs/2607.24434)、[TIDE](https://arxiv.org/abs/2605.20179) 和 [HERALD](https://arxiv.org/abs/2606.21633)。区分跨去噪轮次复用、草稿到验证的迁移、额外训练与免训练、专家和 KV 四类问题。
