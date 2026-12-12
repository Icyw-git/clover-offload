# Clover 单卡推理实验

## v13 降低 Draft 的专家搬运成本

沿用 v10 固定版本的 dllm.cpp 和原有 common_self_spec_step。这个版本可以在实际推理时单独降低非因果 Draft 的 Top-K。Verify、拒绝后的因果前缀回放和 AR 始终使用模型的 Top-8。优先选驻留专家和保护上一轮 Verify 专家两种策略只做离线回放。默认推理行为保持不变。

### 可以先在无 GPU 的机器上做什么

在项目根目录用 Python 3.11 或更新版本执行。各命令的输出目录请使用新路径。

```bash
python -B -m unittest discover -s tests
python -B draft_replay.py --demo --out runs/draft-demo
python -B bench.py run --draft-k 2 4 6 --widths 8 --repeats 3 --requests examples/kv-plan.json --dry-run --out runs/draft-plan
```

examples/v13 中包含离线参数和 135 行合成结果。最后一条命令只检查 15 个运行配置。若有配对的 v12 路由，可直接执行下列命令。

```bash
python -B draft_replay.py --routes runs/v12-inputs/routes --width 8 --calibration 6 --draft-k 2 4 6 --slots 16 32 64 --out runs/draft-trace
```

离线对照固定上游 Top-8 路由、接受长度和输出，按整 token 分批并模拟每层 LRU。每个请求清空缓存。保留校准切分，只在留出请求上计数。复用 v12 的 AR 输出对齐检查。真实路由文件按记录顺序取前 K 个 ID，文件没有路由分数。将一条 Top-8 轨迹截短无法还原真实降 K 后的隐状态、路由和接受率。

- draft_k = 0 表示逐 token AR。其他数值只影响 Draft 每行访问的专家数。
- prefer_hits 在本层进入 Draft 时获取缓存快照。每行从原有八个候选中优先选择已驻留的专家，保留选中子集在原行的相对顺序。不会使用本轮 Verify 数据。
- protect_verify 在 Draft 发生缺失时优先淘汰上一轮 Verify 集合以外的专家。若找不到则回到普通 LRU。正在计算的批次始终受保护。没有额外预取。
- traffic_vs_ar 和 traffic_vs_full 分别以相同容量的 AR 和普通 Top-8 Draft 为分母。小于 1 表示整轮设备权重载入次数更少。这里只计算所选 MoE down projection 的载入，不模拟 SSD 延时、算力或吞吐量。

### 受控回放结果

W = 8，40 层，种子 19、20、21。每轮提交 2、4、8 个输入，包含旧 pending。每层 16、32 或 64 个设备槽。每个组合合并三个种子的 144 个留出解码 token。为避免合成器总把共享专家排在前面，每个 token 的八个 Draft ID 先随机重排一次，所有策略使用同一排列。顺序变化也会改变 LRU 的淘汰顺序，v13 比值统一使用本轮 Top-8 对照。

下表固定每层 32 槽、每轮接受全部 7 个提议。未开启上一轮 Verify 保护。

| 策略 | Draft 载入 | Verify 载入 | 总载入 | 总载入 / AR |
| --- | ---: | ---: | ---: | ---: |
| AR | 0 | 0 | 17,616 | 1.000 |
| Draft Top-8 | 15,919 | 12,094 | 28,013 | 1.590 |
| Draft 取 2 个 | 6,468 | 13,916 | 20,384 | 1.157 |
| Draft 取 2 个，优先驻留 | 4,665 | 14,577 | 19,242 | 1.092 |

优先驻留相对普通取 2 个少了 1,803 次 Draft 载入，同时 Verify 增加 661 次，净节省 1,142 次。关闭保护时，比较相同容量、提交长度和 K 的 27 组，优先驻留均减少了总载入。关闭优先驻留时，36 组中开启上一轮保护有 6 组减少、27 组持平、3 组增加，最大降幅约 0.35%。所有 Block 组合的总载入次数仍高于 AR。结果只描述这组合成路由。

### 实际模型对照

bench.py run --draft-k 使用 CPU 控制补丁并固定 -ngl 0。stage.py run --draft-k 使用 CUDA staging 补丁。传入 1 到 7 的候选值，脚本自动补齐 AR 和 Draft Top-8 对照。两条路径均为单一草拟宽度、greedy、整块验证、回放提交，各重复轮换组别顺序。与动态宽度、分段验证和预取实验分开。stage 路径所有组使用同一份 demand.json，关闭预取，固定专家槽位、文件和 DRAM 配置。

控制面通过 CLOVER_DRAFT_K 控制 llama_set_n_expert_used。未设置或为 0 时 Draft 使用模型默认值。显式 K 的实验会验证上下文中的有效 K，恢复前缀后再将 Verify 切回 8。GPU 路径按行数与 K 共同缓存 GGML 计算图，逐层核对路由张量形状，记录 Draft、Verify、Replay 和 AR 各自的需求载入次数。构建内置的 --clover-check 还会执行相同行数下 4、8、4 的切换，并与 CPU 点积参考比较。

CPU 机器若具备模型、分词器、CMake、C++17 编译器和足够内存，可用已有固定版本源码构建。控制和 staging 补丁各自独立，stage.py build 自动选择，不要叠加。

```bash
python stage.py build --cpu-control --source build-clover/trace --checkout build-clover/control-v13
python bench.py prepare --max-tokens 32 --output draft-requests.json
python bench.py run --runner build-clover/control-v13/build/bin/llama-speculative-self \
    --requests draft-requests.json --draft-k 2 4 6 --widths 8 --repeats 1 --out runs/draft-cpu
python bench.py report runs/draft-cpu
```

Linux 单卡联调可先复用 v12 的配对采样目录。没有路由时第一条命令会准备采样，--fetch 允许下载缺失的 GGUF。

```bash
python deploy.py all --stage-trace 8 --trace-ar --fetch --smoke --out runs/v13-inputs
python stage.py build --source build-clover/trace --checkout build-clover/stage-v13
python stage.py run --checkout build-clover/stage-v13 --routes runs/v13-inputs/routes \
    --width 8 --layers 0 1 --cache-mib 48 --dram-mib 256 --draft-k 2 4 6 --smoke --out runs/check-v13
python stage.py report runs/check-v13
```

正式实验去掉两处 --smoke 并使用新输出目录。路由采集只用于校准槽位。所有 Top-K 组都重新跑模型，允许实际接受长度发生变化。运行时 K 作用于全模型，载入字节统计只覆盖 --layer 或 --layers 指定的 down projection。若要逐层对齐离线结果，先检查 allocation.csv 的实际槽位。

先看 draft_pairs.csv 的 first_difference 和 valid。逐请求对齐第 0 次 greedy AR，核对同次 AR 与 Top-8 草拟。输出不一致时停止并留空相应加速比。draft_summary.csv 的 acceptance 是接受提议数除以草拟提议数。decoded_per_round 用真实发出的解码 token 除以轮数，排除首个预填充输出。最后一轮可能被 EOS 或输出上限截短。比较 speedup_vs_ar、speedup_vs_full 和每个解码 token 的权重载入、文件读取与等待成本。静态检查和模拟执行无法证明真实模型输出一致或 GPU 加速。

## v12 逐 token 与整块推理的专家搬运对照

本轮固定草拟宽度和整块验证，在同一批输出上对比 AR 与 Block 的专家权重流量。研究对象限于所选层的 MoE down projection。计数不包含 attention、KV、其他投影或提示词预填充。沿用 v10 的 dllm.cpp 固定提交。stage 补丁新增预取归因，CPU 控制补丁与 v11 相同。构建时只应用一份补丁。

### CPU 上复现

在项目根目录运行，输出路径请用新目录。

```bash
python -B -m unittest discover -s tests
python -B reuse_demo.py --out runs/reuse-demo
```

examples/v12/synthetic_runs.csv 给出逐种子结果，synthetic_summary.csv 将三个种子的次数相加后计算比值。实验从头构造并重新读取与路由采集程序同格式的 JSONL。种子 19、20、21 各含 6 个校准和 3 个留出请求，每个请求有 16 个解码 token。40 层，top-8，W = 8，每层 8、12、16、32、64 个设备槽。每次最多预取 2 个专家。每轮提交 K = 2、4、8 行，含旧 pending，对应接受 1、3、7 个提议。合计 3 × 3 × 5 × 4 = 180 条策略记录。

每个种子先生成一条固定的因果路由序列。AR、已接受的 Verify 前缀和回放复用序列中相同位置的专家 ID。Draft 和被拒后缀使用额外随机路由。改变 K 不改变 AR 序列。这里的合成数据用于检验统计口径，未拟合 Clover 的真实接受率或路由分布。默认每个专家按 786432 字节换算，实际应用需按 GGUF 中的权重跨度设置。这里统计设备载入次数，无法据此推算物理磁盘读取次数或 GPU 延迟。

| 每层槽位 | 每轮提交 K | Verify 与回放 / AR | 加上 Draft 后 / AR |
| ---: | ---: | ---: | ---: |
| 16 | 2 | 4.042 | 7.302 |
| 16 | 4 | 2.399 | 4.106 |
| 16 | 8 | 0.816 | 1.743 |
| 64 | 2 | 1.666 | 3.626 |
| 64 | 4 | 0.980 | 2.251 |
| 64 | 8 | 0.616 | 1.502 |

表中为按需加载组。15 个组合中没有一个整轮流量低于 AR。K = 8、64 槽时，每个 Verify 分批内的去重专家平均对应 2.38 次路由，但草拟又引入了额外流量。draft_break_even = (AR 搬运次数 − Verify 与回放搬运次数) / Draft 搬运次数。在保持验证阶段流量不变的假设下，这个例子中 Draft 只能保留当前流量的 43.3% 才能与 AR 持平。负数表示即使草拟零搬运也无法持平。改变草拟可能改变缓存状态，这个指标仅作敏感性分析。

### 预取是否有用

- demand 按需加载。prefetch 由本层 Draft 中频次最高的专家预测整次 Verify 需要且未在 Draft 出现的专家。first-tile 只用 Verify 首个可装入设备槽位的完整 token 批次做校准目标。运行时两种预测都只读取当前 Draft、已冻结的校准表和缓存状态。两个目标在整轮装得下时相同。
- reuse.py 复现 C++ 的整 token 分批、批内去重、先保护命中槽位再加载和按首次出现顺序更新 LRU。只在最后一个 Draft 批次仍占用槽位时发起预取。按请求重置缓存。离线假设所有复制在本层下次访问前完成，未模拟异步队列占用和传输延迟。真实在途复制可能改变槽位淘汰顺序。
- first_used 只统计本轮预取且首批 Verify 就使用的专家。later_used 包括以后才被使用的复制，unused 包括用前被淘汰或请求结束时未使用的复制。对每个批次逐专家与 demand 对齐。avoided 是避免的按需加载，induced 是新出现的按需加载。相对 demand 增加的总搬运次数为 issued − avoided + induced。
- 例子中 K = 8、12 槽时首批使用率从整轮预测的 84.9% 升至 88.8%，额外搬运从 182 次降至 155 次。16 槽时却从 85.1% 降至 83.5%。8 槽时最后一个完整 top-8 已占满所有槽，两个预取组都没有发出复制。不能把未启用预取的样本视为加速结果。
- C++ 对每轮预取单独标记，即使本轮没有发出复制也更新标记。stage_summary.csv 的 first_use_fraction 包括首批命中的已就绪和仍在途复制，first_ready_fraction 只计首次访问时已经就绪的部分。每份复制只记一次。实际性能需联合检查 stage_comparison.csv 的 valid、speedup 和 weight_byte_ratio。

### 单卡采集与离线回放

以下命令用于已有 CUDA 的 Linux 环境。先按 v7 的准备步骤安装依赖。--fetch 允许下载缺失的 GGUF。--smoke 限制请求规模，仅供联调。

```bash
python deploy.py all --stage-trace 8 --trace-ar --fetch --smoke --out runs/v12-inputs
python reuse.py runs/v12-inputs/routes --width 8 --slots 8 12 16 32 64 --budget 2 --out runs/reuse
python stage.py build --source build-clover/trace --checkout build-clover/stage-v12
python stage.py run --checkout build-clover/stage-v12 --routes runs/v12-inputs/routes \
    --width 8 --layer 0 --slots 12 --budget 2 --compare-prefetch --with-ar --smoke --out runs/check-v12
python stage.py report runs/check-v12
```

reuse.py 只分析第 0 次 CPU MoE 采样，排除预热，校准集与留出集分开。默认核对每个留出请求的 AR 和 Block 输出 token，要求 rollback = 0，完整整块验证。旧的纯 Block 采样目录可用 --block-only，AR 相关比值留空。输出 manifest.json、layers.csv 和 summary.csv。routes_per_unique 按整轮 Verify 去重，routes_per_tiled 按设备槽位限制分批去重。按实际发出的解码 token 数计算单位流量，排除首个预填充输出。采集钩子会引起同步，吞吐量只能从单独的 stage.py run 测量。

多层文件读取实验把 --layer 0 --slots 12 换成 --layers 0 1 --cache-mib 20 --dram-mib 256，实际每层槽位以 allocation.csv 为准。对齐离线结果时请逐层使用相同槽位数、专家字节数和校准切分。--compare-prefetch 与动态宽度、动态验证段长实验互斥。正式测量时去掉两处 --smoke 并换新输出目录。

## v11 按专家搬运成本动态选择验证段长

目标是区分两个问题。把一次验证拆成若干段能否减少浪费？已经用校准数据选好固定段长后，逐轮调整还有多少增益？v11 沿用 v10 固定的 dllm.cpp 提交和 greedy 自推测路径。默认仍为整块验证。动态段长只在 stage.py run --compare-chunks 实验中启用。

### 实现和对照

- 固定草拟宽度 W。候选 0 表示整块，正整数 C 表示每次验证至多 C 行。C = 1 仍要进行整窗草拟，逐 token AR 需要单独加 --with-ar。动态段长和 --compare-widths 互斥。实验关闭预取和回滚裁剪，各组使用相同的专家槽位和 DRAM 预算。
- 用校准请求跑完所有固定候选，按各组所有校准轮的总耗时选出 calibrated_fixed。按接受长度 n 统计每组的非等待时间和访问字节数。每个桶加入一份本组均值以减小小样本波动。需要校准阶段实际产生设备搬运和文件读取。
- native/chunk_policy.h 在每轮草拟开始前估计各候选的期望时间。每个 n 的预测时间等于非等待时间加上访问字节数乘以单位成本。单位成本等于设备未命中率乘以（每字节搬运时间 + DRAM 未命中率 × 每字节文件读取时间）。等待时间已包含读文件时间，估计搬运部分时先扣除读取时间。
- 接受长度分布由两份校准先验和近期直方图加权得到。搬运统计共用 native/offload_policy.h 中的四份先验权重。每轮提交后把历史乘以 0.8，再加入本轮观测。每个请求重新初始化，当前轮的路由、接受数和耗时都不能用于本轮决策。相同估计耗时优先小编号。
- chunk_study.py 独立复算决策。报告核对各组输出 token、同一草拟宽度下的逐轮接受长度，以及每层与每轮的流量和等待时间。AR 只比对输出 token。若不一致，停止并检查日志。

### 无 GPU 复现

从项目根目录执行，输出目录需为新目录。最后一行需要支持 C++17 的 Clang，可单独运行。

```bash
python -B -m unittest discover -s tests
python -B chunk_replay.py --out runs/chunk-replay
python -B tests/chunk_parity.py runs/chunk-replay --out runs/chunk-check.cpp
clang++ -std=c++17 -fsyntax-only -Inative runs/chunk-check.cpp
```

examples/v11 含参数、校准结果、216 组留出回放记录、576 次动态决策和 12 个场景的汇总。校准用种子 19、20、21，评测用 31、32、33。每个请求的 16 轮各含一次接受长度 0 至 15。校准打乱顺序，评测分别打乱和按接受长度递增排列。后者人为制造局部相关性，不能代替真实请求的接受分布。

沿用 v10 的合成 top-8 路由和带哈希校验的临时文件读取。W = 16，C 取 0、1、2、4、8。选第 0 和 12 层，每层 16 个槽，每个专家 4 KiB。应用层 DRAM 容量为 0、256、1024 KiB。读取可能命中系统页缓存。设备槽位由 CPU 模拟，所有时间均由模型计算。假设文件带宽 1 或 8 GB/s、设备拷贝带宽 12 GB/s，每次解码 25 微秒、每行 2 微秒、每个 tile 1 微秒。结果不能用作真实 SSD 带宽或 GPU 吞吐量。

synthetic_summary.csv 中 modeled_vs_* 均为对应基线总模型时间除以动态策略总模型时间，大于 1 表示动态策略更快。每个场景先合并三个评测种子。

| 轮次顺序 | 动态优于整块 | 动态优于校准固定段长 | 相对校准固定段长的几何平均比值 |
| --- | ---: | ---: | ---: |
| 打乱 | 4/6 | 0/6 | 0.9775 |
| 按接受长度递增 | 6/6 | 5/6 | 1.0067 |

本批数据中，校准选出的固定段长与留出集事后最优固定段长恰好都相同。动态策略对顺序敏感。下一步应在真实请求上保留校准固定组，测量接受长度的时间相关性和动态选择的额外成本。

### 单卡联调

使用 v7 所述 Linux CUDA 环境。两份补丁二选一，stage.py build 默认应用含动态段长的 dllm-stage.patch。CPU 控制补丁支持固定分段。以下命令会下载模型并构建上游代码，--smoke 仅验证链路。

```bash
python deploy.py all --stage-trace 16 --fetch --smoke --out runs/v11-inputs
python stage.py build --source build-clover/trace --checkout build-clover/stage-v11
python stage.py run --checkout build-clover/stage-v11 --routes runs/v11-inputs/routes \
    --layers 0 1 --cache-mib 128 --dram-mib 256 --read-kib 4096 \
    --width 16 --compare-chunks 1 2 4 8 --with-ar --smoke --out runs/check-v11
python stage.py report runs/check-v11
```

正式测量时去掉两处 --smoke 并换新输出目录。先看 stage_comparison.csv 中的 valid 和 mismatches，再看 chunk_summary.csv 的 speedup_vs_calibrated。speedup_vs_best 以留出集上事后最快的固定组为参照。calibration/chunk_profile.json 和 chunk_decisions.csv 可用于追踪每轮选择。比较真实模型时记录机器、GGUF、缓存预算、文件系统页缓存状态和执行顺序。

## v10 整块草拟与分块验证

本轮研究一个具体问题。草拟仍然一次生成整窗，验证遇到第一个不匹配就可以停止。将验证拆小，能省掉多余的计算和权重读取，但会增加独立解码调用。这里在 [dllm.cpp 固定提交](https://github.com/DiffuSpace/dllm.cpp/tree/1a9fed72beb18d69b01f11d8ad5db5c7aa99733f) 的 common_self_spec_step 内复用了上游的自推测路径。参考 [Diffulex 的请求后处理](https://github.com/SJTU-DENG-Lab/Diffulex/blob/37b1f7f818df3df24e72a278f2f21b687174d3e6/diffulex/engine/request.py) 对前序块就绪的要求，按顺序推进同一序列的多个验证段。每轮只有一个非因果草拟窗口，不包含多块并行去噪或独立的多请求调度。

两份补丁都含分块验证功能，选择一份即可。CPU 机器用 patches/dllm-control.patch。需要专家搬运实验时用 patches/dllm-stage.patch。stage.py build 会自动应用对应补丁，不要叠加旧版。未设置 CLOVER_VERIFY_CHUNK 或设为 0 时，使用原有整块验证路径。正整数指定每次因果前向最多处理的输入行数，只支持 greedy 验证。段长不小于实际草拟宽度时仍走整块路径。

### 正确性约定

- native/block_state.h 分开维护已提交前缀和当前验证段的起始位置。每个段的最后一行也预测下一段的首个 token。命中后才能继续，失配时丢弃后续段并保留验证器给出的新 pending。读取 logits 用段内行号，惩罚项使用完整草拟窗口内的行号。
- 假设窗口宽 W、段长 C、接受 n 个提议，应保留 K = n + 1 行，其中包括旧 pending。实际验证行数 V = min(W, ceil(K/C) × C)。V = K 时直接提交。V > K 时按原选项裁剪 V − K 行，或恢复最初状态并重放 K 行。未执行的段不写入 KV。提交前即使已有通过的段，也不会提前移动持久前缀。
- 例如 W = 16 且接受 3 个提议。关闭回滚时，整块路径做 16 行验证加 4 行重放，段长 4 时只做 4 行验证。两者都要先完成 16 行的草拟。若 15 个提议全部通过，段长 4 要调用验证器四次，整块只需一次。
- chunk = 1 仍然有整窗草拟。真正的逐 token 自回归基线是 width = 0。CPU 实验固定 -ngl 0，与 KV 提示、专家路由采集和动态宽度校准分开运行。

### 本机可以复现的实验

```bash
python -B -m unittest discover -s tests
python -B verify_study.py --width 16 --out verify_w16.csv
python -B verify_io.py --out runs/verify-io
python -B bench.py run --verify-chunks 1 2 4 8 --widths 8 16 --repeats 3 --requests examples/kv-plan.json --dry-run --out runs/verify-plan
```

examples/verify_w16.csv 和 examples/verify_w16_trim.csv 是逐个接受长度的操作次数表。tests/verify_constexpr.cpp 独立验证草拟宽度 2 至 32、各段长、每种首拒位置或全接受以及两种回滚方式，合计 21,824 个组合。可用 clang++ -std=c++17 -fconstexpr-steps=4000000 -fsyntax-only tests/verify_constexpr.cpp 单独检查。

examples/v10/synthetic_io.csv 记录 90 组带哈希校验的临时文件回放。每个种子用相同的 top-8 合成路由比较 5 种验证策略、3 种 DRAM 容量和两种回滚设置。每个种子连续执行 16 轮，每种接受长度各出现一次，顺序打乱。选取 0 和 12 两层，每层 16 个专家槽，每位专家用 4 KiB 测试数据，每次最多合并 16 个连续专家。草拟、验证、重放都计入。重放使用相同的因果路由前缀。不同实验重新初始化两层缓存。文件读取量由应用层 readinto 计数，操作系统页缓存可能满足读取。设备槽位在 CPU 上模拟。以下三行是三个随机种子合计、关闭回滚、使用重放时的结果，每行各策略均提交 408 个输入。

| 应用层 DRAM 容量 | 整块验证读取字节 | 段长 4 读取字节 | 降幅 |
|---|---:|---:|---:|
| 0 | 32,002,048 | 26,173,440 | 18.21% |
| 256 KiB | 13,582,336 | 12,791,808 | 5.82% |
| 1 MiB | 1,609,728 | 1,609,728 | 0% |

完整计数见 examples/v10/synthetic_io_summary.csv。段长 1 在无应用缓存时减少 33.50% 的读取字节，但专家计算分批数从 1,095 增至 1,243。段长 4 的分批数为 941。这里的分批数还受槽位容量影响，不能当作验证器调用次数。该回放只用于验证机制，无法代替真实模型路由、物理 SSD 流量或吞吐测量。

### 拿到 CPU 模型环境后

以下命令要求完整上游 Git 仓库、CMake、C++17 工具链、Clover 权重和真实分词后的 requests.json。示例计划中的占位 token 只用于 --dry-run。

```bash
UPSTREAM=/path/to/dllm.cpp
python stage.py build --source "$UPSTREAM" --cpu-control --checkout build-clover/control-v10
python bench.py run --verify-chunks 1 2 4 8 --widths 8 16 --repeats 3 --warmup 1 \
    --runner build-clover/control-v10/build/bin/llama-speculative-self \
    --model models/Clover-35B-A3B-Preview-Q4_0.gguf --requests requests.json \
    --rollback 0 --out runs/verify-v10
python bench.py report runs/verify-v10
```

先跑 30 组轮换实验，复测时把 --rollback 改成 1 并使用新目录。报告从每轮接受长度独立重算调用次数、验证、重放和裁剪行数。verify_pairs.csv 给出逐请求对照。verify_summary.csv 的 speedup_vs_full 等于相同宽度的整块耗时除以当前耗时。相同宽度下生成 token、接受序列或提交位置不一致会令对应加速比留空，并返回失败。与 AR 输出不一致时，speedup_vs_ar 留空。预热不计入吞吐。用实际测量的每秒输出 token 数判断是否值得开启。

本机在上游七份改动文件上完成补丁实际应用，用 Clang 检查了两版运行器、解码实现、KV 缓存和 C++ 编译期断言。CUDA 依赖采用声明替身。Windows 本机的 MinGW 无法启动，缺少 CMake 和 GPU，尚未完成完整原生链接、执行上游自检或模型推理。下文各版本保留当时的范围说明。

## v9 在 Clover 的 CPU 注意力缓存上测试 KV 预取

本版在 [dllm.cpp 固定提交](https://github.com/DiffuSpace/dllm.cpp/tree/1a9fed72beb18d69b01f11d8ad5db5c7aa99733f) 上延续单序列实验。两份补丁均包含 KV 功能。没有 GPU 时使用 patches/dllm-control.patch，或者用下方构建命令自动应用它。无需叠加旧补丁。tests/fixtures 现有七份上游源文件，可离线校验哈希和重建补丁。后文 v8 及更早小节保留当时的实验背景。

### 研究问题

在同一块宽和相同生成结果下，提前向 CPU 发出已提交 KV 的缓存行读取提示，能否抵消提示和元数据检查的开销？这次只测试一个明确的方案。每次解码前，对最先使用的全注意力层，从起始位置选取完整、连续的 K 和 V 行，合计最多 32 KiB，按 64 字节步长发出提示。这个预算和窗口位置是实验初值。长上下文中的收益可能很小，甚至可能因额外指令或缓存污染而变慢。

| CLOVER_KV | 位置和范围检查 | 发出提示 | 用途 |
|---|---|---|---|
| off（默认） | 关闭 | 关闭 | 同一份二进制的基线 |
| check | 开启 | 关闭 | 测量元数据检查成本 |
| prefetch | 开启 | 开启 | 对比附加提示的效果 |

- 每个请求新建 KvProbe，不保存跨轮次的张量地址。Draft、恢复后的 Verify、部分拒绝并恢复后的 Replay、AR 都在进入解码前检查。每次提交还会核对一次元数据。Trim 不产生额外解码。
- 检查来自 llama_memory_hybrid 的注意力缓存，要求序列 0 的最大位置等于逻辑前缀长度减一、已用槽数等于前缀长度。进一步逐行检查将访问的槽位是否属于序列 0，物理编号是否等于逻辑位置。不会读取或改写循环状态，也没有验证 KV 数值。
- check 和 prefetch 仅支持单流、主机连续 K/V、非转置 V，条件不满足时会明确报错。实验固定使用 -ngl 0、--no-kv-offload、--flash-attn on。标准 bench.py 运行会清除环境中遗留的 CLOVER_KV。
- hinted_bytes 是发出提示所覆盖的逻辑字节数。硬件可以忽略提示。这个量不能用来推断缓存命中、实际 DRAM 读取量或 CPU 到 GPU 的传输量。这里没有实现 SSD 读入、GPU KV 搬运或跨层异步流水线。

### 运行与复查

下列命令在本项目目录执行。第一条只需要 Python 3.11+ 和 Git。第二条生成 27 组运行计划，示例输入只有占位 token，仅用于 --dry-run。

```bash
python -B -m unittest discover -s tests
python bench.py run --kv --requests examples/kv-plan.json --widths 4 8 --repeats 3 --dry-run --out runs/kv-plan
```

在有完整上游源码、CMake、C++17 工具链和足够内存的 Linux 机器上，先执行 CPU 构建。构建会自动运行 --clover-control-check，使用上游 llama_kv_cells 检查草稿残留、回滚、空洞、错误序列和请求重置，不加载模型。

```bash
UPSTREAM=/path/to/dllm.cpp
git -C "$UPSTREAM" rev-parse HEAD
python stage.py build --source "$UPSTREAM" --cpu-control --checkout build-clover/control-v9
```

有模型权重和已分词的 requests.json 后运行。可以复用 bench.py prepare 生成的输入。首次可缩减请求数量和生成长度，并将 --repeats 改为 1。正式实验建议保留至少三轮轮换。若检验另一种回滚方式，使用 --rollback 1 和新的输出目录。

```bash
python bench.py run --kv --runner build-clover/control-v9/build/bin/llama-speculative-self \
  --requests requests.json --model models/Clover-35B-A3B-Preview-Q4_0.gguf \
  --widths 4 8 --warmup 1 --repeats 3 --rollback 0 --out runs/kv-v9
python bench.py report runs/kv-v9
```

自动包含宽度 0 的逐 token AR。每个宽度独立比较 off、check、prefetch 三组。每轮轮换启动顺序。预热也检查一致性，计时只使用正式请求首个到最后一个 token 的时间差。任一组缺失、同宽三组 token 或接受长度或提交位置不同、检查次数或提示预算异常、没有实际测试窗口，均不生成新的比较结果。

- kv_pairs.csv 按请求和重复编号记录耗时、窗口数和提示字节。
- kv_summary.csv 的 speedup_vs_off 是 off 总解码耗时除以 prefetch 总解码耗时。大于 1 才说明相对默认模式有净收益。speedup_vs_check 单独衡量发出提示的影响。如果仅后者大于 1，检查开销可能已抵消收益。不同宽度间不自动判定输出相同。
- 本机测试使用构造的运行记录。已完成针对实际修改文件的补丁应用和 Clang C++17 静态检查，CUDA 部分使用声明替身。由于 Windows 本机 MinGW 无法启动且没有 CMake 和 GPU，仍未完成完整上游链接、原生自检、真实 Clover 生成或任何性能测量。

## v8 让 dllm.cpp 的解码阶段直接驱动专家预取

### 先选一条路径

两份补丁基于 [DiffuSpace/dllm.cpp 的固定提交](https://github.com/DiffuSpace/dllm.cpp/tree/1a9fed72beb18d69b01f11d8ad5db5c7aa99733f)。每个工作区只选一份。stage.py build 已包含应用补丁的步骤。完整的上游仓库、模型和 CUDA 均需另备。

| 文件 | 适用环境 | 改动 |
|---|---|---|
| patches/dllm-control.patch | CPU 可用 | 在上游 common_self_spec_step 和单序列示例中接入块状态，保留原五参数入口，增加可独立执行的状态检查 |
| patches/dllm-stage.patch | Linux 单 NVIDIA GPU | 包含前一份的全部功能，另接入 GGML CPU 分发、CUDA 专家缓存、文件搬运和动态宽度 |

### 核心语义和边界

参考 [Diffulex 的状态定义](https://github.com/SJTU-DENG-Lab/Diffulex/blob/37b1f7f818df3df24e72a278f2f21b687174d3e6/diffulex/engine/status.py) 和 [DllmBlock](https://github.com/SJTU-DENG-Lab/Diffulex/blob/37b1f7f818df3df24e72a278f2f21b687174d3e6/diffulex/engine/dllm_block.py) 的 ACTIVE → TO_CACHE → IN_CACHE。native/block_state.h 仅实现单序列、单活动块的生命周期。DUMMY 占位、并发多块、置信度阈值和请求调度留在后续研究。师兄提到的 DeepInfer 暂按 [deepseek-ai/DeepInfer 的变长 MTP 调度](https://github.com/deepseek-ai/DeepInfer/blob/8b16149741a4935e1dec8cea27853f273b374c5b/deepinfer/model_executor/layers/tilelang_ops/schedule_mtp_varlen.py) 理解。其跨序列分配预算的逻辑没有移入单序列实验。

1. 预填充结束后用实际 pos 初始化控制器。进入 Draft 才允许向缓存提交专家权重预取。移除了按每层第一次调用推断 Draft 的逻辑。
2. 上游丢弃草稿产生的临时状态，恢复相同前缀后进入 Verify。上游仍负责 logits、采样与接受判定。
3. 接受 n 个提议时，保留旧 pending 加上 n 个提议。全接受走 Keep，部分接受走 Trim 或 Replay。只有成功处理完后缀才推进 committed_prefix。新 pending 留给下一轮。剩余上下文不够一个块时，AR 每步推进 1。
4. 例如初始 pos 为 100，宽度 8，接受 2 个提议，成功提交后位置是 103。committed_prefix 是根据解码事件维护的逻辑边界，未读回检查 KV 张量内容。输出上限可以截断已提交块的可见 token。
5. 带搬运的每层结果新增 phases，分别统计 draft、verify、replay、ar 四类投影调用。stage.py 检查各阶段调用次数与提交位置，旧版日志沿用总次数检查。Trim 不重新调用投影。这里预取的对象是专家权重，KV 预取和完整的 MultiBD 尚未实现。

### 无模型复现

Python 3.11+ 和 Git 可运行离线测试。tests/fixtures/dllm-src.zip 仅包含本次改动涉及的五份原文件和上游许可证。tests/fixtures/upstream.json 记录原提交和 Git blob 哈希。测试验证哈希、检查关键动作顺序、重新生成两份补丁、对比发布文件、执行 git apply 并逐文件比对结果。更新代码后应在固定提交上用 --prepare-only 同步更新 patches 目录。相关许可证见 licenses。

```bash
python -B -m unittest discover -s tests
python -B stage.py build --cpu-control --checkout build-clover/control --plan
```

有完整上游源码时，在 Linux 上从本项目目录执行下列命令。将 UPSTREAM 指向已检出上述提交的仓库。构建使用单独的新目录，CPU 路径关闭 GGML_CUDA。构建完成自动执行 --clover-control-check。此入口在加载模型前退出，既检查正常路径，也检查错误顺序、重复提交和越界接受。它不执行模型前向。

```bash
UPSTREAM=/path/to/dllm.cpp
git -C "$UPSTREAM" rev-parse HEAD
git -C "$UPSTREAM" apply --check "$PWD/patches/dllm-control.patch"
python stage.py build --source "$UPSTREAM" --cpu-control --checkout build-clover/control
```

本次在 Windows 上完成了哈希校验、实际应用补丁、Python 测试及 Clang C++17 静态检查。native/block_check.h 的编译期断言覆盖宽度 2 至 32、每种接受长度和两种回滚设置，共 1,054 种组合，另含 AR 收尾。静态检查使用该提交的相关上游头文件、本机 nlohmann/json 和 CUDA 声明替身。MinGW 因系统 DLL 重定位失败，且本机缺少 CMake 和 GPU，未完成上游原生链接、运行时异常测试、Clover 推理或性能测量。

## v7 在 dllm.cpp 的同一条推理路径上比较块宽

### 平台复用范围

本项目提供 [DiffuSpace/dllm.cpp](https://github.com/DiffuSpace/dllm.cpp) 的源码补丁、实验调度和分析脚本，包内不附模型或上游仓库。目标程序是 llama-speculative-self。当前没有直接依赖 Diffulex 或 DeepInfer，也没有移植完整的 Diffulex 状态机。这里沿用上游的 masked-block 自推测解码。独立 MBD 算法、KV 预取和全模型卸载尚未实现。

| 位置 | 上游保留的功能 | 本项目改动 |
|---|---|---|
| examples/speculative-self/speculative-self.cpp | 加载模型、预填充、发出 token、维护位置和结束条件 | 每轮复制 opt 并设置 step_opt.width，调用原 common_self_spec_step 后按实际宽度记录反馈 |
| common 自推测实现 | 草稿生成、验证、接受、提交和必要的重放 | 保留原调用，不改接受规则 |
| ggml/src/ggml-cpu/ggml-cpu.c | 原 CPU 算子分发 | 在 MUL_MAT_ID 前判断是否命中目标层，其他情况走原算子 |
| GGML CUDA 后端 | 量化矩阵乘和图执行 | 选中层的专家下投影使用缓存槽位与重映射后的 ID |
| Python | 调用上游程序 | 准备输入、独立校准、生成配置、核对结果。v6 的文件回放不运行语言模型 |

### 无 GPU 检查补丁

在项目根目录运行。前两条只需 Python 3.11+。其余命令需要已有的本地 dllm.cpp Git 仓库，将 UPSTREAM 设为仓库路径。audit 读取 HEAD 的已提交源码，跳过工作区内尚未提交的改动。prepare-only 输出受影响的文件、补丁和提交号，不修改原仓库。git apply --check 应指向同一提交且未打补丁的工作区。

```bash
python -B -m unittest discover -s tests
python deploy.py plan --stage-trace 8 --smoke
UPSTREAM=/path/to/dllm.cpp
python stage.py audit --source "$UPSTREAM"
python stage.py build --prepare-only --source "$UPSTREAM" --checkout runs/preview-v7
git -C "$UPSTREAM" apply --check "$PWD/runs/preview-v7/dllm-stage.patch"
```

兼容性检查会试装路由采集、原 v3 动态策略和当前搬运补丁，分别验证插入点。检查通过仅说明源码位置匹配。预览目录只包含改动文件，实际编译请使用新的独立目录。自动构建会安装补丁，无需手工重复应用。

### Linux GPU 上的最小对照

环境依赖和自备权重方法见 v3。已有对应提交、模型与宽度的 v3 路由时可直接复用。首次短跑示例如下。--fetch 允许下载模型。离线环境可将 --fetch 换成 --model，并传入 --source、--requests 指向本地文件。自备模型也须在 stage.py run 传入相同的 --model。

```bash
export CUDA_VISIBLE_DEVICES=0
python deploy.py all --stage-trace 8 --fetch --smoke --out runs/v7-inputs
python stage.py build --source build-clover/trace --checkout build-clover/stage-v7
python stage.py run --checkout build-clover/stage-v7 --routes runs/v7-inputs/routes \
    --layers 0 1 --cache-mib 128 --dram-mib 256 --read-kib 4096 \
    --width 8 --compare-widths 4 8 16 32 --with-ar --smoke --out runs/check-v7
python stage.py report runs/check-v7
```

--stage-trace 8 只采一次 CPU MoE 放置下的块路由，模型的其他部分仍使用 GPU。--width 8 指定分配专家槽位所用的路由。--compare-widths 指定真正参加校准和计时的候选块宽。所有组共用同一份分配和 GGUF 文件路径。v7 宽度实验关闭草稿预取，避免异步在途读取干扰单轮计费。需要评测预取时使用 v6 的固定宽度命令。

1. 取前 6 条校准请求，逐个候选宽度调用同一份带搬运补丁的程序。按真实轮次统计接受前缀、完整耗时、槽位等待、文件读取、权重访问与传输字节。校准组之间输出 token 不一致时停止。其余请求用于评测，校准和评测均独立预热。
2. 每轮以预计耗时除以预计可提交 token 数选宽。计算项从整轮耗时扣除槽位等待。文件读取已经包含在等待内，因此每字节搬运代价由等待时间减去文件读取时间得到，包含调度和内存中转开销。按字节估算 GPU 及 DRAM 未命中率。接受长度只统计已接受前缀和第一次拒绝，估计产出时考虑剩余生成长度。
3. 复用 v3 的接受率反馈。最近观测按 0.8 衰减，搬运各项分别保留 4 份校准先验，接受率保留 8 份先验。每条请求重置。Python 使用之前轮次的记录重新计算下一轮决策，并与 C++ 结果核对。逐轮字节数和等待时间还会与逐层汇总交叉检查。
4. 读 width_summary.csv 的 speedup_vs_best，超过 1 表示动态策略在相同输出下快于留出集上最快的固定宽度。固定组有任一无效就留空。width_changes 统计请求内切换次数。width_decisions.csv 保留每轮实际选择，stage_comparison.csv 列出各组相对动态组的结果。跨宽度允许接受长度不同，输出 token 必须相同。带 AR 的六组正式实验应重新采集完整输入，移除两处 --smoke，指定 --repeats 6，并使用新的输出目录。

当前验证包括本机 Python 测试、上游运行器源码和 CPU 分发语句的插入点检查、临时仓库补丁校验，以及使用 GGML/GGUF 头文件和 CUDA 接口声明替身的 C++ 静态检查。没有在完整上游仓库完成原生构建、真实模型运行或 GPU 性能评测。以下各版中的合成表格不能作为 v7 的性能数据。

## v6 文件读取、DRAM 缓存与 GPU 专家槽位

这一版研究同一组 top-8 路由在不同调度粒度下需要读取多少权重。提供可在无 GPU 机器运行的文件回放，以及接入 dllm.cpp 的实验性 C++ 路径。后者仍只接管选中层解码期的专家下投影。

### 本机复现

Python 3.11+，下面三条命令只用标准库。在项目根目录运行，输出请使用新目录。

```bash
python -B -m unittest discover -s tests
python -B io_replay.py --out runs/io-check
python -B io_replay.py --out runs/io-five --seed 19 20 21 22 23 --repeats 8
```

每个种子生成一个 32 MiB 临时二进制文件，包含第 0、12 层的合成张量，每层 256 个专家，每个 64 KiB。文件在输出目录所在卷创建，回放结束后清理。每轮包括一次草稿路由和一次验证路由，共 12 轮。设备缓存由 CPU 对象模拟，每层 32 个槽位，主机缓存跨层共享 6 MiB。单次合并最多 1 MiB，跳过不连续的 ID。每批先保护命中权重，异步提交缺失列表，在后台读取时整理待淘汰的槽位，然后等待数据。没有模拟计算延迟或 GPU 带宽。

所有分组使用完全相同的层、位置和路由顺序。token 组把同一层内的路由拆成单个位置，block 组可同时看到 8 个位置并按容量分批。二者都逐专家读。merged 在 block 的基础上合并相邻的缺失权重，no_dram 在 merged 的基础上将 DRAM 容量设为 0。这个对照仅隔离访问粒度，真实 AR 的层间顺序、接受率及重放成本需另用 --with-ar 评测。

计时前逐批用 BLAKE2b 校验权重，计时期间核对传输计数。各组共用相同的 readinto 和逐专家复制逻辑，每次从空应用缓存启动，组间轮换执行顺序。没有清空系统页缓存，验证阶段还会预热文件。file_reads 统计应用读取调用，file_bytes 是这些调用返回的字节数，两者均不可等同于物理 SSD 读数。

### 本机合成回放结果

examples/v6/io_summary.csv 汇总 5 个种子，每个种子文件夹包含 manifest.json、8 轮 runs.csv 和 summary.csv。表内次数及数据量取每个种子一次回放的均值，时间先取各种子的中位数，再对种子取平均。

| 分组 | 模拟设备加载次数 | 文件读取次数 | 读取 MiB | 回放时间 ms |
|---|---:|---:|---:|---:|
| token | 597.4 | 338.8 | 21.1750 | 65.22 |
| block | 500.4 | 223.0 | 13.9375 | 27.79 |
| merged | 500.4 | 163.8 | 13.9375 | 26.17 |
| no_dram | 500.4 | 348.6 | 31.2750 | 52.68 |

按各组均值计算，block 相比 token 少读 34.18% 的文件字节。merged 相比 block 减少 26.55% 的读取调用，字节数保持不变。merged 相比 no_dram 少读 55.44% 的文件字节。此处耗时还包含 Python 线程调度、缓存维护和内存复制。不能据此推断真实模型吞吐、SSD 带宽或端到端加速比。

### Linux 单卡接入

先按 v3 说明安装依赖，准备同一份 GGUF 和真实轨迹。已有 v3 构建和路径时跳过第一条 Python 命令。v6 更改了 --clover-layout 输出，需重新构建独立目录。

```bash
export CUDA_VISIBLE_DEVICES=0
python deploy.py all --fetch --smoke --out runs/check-v3
python stage.py build --checkout build-clover/stage-v6
python stage.py run --checkout build-clover/stage-v6 --routes runs/check-v3/routes \
    --layers 0 1 --cache-mib 128 --dram-mib 256 --read-kib 4096 \
    --width 8 --budget 2 --with-ar --smoke --out runs/check-v6
python stage.py report runs/check-v6
```

1. --cache-mib 约束 GPU 专家权重有效载荷，--dram-mib 约束全局 DRAM LRU 的驻留权重。省略 --dram-mib 沿用 v5 的原始内存路径，设为 0 走文件读取并跳过 DRAM 缓存。--read-kib 限制一次合并的字节数，最少读取一个完整专家，设为 0 禁用合并。它不会把单个专家拆成多次读取。
2. --clover-layout 从单文件 GGUF 数据区基址和张量偏移计算绝对地址，用 GGML 的量化步长定位专家。仅处理连续的 256 专家张量。每批 GPU 缺失只提交一个共享队列任务，先处理 DRAM 命中，再按文件地址合并读取，按原槽位写回。复制线程串行执行文件读取、锁页中转及 CUDA 复制，批内共用一个完成信号。预取有机会与前台计算重叠，未验证实际重叠率。
3. mapped 组和 demand 组共用 GPU 槽位分配与计算路径。前者使用 GGML 的原权重缓冲，后者显式读取文件。两者的逐层加载次数、token、接受长度不匹配时不报告该对加速比。随后看 uniform 对 demand、demand 对 prefetch 和 ar 对 demand。六组正式评测建议 --repeats 6，并切换到完整轨迹。避免跨组调整上下文、线程数或模型。
4. stage_layers.csv 逐层记录 dram_hits、file_experts、file_reads、file_bytes 和 read_us。每层检查 dram_hits + file_experts 等于 demand + issued。read_us 只含文件定位与读取，可能已经包含在 slot_wait_us 中，二者不能直接相加。stage_summary.csv 另含 dram_hit_rate 和 file_bytes_per_token。cpu 和 mapped 没有走显式文件路径，相关计数的零值不代表进程没有文件访问。

**边界**：原模型仍由 dllm.cpp 加载，预填充等步骤可以触碰原权重映射。应用缓存上限不约束原映射、系统页缓存、合并读缓冲、锁页中转区、KV 或计算图。尚未实现整个模型的常驻内存控制。本机已验证 Python 文件回放与静态检查，C++ 检查采用真实 GGML/GGUF 头文件和 CUDA 接口声明替身。MinGW 因系统 DLL 重定位错误无法启动，原生测试、量化模型和 CUDA 自检均待验证。

## v5 多层专家缓存与全局预算

本版在 v4 基础上增加多个下投影层同时参与搬运的实验。默认单层参数仍可使用。全局预算只覆盖选中层的专家下投影权重有效载荷，不能直接当作显卡总显存。KV、图缓冲、激活、分配器开销和其他权重要另留空间。门投影和上投影未接管。分配在评测前固定，请求间清空缓存。每层有独立的槽位、LRU 和草稿预测表，所有层共享一个 FIFO 复制线程、一条 CUDA 流和一块按最大专家尺寸分配的锁页缓冲。

### 无 GPU 复现

Python 3.11+ 可运行测试和合成回放，最后的画图命令需要 matplotlib。以下命令在包内项目根目录用 Bash 执行。每次选择新的输出目录。

```bash
python -m unittest discover -s tests
python stage.py build --plan
for seed in 19 20 21 22 23; do
    python demo.py "runs/demo-seed-$seed" --seed "$seed"
    python allocation.py "runs/demo-seed-$seed" --out "runs/v5-seed-$seed"
done
python plot_allocation.py runs/v5-seed-{19,20,21,22,23} --out runs/v5-report
```

examples/v5 下有全部种子的汇总、逐层明细和对照图。合成器采用 40 层、256 个专家、top-8 和宽度 8，每个种子有 6 条校准请求和 3 条留出请求。每条请求有 3 轮，接受长度固定为 3、7、3。每个专家按 786432 字节估算。合成器特意让各层路由的随机部分具有不同的取值范围，因此这些数据只能检查策略行为。没有加载真实模型，也没有测量速度。

| 权重缓存上限 MiB | 留出集平均少搬运 | 5 个种子的范围 |
|---:|---:|---:|
| 240 | 0.00% | 0.00% 至 0.00% |
| 480 | 1.99% | 1.80% 至 2.18% |
| 720 | 1.56% | 1.30% 至 1.86% |
| 960 | 0.21% | −0.10% 至 0.48% |
| 1440 | 0.72% | 0.52% 至 0.96% |
| 1920 | 1.11% | 0.97% 至 1.30% |
| 2880 | 1.03% | 0.88% 至 1.13% |
| 3840 | 0.00% | 0.00% 至 0.00% |

每个种子的节省比例等于 1 减去按路由分配的留出搬运量与均分搬运量的比值，再取算术平均。240 MiB 刚好满足每层 8 个槽位。960 MiB 的种子 22 多搬了约 0.10%，说明校准期节省不保证在留出请求上复现。预算档位和模拟权重大小可通过 --cache-mib 和 --expert-bytes 改动。多次运行汇总时保持各次设置一致。

### 分配算法

1. 从 v3 首轮 CPU MoE 固定宽度路由提取校准请求。每层独立回放草稿、验证和必要的重放，按请求冷启动。每批容纳尽量多的完整 token，先保护命中槽位，再按首次访问顺序更新 LRU。
2. uniform 按槽位轮流均分，最后一轮按层号分配剩余可用容量。每层至少 8 个、至多 256 个槽。实际各层权重字节数可以不同。
3. demand 使用多选背包动态规划，在同一字节上限下最小化校准期间按需搬运的总字节数。每层候选为 8 的倍数，额外包含均分值和可行上限。相同代价优先接近均分。只保证在候选集合内对校准目标最优。实际占用可能低于上限，检查 allocation.csv 的两列 cache_bytes。没有使用留出路由做分配。
4. prefetch 复用 demand 的层容量，每层每轮的预取上限由 --budget 给出。ar 也复用 demand 的容量。两者均不参与训练分配器。

### Linux 单卡实验

先按 v3 说明配置依赖，只有缺少 v3 轨迹时才执行第一条 Python 命令。如果 v4 已经编译过，请为 v5 选择新目录。以下从两层短跑开始。

```bash
export CUDA_VISIBLE_DEVICES=0
python deploy.py all --fetch --smoke --out runs/check-v3
python stage.py build --checkout build-clover/stage-v5
python stage.py run --checkout build-clover/stage-v5 --routes runs/check-v3/routes \
    --layers 0 1 --cache-mib 128 --width 8 --budget 2 --with-ar --smoke --out runs/check-v5
python stage.py report runs/check-v5
```

build 自动执行 FP32 自检，其中两个投影共用传输队列，专家编号相同、权重符号相反。run 调用 --clover-layout 读取 GGUF 张量元数据，无需为此加载权重。运行时核验实际层号、权重步长、每层投影调用次数、预取计数和字节上限。CPU 组不走缓存，其他组记录逐请求逐层的 stage_layers.csv。若层未命中补丁或程序检测到错配，先查看对应 runner.log。两层通过后可试 4 层、8 层和 --layers all，结合实际权重步长调整预算。用 --repeats 5 平衡含 AR 的五组顺序，正式实验请切换到完整 v3 路由并去掉 --smoke。

先看 stage_comparison.csv 的 uniform 对 demand，再看 demand 对 prefetch 和 ar 对 demand。对照两列槽位完全一致时只能检查计时噪声。若没有空槽可预取，对应比较无效，其他有效配对仍会写出。单看字节数无法推断 GPU 加速比，尤其要关注分批次数和等待时间是否增加。

本机测试覆盖 Python 流程、合成对照和 C++ 静态检查。静态检查使用 GGML 与 GGUF 头文件和 CUDA 声明替身，原生编译、GPU 自检、真实路由及吞吐均待硬件验证。

## v4 单层专家搬运与预取

本版要回答两个问题。对同一层的专家下投影，把权重从主机搬到 GPU 计算能否抵消传输开销？在计算路径相同的前提下，利用草稿路由预取能否缩短解码时间？

当前是实验性实现。本地只验证了 Python 流程、补丁插入点和 C++ 静态检查，CUDA 接口使用了声明替身。尚无 GPU 编译、量化模型正确性或加速数据。examples 下的图表是早期合成回放样例。

### 启动

使用下节 v3 的 Linux 环境、同一个 GGUF 和同一份 dllm.cpp 提交。仅暴露一张 GPU。在项目根目录执行，已有 v3 路由和源码时可跳过第一条 Python 命令。

```bash
export CUDA_VISIBLE_DEVICES=0
python deploy.py all --fetch --smoke --out runs/check-v3
python stage.py build
python stage.py run --routes runs/check-v3/routes --out runs/check-v4 --smoke \
    --layer 0 --width 8 --slots 64 --budget 2 --with-ar
python stage.py report runs/check-v4
```

无 GPU 时可执行 `python stage.py build --plan` 和 `python -m unittest discover -s tests`。有卡时也可先执行 `python deploy.py build`、`python stage.py build`，通过自检后再下载模型。v4 从 build-clover/trace 克隆干净提交到新的 build-clover/stage，独立静态编译。指定其他目录时，build 传入 --source 和 --checkout，run 传入相同的 --checkout。重新编译已有补丁树可执行下面两条命令。若改了本项目的头文件或补丁脚本，请用新目录重新安装。

```bash
cmake --build build-clover/stage/build --parallel 8 --target llama-speculative-self
build-clover/stage/build/bin/llama-speculative-self --clover-check
```

build 自动执行上述自检。它构造 256 个 FP32 专家、3 个 token 和每个 token 的 8 个路由，用 8 个槽位强制分批替换，再用 18 个槽位检查预取复用。每个输出元素都和主机点积比对。此测试直接调用投影模块，CPU 分发和 GGUF 量化路径还需要真实模型短跑验证。

### 实验分组

| 分组 | 指定层下投影 | 用途 |
|---|---|---|
| cpu | 保留 CPU 计算 | 测量搬运和 GPU 计算的净收益 |
| demand | 缺失才搬运，GPU 计算 | 隔离预取的影响 |
| prefetch | 草稿最后一个分批发出预取，GPU 计算 | 与 demand 比较 |
| ar（可选） | 逐 token 解码，复用 demand 的搬运和缓存配置 | 估计块解码相对逐 token 的收益 |

三组同一程序、--cpu-moe、禁用 op offload 和额外权重缓冲格式，固定宽度、贪心解码、rollback=0。指定层只接管解码期 blk.L.ffn_down_exps.weight，保留完整 top-8，假设 40 层、每层 256 个专家、连续主机权重、FP32 激活及输出。每次请求从空专家缓存开始。其他层、预填充、门投影和上投影保持原执行路径。缓存不足时按 token 切分，先锁定本批要用的命中槽位，再加载缺失专家。单个后台线程经锁页内存复制权重，每次复制完成才处理下一项。只允许与计算重叠，实际重叠程度需另行测量。

默认从 v3 对应宽度的首轮 CPU MoE 路由取前 6 条请求做校准，按草稿中最常见的专家建立验证阶段新增专家的排序表。运行时排除已在草稿或缓存中的专家，最多预取 --budget 个。其余输入用作独立评测。--smoke 最多用 3 条、每条最多 32 个输出 token、每组一次。正式评测按轮次轮换三组顺序，默认 3 轮。使用自定义路径或校准数量时，传入匹配的 --model 和 --calibration。

```bash
python deploy.py run --out runs/full-v3
for width in 4 8 16; do
    python stage.py run --routes runs/full-v3/routes --out "runs/stage-${width}" \
        --width "$width" --layer 0 --slots 64 --budget 2 --with-ar --repeats 4 || break
done
```

### 判断结果

1. 先查 stage_comparison.csv。分别检查 cpu 对 demand、demand 对 prefetch 的输出 token 和每轮接受长度。任一对不一致时该对 speedup 留空，程序返回非零，另一对单独判定。无投影调用或未发出预取也不报告相应收益。遇到 coverage mismatch，先看 runner.log 中模型放置、权重名和重打包情况。每轮应有草稿和验证各一次，部分接受且关闭回滚时另有一次重放。
2. stage_summary.csv 给出各组总量，stage_requests.csv 保留逐请求明细。tok_s 使用首个到最后一个输出 token 的时间差，不含预填充和请求末尾排空时间。speedup 为基线总解码时间除以候选组总解码时间。slot_wait_us 包含槽位查询、调度和等待，drain_us 单列。weight_bytes 仅为该投影提交的主机到 GPU 专家权重字节，排除激活、路由、结果回传和其他算子。cpu 行的零值表示没有经本模块搬运。
3. 每次预取按首次使用时状态只计一次。prefetch_ready 为已完成，prefetch_pending 为仍需等待，prefetch_unused 为到淘汰或请求结束都未使用。三者之和应等于 issued。timely_fraction 是 ready 占 issued 的比例。若 unused 高，先降低预算或改预测。若 pending 高，检查发出时机和队列。若 ready 高但解码未加快，重点看额外搬运、缓存污染和同步成本。
4. 加 --with-ar 后，另看 ar 对 demand。AR 没有接受长度，只核对每条输出 token 和投影次数。speedup 大于 1 表示块解码更快，weight_byte_ratio 小于 1 表示块解码搬运的该层专家字节更少。两个指标可能方向不同，草稿、验证和重放都会产生成本。先看同宽度配对，再比较宽度 4、8、16 的 bytes_per_token、等待时间与吞吐。正式四组推荐用 4 轮平衡顺序。单层结果仍需多层验证。目前未接入直接 SSD 读取、KV 预取或整层 MoE 卸载。

## v3 快速入口

本版提供动态块宽、独立 C++ 专家缓存和复制队列、CUDA 传输自检与 Linux 实验脚本。新实验优先按本节运行。下方保留旧版手动步骤，便于只跑固定宽度或离线回放。

本机无需 GPU 即可检查 Python 流程并预览将执行的命令。Linux 装有支持 C++17 的编译器时，可以另跑 native 阶段做原生线程和缓存测试。

```bash
python -m unittest discover -s tests -v
python deploy.py plan --smoke
python deploy.py native
```

实验机需要 Linux、Python 3.11+、Git、CMake、C++17、CUDA Toolkit 和支持所选 CUDA 版本的 NVIDIA 驱动。下列命令从项目目录执行。第一次建议只跑短实验。--fetch 显式允许下载缺失的 Q4_0 权重，已有文件时改用 --model /path/to/model.gguf。请先确认模型和构建目录所在分区可用空间。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install transformers huggingface_hub "matplotlib>=3.7"
export CUDA_VISIBLE_DEVICES=0
python deploy.py all --fetch --smoke --out runs/check-v3
python deploy.py run --out runs/full-v3
```

短实验仍需完整模型加载。默认使用 6 条校准请求、最多 3 条留出请求、32 个输出 token 上限和 1 轮计时。完整实验默认 6 条校准、24 条留出、128 个输出 token 上限、3 轮计时。传入 --requests 时保留文件中的生成长度限制，短实验额外截断至 32。若首次用自定义路径，第二条 run 命令也应传入相同的 --model、--build 及输入参数。

可以先单独运行 python deploy.py build，验证原生组件与 CUDA 后再下载模型。构建脚本会复制两份相同提交的 dllm.cpp，分别装入路由回调和块宽策略。新建构建目录时可用 --source 指定本地 Git 仓库，用 --revision 固定提交。重复构建沿用已有源码，切换版本或升级补丁请指定新的 --build 目录。离线机器可用 --source、--model 和 --requests 指向本地资源，跳过外部下载与分词。每次运行使用新的 --out 路径。

### 读结果

1. build-clover/copy.json 保存固定大小、锁页主存到 GPU 的连续传输有效带宽。--expert-bytes 默认 786432 字节，是示例大小，真实实验应先核实量化后每个专家的字节数。有效带宽含提交开销，回放不再另加启动延迟。
2. routes 目录保存固定宽度的原始路由、缓存回放和图表。宽度默认为 4、8、16，另加 0 作为 AR 对照。profiles 目录只用校准子集得到每个宽度的代价参数。测速阶段使用 heldout.json，脚本拒绝校准与留出之间重复的 token 化输入。
3. timing/decisions.csv 记录每次动态选择的宽度和接受数。timing/adaptive.csv 的 ratio_to_best 是动态吞吐量除以同一放置、同一任务下最快的固定分块吞吐量。大于 1 表示超过这组固定候选。AR 对照见 comparison.csv。首轮固定组还会与路由版逐条核对 token 和接受长度，若检查失败，相关结果不能作为性能结论。
4. 检查各运行目录下的 runner.log，确认实际权重放置和是否发生自动回退。若实验脚本中途停止，保留该目录用于排查，避免只看提前生成的部分汇总。

### 策略的适用范围

widths.py 使用固定宽度轨迹回放每层冷启动 LRU，估计每轮独立专家需求数、命中率和分阶段计算代价。计算耗时采用 offload.Config 中的假设值，隐藏时间默认设为零。每个候选宽度的预测代价等于每轮计算加上未隐藏的传输时间，再除以预计输出 token 数。传输成本按每个未命中专家的假设搬运量和实测带宽推算。当前代理成本适合研究宽度调度，不能解释成 dllm.cpp 已经在动态搬运专家。

native/width_policy.h 对每条请求独立更新接受概率。通过的候选各计一次成功，只把第一次拒绝计为失败，未检查的位置不计入分母。反馈每轮衰减为原来的 0.8，校准先验权重为 8。预计输出用截断的几何级数，包含拒绝后产生的下一个 token，受剩余输出预算限制。命中率是校准估计值，只有接受统计在线更新。当前策略固定使用 greedy 和 rollback=0，动态组不会自动切换到 AR。

native/expert_cache.h 提供单调度线程、单 FIFO 复制线程的原型。acquire 返回可等待的槽位租约，进行中的同一专家只提交一次。释放租约前需保证使用该槽位的计算已完成。缓存不足时返回空租约，由调用方选择回退。prefetch 消费外部排好序的专家列表。native/cuda_check.cu 用合成字节验证异步 H2D、槽位复用和数据完整性，复制线程在每次复制后同步对应流。此缓存尚未接管模型的 MoE 算子。动态块宽补丁独立修改 standalone runner 的逐轮宽度。

本次本机测试范围为 Python 模拟运行、Clang 静态检查与编译期公式断言。Linux 原生线程、真实 CUDA、上游完整编译和 Clover 性能需要实验机验证。

研究问题是同一份模型在 CPU 分担专家计算时，分块自推测相对于逐 token 解码的加速比怎样变化。实验用 [dllm.cpp 的独立运行器](https://github.com/DiffuSpace/dllm.cpp/tree/main/examples/speculative-self)。本目录可独立放在实验机上，测速不需要改上游代码。可选的 C++ 路由采集单独编译。

## 本机验证

Python 3.11+。单元测试只需要标准库，在本目录运行。

```bash
python -m unittest discover -s tests -v
```

测试用合成输出与模拟路由覆盖四组对照、分歧、缺行、回滚和逐层统计。这里没有真实 Clover 性能数据。30 条自编输入按数学、代码、对话交替排列，用于系统实验，不能当作标准准确率评测集。

### 无 GPU 跑完整示例

在解压后的 clover-offload 目录运行。demo.py 和 replay.py 只用标准库，画图时另装 matplotlib。每次生成示例请使用新目录。

```bash
python demo.py runs/demo
python -m pip install "matplotlib>=3.7"
python charts.py runs/demo
```

示例固定随机种子，包含 AR 和宽度 8 两组**合成路由**。每组 9 条请求，前 6 条只用于校准，后 3 条用于回放。每请求 16 个新增输出位置，40 层、逐位置 top-8。自推测的 3 轮分别接受 3、7、3 个候选，部分接受时包含重放。为检查文件接口，示例用位置序号填充时间戳，禁止用于测速。图中的热点、层间差异和耗时由人工规则生成，不能据此推断真实模型加速。

用同一批路由改变条件。--output 单独保存统计，省略时会刷新源目录中的 CSV 和 simulation.json。改参数后请重新画图。

```bash
python replay.py runs/demo --warm-start --capacity 8 16 32 64 128 --bandwidth-gbps 16 --output runs/link16
python charts.py runs/link16
python replay.py runs/demo --warm-start --prefetch 0 --output runs/no-prefetch
python tests/test_sweep.py runs/grid
```

最后一条命令会在新目录内生成 8、16、24、32 GB/s × 两种初始状态 × 五档容量的回放结果，校验传输计数和时间守恒，合并输出 sweep.csv。压缩包 examples 中的示例图对应 24 GB/s、热门集合初始化。

## 实验机准备

在 Linux + CUDA 上从本目录执行。已有模型可用 --model 指定 GGUF 绝对路径，已有引擎可用 --runner 指定可执行文件。建议首轮只暴露一张卡。

```bash
git clone https://github.com/DiffuSpace/dllm.cpp.git
cmake -S dllm.cpp -B dllm.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DGGML_CUDA=ON
cmake --build dllm.cpp/build --parallel 8 --target llama-speculative-self
python3 -m venv .venv
source .venv/bin/activate
python -m pip install transformers huggingface_hub
hf download Diffuspace/Clover-35B-A3B-Preview-GGUF Clover-35B-A3B-Preview-Q4_0.gguf --local-dir models
python bench.py prepare --output requests.json
python bench.py run --dry-run --out runs/plan
```

prepare 仅使用 tokenizer 和聊天模板，关闭 thinking。也可用 --tokenizer 指向与 GGUF 配套的本地目录。保留 requests.json 避免不同机器再次套模板。dry-run 只建清单，无需权重和可执行文件。已分词输入是 JSON 数组，每条格式如下，索引由脚本重新分配。

```json
[{"task":"math","tokens":[1,2,3],"request":{"max_tokens":128}}]
```

## 先做四组对照

```bash
export CUDA_VISIBLE_DEVICES=0
python bench.py prepare --max-tokens 64 --output short.json
python bench.py run --requests short.json --out runs/check --repeats 1 --warmup 1
python bench.py run --out runs/baseline
python bench.py report runs/baseline
```

每次 run 使用新目录。默认 3 轮，每个配置每轮启动一个进程，先跑 3 条预热，再跑全部输入。每轮轮换配置顺序。固定 greedy、模型默认 8 个验证专家、两项动态 bias 为 0。可选 --widths 4 8 16、--threads 8、--ctx 4096。独立追加 --rollback 1 检查状态回滚路径，默认值 0 使用恢复和重放。宽度含 pending token，预留额外空间避免输出尾部触发 AR 回退。

| 组别 | 放置请求 | 解码 |
|---|---|---|
| gpu-0 | -ngl 99 | AR |
| gpu-16 | -ngl 99 | 自推测 |
| cpu-0 | -ngl 99 --cpu-moe | AR |
| cpu-16 | -ngl 99 --cpu-moe | 自推测 |

先看各目录的 runner.log，核实实际放置和量化方式。gpu 仅表示请求尽量驻留 GPU。cpu 仍使用 GPU，其结果反映 CPU 端专家分担。动态搬运权重的效果需额外实测。manifest.json 保存输入和权重摘要、Git 信息和设备信息。各组 command.json 和 results.jsonl 保留命令和上游原始输出。环境变量和 Git 状态中可能含有本机路径，分享前请检查。

| 输出 | 解读 |
|---|---|
| requests.csv | 每个请求的首个分歧位置（从 0 开始）、各阶段耗时和接受数等 |
| summary.csv | 各任务及全量 tok/s、平均 TTFT、TPOT、请求耗时和 P95 间隔 |
| comparison.csv | GPU 分块加速比、CPU MoE 分块加速比及两者之比 relative_gain |

对照基准是首轮 gpu-0。任一组 token 不一致，相应比较行标记无效且程序非零退出。先看 first_diff 和原始输出，确认是否存在浮点差异或提前停止。对照结果不能自动解释成预取收益。速度用首 token 之后的实际输出数之和除以对应解码时间之和，最后一轮通过验证但未输出的 token 不计入分子。TTFT 不含模型加载，P95 分别统计全部输出间隔和仅正值间隔。[参考计时口径](https://github.com/DiffuSpace/dllm.cpp/blob/main/docs/performance.md)。

## 可选实验：获取路由并在 CPU 上回放

先保留测速用的干净源码。下面通过独立的 Git worktree 跟随同一提交，instrument.py 仅改动该副本的 examples/speculative-self。这个适配层需在实验机编译和验证。若上游符号、算子融合或权重名改变，可先检查 runner 源码与 route_trace.h 中的匹配条件。

```bash
git -C dllm.cpp worktree add --detach ../dllm-trace HEAD
python instrument.py dllm-trace
cmake -S dllm-trace -B dllm-trace/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DGGML_CUDA=ON
cmake --build dllm-trace/build --parallel 8 --target llama-speculative-self
python bench.py run --trace --runner dllm-trace/build/bin/llama-speculative-self --requests short.json --out runs/routes --repeats 1 --warmup 0
python replay.py runs/routes --calibration 6 --capacity 64 128 192 --warm-start
python charts.py runs/routes
```

采集器在解码阶段用 GGML 回调读取专家 down projection 的路由索引，按轮次写入 routes.jsonl。回调会产生同步开销，采集轮次不用于测速。每个轮头包含请求序号和轮次，随后每行记录一层的 [层号, 每位置专家列表]。解析器根据 runner 的 accepted_lengths 和 rollback 区分起草、验证和必要的重放。要求每次完整前向都有 40 层且每位置选择 8 个专家，缺少任何一层会报错。若后端融合隐藏了这些算子，需调整采集位置。首次上卡请先核对采集前后输出 token 一致。

- layers.csv 给出每层每阶段的平均专家并集大小、每个不同专家服务的平均路由次数、验证专家被同轮草稿覆盖的比例。覆盖率按层集合交集之和除以相应验证集合大小之和。
- cache.csv 以实验组、重复编号、每层容量和策略为单位计数。simulation.json 保存参数与来源。层内一次前向只对不同专家计一次需求，统计包含重放，不计 prefill、共享专家与初始驻留开销。

## 策略与校准

校准阶段只读前 --calibration 条非预热请求，测试阶段冻结统计量。静态集合常驻。指定 --warm-start 会让动态组在每条请求开始时使用同一热门集合，省略时动态组冷启动。比较策略时应固定初始化方式。AR 只跑前三种策略。

| 策略 | 行为 |
|---|---|
| static | 按校准集逐层统计路由频次，固定高频专家 |
| lru | 每次前向后按位置访问顺序更新最近使用记录 |
| frequency | 当前前向内多次访问的专家优先保留，相同频次按最近使用排序 |
| retain | 起草后按下一次验证可能用到的概率保留已可用专家，不发起额外搬运 |
| prefetch | 在 retain 基础上预取预测的新增专家，每层最多 --prefetch 个 |
| bounded | 再限制预取数，使这些复制能在当前层的起草计算期间完成 |

对起草集合内的专家，用校准集中同层同时参与验证的次数估计复用概率，采用加一平滑。对集合外的专家，以本轮起草中最常用的专家为条件，估计其验证阶段新增概率，并用两个先验样本向该层平均值收缩。当前草稿和缓存之外的候选才允许预取。若满载，候选分数需高于被替换者。平分时优先保留原有专家。上述三种草稿策略在验证和重放后都执行 LRU。

## 传输模型与读数

对所有路由统一假设缺失的专家权重从 DRAM 上传 GPU。即使采集组叫 cpu，这里测算的也是该路由下假设的权重搬运开销。独立的持续缓存按每层专家槽位限额，当前层工作区和传输暂存空间另计且不模拟容量。所有层共享单条先进先出复制队列。预取在本层按需传输完成后发出，立刻预留缓存槽位，允许与当前层计算重叠。未完成的副本若被使用，只等剩余时间。错误预取也可能阻塞后续传输，请求结束时计入排空时间。

单次复制耗时（微秒）等于 setup_us + expert_bytes / (1000 × bandwidth_gbps)，带宽单位为十进制 GB/s。默认每专家 786432 字节、24 GB/s、每次启动 2 微秒，AR、起草、验证和重放每层分别为 20、45、55、25 微秒，最多预取 4 个专家。**全部是可替换的假设参数**。运行 python replay.py --help 查看参数。上卡后需用实际专家大小、有效带宽与独立测得的分阶段计算耗时校准。本模型未覆盖 CPU 专家计算、SSD、激活、KV、预测开销、跨请求复用或拷贝与计算的带宽竞争。

| 字段 | 解释 |
|---|---|
| misses_per_token | 每个新增输出的按需传输数，已发出的预取不重复计入 |
| bytes_per_token | 每个新增输出的全部传输字节，包含错误预取 |
| timely / late / unused | 同层验证开始时已完成、仍需等待、当次验证未使用的预取数，三者之和为 prefetches |
| wasted_bytes | 当次验证未使用的预取字节，之后仍可能命中 |
| stall_ms_per_token | 每个新增输出无法隐藏的模拟传输等待，包括排队 |
| overlap_ms_per_token | 每个新增输出由计算覆盖的传输服务时间 |
| modeled_ms_per_token | 每个新增输出的假设计算时间与模拟等待之和 |

解读时先比较 retain 和 lru，再比较 prefetch、bounded 和 retain。用 --prefetch 0 时后三者应一致。若按需传输下降而等待上升，要检查错误预取、替换和排队。先对齐计时与采集的实际输出，再比较不同运行组。

## 代码

- bench.py 准备输入、生成矩阵、调用上游运行器。
- report.py 校验配对结果和统计时延。
- instrument.py 和 route_trace.h 为可选的 C++ 采集层。
- replay.py 顺序读取轨迹，保留有限大小的逐层缓存。
- offload.py 负责预测、复制队列与耗时统计。
- demo.py 生成合成输入，charts.py 按组和重复编号输出图表。
- tests 目录包含基准、轨迹处理和传输模型测试。
