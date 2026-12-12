# Clover 单卡推理实验

研究问题是同一份模型在 CPU 分担专家计算时，分块自推测相对于逐 token 解码的加速比怎样变化。实验用 [dllm.cpp 的独立运行器](https://github.com/DiffuSpace/dllm.cpp/tree/main/examples/speculative-self)。本目录可独立放在实验机上，测速不需要改上游代码。可选的 C++ 路由采集单独编译。

## 本机验证

Python 3.11+。单元测试只需要标准库，在本目录运行。

```bash
python -m unittest discover -s tests -v
```

测试用合成输出与模拟路由覆盖四组对照、分歧、缺行、回滚和逐层统计。这里没有真实 Clover 性能数据。30 条自编输入按数学、代码、对话交替排列，用于系统实验，不能当作标准准确率评测集。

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
python replay.py runs/routes --calibration 6 --capacity 64 128 192
```

采集器在解码阶段用 GGML 回调读取专家 down projection 的路由索引，按轮次写入 routes.jsonl。回调会产生同步开销，采集轮次不用于测速。每个轮头包含请求序号和轮次，随后每行记录一层的 [层号, 每位置专家列表]。解析器根据 runner 的 accepted_lengths 和 rollback 区分起草、验证和必要的重放。要求每次完整前向都有 40 层且每位置选择 8 个专家，缺少任何一层会报错。若后端融合隐藏了这些算子，需调整采集位置。首次上卡请先核对采集前后输出 token 一致。

- layers.csv 给出每层每阶段的平均专家并集大小、每个不同专家服务的平均路由次数、验证专家被同轮草稿覆盖的比例。覆盖率按层集合交集之和除以相应验证集合大小之和。
- cache.csv 比较固定热门、LRU 与按当前前向访问频次保留专家三种策略。前 6 条有效请求校准热门集合，剩余请求用于回放。静态集合预驻留，动态缓存每条请求冷启动。容量按每层路由专家个数给出，层内一次前向对相同专家只计一次需求。忽略 prefill 和共享专家，统计包含重放。
- misses_per_token 是模拟未命中次数除以真实解码输出数。它没有建模具体传输带宽、DMA 重叠、SSD 页缓存或 CPU 计算。高覆盖率不代表新增预取有效，下一步应测实际缺失、及时到达率和不可隐藏的等待。先对齐计时与采集的输出，再比较跨组结果。

## 代码

- bench.py 准备输入、生成矩阵、调用上游运行器。
- report.py 校验配对结果和统计时延。
- instrument.py 和 route_trace.h 为可选的 C++ 采集层。
- replay.py 顺序读取轨迹，保留有限大小的逐层缓存。
- tests/test_bench.py 包含无硬件测试。
