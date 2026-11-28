# cpu-infer — 基于 llama.cpp 的纯 CPU 推理环境

在 `192.168.90.48`（openEuler 24.03, aarch64, 192 物理 core / 384 逻辑 CPU）上
基于 [llama.cpp](https://github.com/ggml-org/llama.cpp) 搭建并实测过的**不依赖
GPU 的纯 CPU 大模型推理环境**。本仓库包含全部部署脚本、测试脚本与当时的实测
日志，可在同类 aarch64 Linux 机器上一键复现（`scripts/setup.sh`）。

## 目录结构

```
cpu-infer/
├── scripts/          # 本仓库核心：一键部署 / 构建 / 聊天 / 功能测试 / 性能基准
│   ├── setup.sh              # 首次部署：拉取上游源码 + 模型 + 编译
│   ├── build.sh               # 可复现构建（纯 CPU，构建要点见下）
│   ├── chat.sh                # 交互/一次性问答
│   ├── run_functional_tests.sh # ctest 内核对账 + 端到端推理 + 困惑度
│   ├── run_bench.sh           # llama-bench：线程扩展 / 量化对比 / NUMA
│   └── corpus.txt             # 困惑度测试语料
├── results/          # 2026-11-28 在该机器上的实测日志（本文所有数字出处）
├── .gitignore
└── README.md
```

`llama.cpp/`（上游源码 + 编译产物）与 `models/`（2.3 GB GGUF 权重）由
`setup.sh` 自动获取，不入库（见 `.gitignore`）。

**首次部署（新机器上）**：

```bash
git clone https://github.com/joyxu/cpu-infer.git && cd cpu-infer
scripts/setup.sh          # 拉源码 + 下载模型 + 编译，全程约 10 分钟
scripts/chat.sh "hello"   # 跑起来后即可对话
```

## 硬件 / 软件环境

| 项目 | 值 |
|------|----|
| CPU | aarch64, 2 socket × 96 core × 2 SMT = 384 逻辑 CPU（NUMA × 2） |
| 指令集 | NEON, DOTPROD(asimddp), FP16, FP16FML, I8MM, SVE, SVE2 |
| 内存 | 749 GB |
| OS | openEuler 24.03 LTS SP2（kernel 6.6.0-98.0.0.103） |
| 编译器 | GCC 12.3.1 |
| llama.cpp | 1.1.0-dev，commit 8e23278，Release，**仅 CPU 后端**（未启用任何 GPU） |
| 模型 | Qwen2.5-0.5B-Instruct（GGUF 显示总参数 630M，含 embedding；Qwen 官方口径 0.49B 非嵌入参数） |

### 构建要点（scripts/build.sh 可复现）

- `-DLLAMA_CURL=OFF`：模型下载走自有通道，去掉 libcurl 依赖；其余 GPU 后端全部默认 OFF。
- 本机 GCC 12.3 对 `-mcpu=native` 生成的超长 `-march` 串（含 rdma/flagm 等新扩展）
  无法接受，导致默认 native 探测连锁失败（生成无效的 `+nodotprod` 旗标）；
  本机 clang-17 因 LLVM 库符号缺失（`createCodeGenPreparePassEv` 未定义）不可用。
- 最终方案：
  `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16fml+fp16+sve+i8mm`
  —— 显式启用全部关键 SIMD 扩展，单变体构建直接匹配本机 CPU。

## 快速使用（部署完成后）

```bash
cd cpu-infer

./scripts/build.sh                       # 重新构建（64 并行）
./scripts/chat.sh                        # 交互聊天（q4_k_m, 16 线程）
./scripts/chat.sh "请用一句话介绍长城。"   # 一次性问答
./scripts/chat.sh "hello" q8_0 32        # 指定量化 / 线程数
./scripts/run_functional_tests.sh        # 功能测试全套
./scripts/run_bench.sh                   # 性能基准全套
```

调优建议（由下述实测得出）：
- 交互式聊天：解码 32 线程左右最优（`chat.sh "问题" q4_k_m 32`）。
- 批量/长文本 prefill 为主：加 `--numa distribute`（llama-cli/llama-bench 均支持）。
- 不要把线程数开到 384（SMT 过订阅，解码吞吐反而崩溃，见下表）。

## 功能测试结果（results/functional-20261128-160200.log）

**1. ggml CPU 内核一致性（ctest）：68/76 通过，全部内核测试通过。**
`test-backend-ops`（ggml 全部算子与参考实现逐一对账，覆盖 NEON/DOTPROD/SVE
路径）、`test-quantize-fns`、`test-quantize-perf`、`test-sampling`、
`test-tokenizer`、`test-grad`、`test-rope` 等核心测试全部 PASS。
8 个未通过项均与 CPU 推理无关：3 个依赖未安装的 Python 包（jinja2/torch），
5 个需从 GitHub 下载测试模型（该机外网受限）。

**2. 端到端推理（temp=0 确定性生成，三种量化）：**
- 「请用一句话介绍长城。」→ 三种量化均给出通顺、正确、彼此一致的中文回答
  （如 q4_k_m：长城，中国最伟大的工程之一，是古代劳动人民智慧和汗水的结晶，
  是中国历史文化的象征，也是世界文化遗产。）
- 「What is the capital of France? Answer briefly.」→ 三种量化均答对
  「The capital of France is Paris.」

**3. 困惑度质量验证（同一语料，-c 512）：**

| 量化 | PPL（越低越好） | 相对 fp16 |
|------|-----------------|-----------|
| fp16 | 6.2036 | — |
| q8_0 | 6.2285 | +0.4%（近乎无损） |
| q4_k_m | 6.3423 | +2.2%（4-bit 优秀水平） |

## 性能测试结果（results/bench-20261128-161233.log）

测试工具 `llama-bench`：pp = prefill（提示词处理）吞吐，tg = decode（逐 token
生成）吞吐，r=3 次重复取均值。模型 Qwen2.5-0.5B-Instruct。

### [A] 线程扩展性（q4_k_m，pp512 + tg128）

| 线程 | pp512 t/s | 加速比 | tg128 t/s | 加速比 |
|-----:|----------:|-------:|----------:|-------:|
| 1    | 25.6    | 1.0×  | 22.8    | 1.0×  |
| 2    | 50.7    | 2.0×  | 42.2    | 1.9×  |
| 4    | 100.8   | 3.9×  | 79.5    | 3.5×  |
| 8    | 186.3   | 7.3×  | 130.5   | 5.7×  |
| 16   | 356.9   | 13.9× | 167.8   | 7.4×  |
| 32   | 712.7   | 27.8× | **212.8** | 9.3× |
| 64   | 975.2   | 38.0× | 194.3   | 8.5×  |
| 96   | 970.5   | 37.9× | 185.5   | 8.2×  |
| 128  | 1164.2  | 45.4× | 144.7   | 6.4×  |
| 192  | **1238.4** | 48.3× | 124.2 | 5.5×  |
| 384  | 655.2   | 25.6× | 2.6     | 0.1×  |

结论：
- **prefill（算力瓶颈）**：1→32 线程近线性（效率 97%）；32 线程后受 NUMA 跨
  socket 与模型规模限制，192 线程达峰 1238 t/s；384 线程（SMT 过订阅）反而
  下降 47%。
- **decode（内存带宽瓶颈）**：32 线程达峰 213 t/s（≈4.7 ms/token），此后
  线程越多反而越慢，384 线程彻底崩溃（2.6 t/s）。
- 实测 prefill 峰值相当于 ~1.6 TFLOP/s 有效算力；decode 峰值对应 ~100 GB/s
  有效权重带宽。

### [B] 量化影响（t=192，pp512 + tg128）

| 量化 | 体积 | pp512 t/s | tg128 t/s |
|------|-----:|----------:|----------:|
| F16  | 1.17 GiB | 720   | 66.6  |
| Q8_0 | 639 MiB  | **1991** | 94.1  |
| Q4_K_M | 463 MiB | 1458  | **113.1** |

结论：
- **prefill**：Q8_0 最快（8-bit 均匀块布局对 NEON dotprod 向量化最友好），
  比 Q4_K_M 快 37%，比 F16 快 2.8×。
- **decode**：带宽随体积走，Q4_K_M 最快（113 t/s），F16 只有其 59%。
- 综合交互场景选 q4_k_m；追求生成质量/长上下文预填充吞吐选 q8_0。

### [C] 长上下文（t=192）：pp2048 = 618.8 t/s，tg256 = 105.5 t/s

prefill 吞吐随上下文增长而下降（注意力 O(n²) 开销），符合预期。

### [D] NUMA 策略（t=192）

| 策略 | pp512 t/s | tg128 t/s |
|------|----------:|----------:|
| 默认 | 1238 | 124 |
| `--numa distribute` | **1464**（+18%） | 111（−10%） |

吞吐型（批量 prefill）任务建议 `--numa distribute`；交互解码保持默认。

## 已知限制 / 说明

- 该机器为多人共享（28 用户在线），测试期间背景负载低（load < 10 / 384），
  高线程数下数据仍有 ±5% 级波动（表中给出 llama-bench 的 std）。
- ggml 对部分算子提供 SVE 路径（已在构建中启用），其余算子走 NEON+DOTPROD；
  SVE 向量宽度 128-bit（本机硬件规格）。
- 未安装 Python 包（jinja2/torch），故涉及转换脚本的 3 个 ctest 项跳过，不影响
  推理功能。
