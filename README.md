# CUDA Graph 完整教学文档

> 从零开始，到生产部署。面向 PyTorch 新人，含底层 CUDA C++ 实现，含全部 14 个 Demo 的完整代码。

---

## 目录

- **[Part 0: 新人快速上手指南](#part-0-新人快速上手指南)**
  - [0.1 环境要求](#01-环境要求)
  - [0.2 五分钟跑通第一个 Demo](#02-五分钟跑通第一个-demo)
  - [0.3 学习路线图](#03-学习路线图)
  - [0.4 全部 Demo 文件清单](#04-全部-demo-文件清单)
- **[Part 1: 原理篇](#part-1-原理篇)**
  - [1.1 GPU 启动开销问题](#11-gpu-启动开销问题)
  - [1.2 什么是 CUDA Graph](#12-什么是-cuda-graph)
  - [1.3 核心概念速查](#13-核心概念速查)
- **[Part 2: CUDA C++ 底层实现](#part-2-cuda-c-底层实现)**
  - [2.1 Stream Capture 方式（Demo 01）](#21-stream-capture-方式demo-01)
  - [2.2 手动构建方式（Demo 02）](#22-手动构建方式demo-02)
  - [2.3 动态更新 Graph Update（Demo 03）](#23-动态更新-graph-updatedemo-03)
  - [2.4 多流并行 Graph（Demo 08）](#24-多流并行-graphdemo-08)
  - [2.5 CUDA 12.x 条件节点（Demo 13）](#25-cuda-12x-条件节点demo-13)
- **[Part 3: PyTorch 接口篇](#part-3-pytorch-接口篇)**
  - [3.1 torch.cuda.CUDAGraph（Demo 04）](#31-torchcudacudagraphdemo-04)
  - [3.2 make_graphed_callables（Demo 05）](#32-make_graphed_callablesdemo-05)
  - [3.3 torch.compile + CUDA Graph（Demo 06）](#33-torchcompile--cuda-graphdemo-06)
- **[Part 4: 实战篇](#part-4-实战篇)**
  - [4.1 LLM 自回归推理（Demo 07）](#41-llm-自回归推理demo-07)
  - [4.2 训练加速与梯度累积（Demo 09）](#42-训练加速与梯度累积demo-09)
  - [4.3 动态 Shape 的 Graph Pool（Demo 10）](#43-动态-shape-的-graph-pooldemo-10)
- **[Part 5: 调试与生产篇](#part-5-调试与生产篇)**
  - [5.1 调试与正确性验证（Demo 11）](#51-调试与正确性验证demo-11)
  - [5.2 显存池管理（Demo 12）](#52-显存池管理demo-12)
  - [5.3 全方位性能基准（Demo 14）](#53-全方位性能基准demo-14)
  - [5.4 生产部署 Checklist](#54-生产部署-checklist)
- **[Part 6: 常见坑与限制](#part-6-常见坑与限制)**
  - [6.1 动态 shape 问题](#61-动态-shape-问题)
  - [6.2 CPU 分支问题](#62-cpu-分支问题)
  - [6.3 内存不能重新分配](#63-内存不能重新分配)
  - [6.4 同步操作限制](#64-同步操作限制)
  - [6.5 Dropout 与随机性](#65-dropout-与随机性)
  - [6.6 捕获失败速查表](#66-捕获失败速查表)
- **[Part 7: 附录](#part-7-附录)**
  - [7.1 CUDA Graph 与其他技术的协同](#71-cuda-graph-与其他技术的协同)
  - [7.2 CUDA Graph 在 vLLM 中的应用](#72-cuda-graph-在-vllm-中的应用)
  - [7.3 完整 Demo 汇总表](#73-完整-demo-汇总表)

---

# Part 0: 新人快速上手指南

> 本章目标：**不讲原理，只讲操作**。让你在 5 分钟内跑通第一个 CUDA Graph Demo，建立直觉。

## 0.1 环境要求

| 依赖 | 最低版本 | 推荐版本 | 检查命令 |
|------|---------|---------|---------|
| NVIDIA GPU | Compute Capability ≥ 7.0 (V100+) | A100 / H100 | `nvidia-smi` |
| CUDA Toolkit | 11.0 | 12.x | `nvcc --version` |
| PyTorch | 2.0 | 2.2+ | `python -c "import torch; print(torch.__version__)"` |
| Python | 3.8 | 3.10+ | `python --version` |

### 一键检查环境

```bash
# 把下面这段复制粘贴到终端，一次性检查所有依赖
echo "=== GPU ===" && nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader && \
echo "=== CUDA ===" && nvcc --version 2>/dev/null || echo "nvcc not found (只跑 Python demo 可以不装)" && \
echo "=== PyTorch ===" && python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPU available: {torch.cuda.is_available()}')" && \
echo "=== All Good ==="
```

预期输出（示例）：

```
=== GPU ===
NVIDIA A100-SXM4-80GB, 8.0, 81920 MiB
=== CUDA ===
Cuda compilation tools, release 12.2, V12.2.140
=== PyTorch ===
PyTorch 2.2.0, CUDA 12.1, GPU available: True
=== All Good ===
```

### 环境不满足时的处理

| 问题 | 解决方案 |
|------|---------|
| `nvidia-smi` 找不到 | 没有 NVIDIA GPU，本教程需要 GPU |
| `nvcc` 找不到 | 安装 CUDA Toolkit，或只跑 Python Demo（04-14）不需要 nvcc |
| `torch.cuda.is_available()` 返回 False | PyTorch 未安装 CUDA 版本，重新安装：`pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| PyTorch < 2.0 | Demo 06 的 `torch.compile` 需要 2.0+，其他 Demo 1.9+ 即可 |

## 0.2 五分钟跑通第一个 Demo

我们选择 **Demo 04**（PyTorch CUDAGraph）作为第一个入门示例——不需要 nvcc，代码最短，能直观看到加速效果。

### 第一步：创建文件

```bash
mkdir -p ~/cuda_graph_demos && cd ~/cuda_graph_demos
```

把下面的代码保存为 `first_demo.py`：

```python
import torch
import torch.nn as nn
import time

# --- 1. 定义一个简单模型 ---
model = nn.Sequential(
    nn.Linear(512, 1024),
    nn.ReLU(),
    nn.Linear(1024, 512),
).cuda().eval()

# --- 2. 创建"静态"输入（地址固定，后面只改数据不换 tensor） ---
static_input = torch.zeros(32, 512, device="cuda")

# --- 3. 预热（让 CUDA 完成内部初始化） ---
print("Step 1: Warming up...")
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    for _ in range(3):
        _ = model(static_input)
torch.cuda.current_stream().wait_stream(s)

# --- 4. 录制 CUDA Graph ---
print("Step 2: Capturing CUDA Graph...")
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    static_output = model(static_input)
print(f"  Done! Output shape: {static_output.shape}")

# --- 5. 使用 Graph 做推理 ---
print("Step 3: Running inference...")
real_data = torch.randn(32, 512, device="cuda")
static_input.copy_(real_data)   # 把新数据拷进静态内存
graph.replay()                   # 一次 launch 执行整个模型
result = static_output.clone()   # 取出结果
print(f"  Result shape: {result.shape}, mean: {result.mean():.4f}")

# --- 6. 性能对比 ---
print("\nStep 4: Benchmarking...")
REPS = 1000

# 普通推理
torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(REPS):
        model(real_data)
torch.cuda.synchronize()
ms_eager = (time.perf_counter() - t0) * 1000 / REPS

# CUDA Graph 推理
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(REPS):
    static_input.copy_(real_data)
    graph.replay()
torch.cuda.synchronize()
ms_graph = (time.perf_counter() - t0) * 1000 / REPS

print(f"  Eager:      {ms_eager:.3f} ms/iter")
print(f"  CUDA Graph: {ms_graph:.3f} ms/iter")
print(f"  Speedup:    {ms_eager/ms_graph:.1f}x")
print("\nDone! You just ran your first CUDA Graph.")
```

### 第二步：运行

```bash
python first_demo.py
```

### 第三步：观察输出

```
Step 1: Warming up...
Step 2: Capturing CUDA Graph...
  Done! Output shape: torch.Size([32, 512])
Step 3: Running inference...
  Result shape: torch.Size([32, 512]), mean: -0.0023
Step 4: Benchmarking...
  Eager:      0.312 ms/iter
  CUDA Graph: 0.089 ms/iter
  Speedup:    3.5x
Done! You just ran your first CUDA Graph.
```

### 你刚才做了什么？（30 秒理解）

```
普通推理（Eager）：
  CPU → launch kernel1 → launch kernel2 → launch kernel3
         ↑ 每次都有 CPU-GPU 通信开销

CUDA Graph 推理：
  第一次：CPU 录制 kernel1 → kernel2 → kernel3 的调用序列
  之后每次：CPU → cudaGraphLaunch → GPU 自动执行全部 kernel
             ↑ 只有一次通信！
```

**核心收益**：kernel 越多、单个 kernel 越短，加速越明显。

## 0.3 学习路线图

```
                        你在这里
                            ↓
  ┌─────────────────────────────────────────────────────────┐
  │  入门路线（约 2 小时）                                     │
  │  Part 1 原理 → Part 3.1 CUDAGraph → Part 3.2 Graphed   │
  │  → Part 3.3 torch.compile                               │
  │  Demo: 04 → 05 → 06                                     │
  └──────────────────────┬──────────────────────────────────┘
                         ↓
  ┌─────────────────────────────────────────────────────────┐
  │  进阶路线（约 4 小时，含入门）                              │
  │  + Part 4.1 LLM 推理 → Part 4.2 训练                    │
  │  + Part 6 常见坑                                         │
  │  Demo: + 07 → 09 → 11                                   │
  └──────────────────────┬──────────────────────────────────┘
                         ↓
  ┌─────────────────────────────────────────────────────────┐
  │  生产路线（约 6 小时，含进阶）                              │
  │  + Part 4.3 Graph Pool → Part 5 调试/显存/基准            │
  │  + Part 5.4 生产 Checklist                               │
  │  Demo: + 10 → 12 → 14                                   │
  └──────────────────────┬──────────────────────────────────┘
                         ↓
  ┌─────────────────────────────────────────────────────────┐
  │  专家路线（约 8 小时，含生产）                              │
  │  + Part 2 CUDA C++ 全部                                  │
  │  + Part 7 附录（vLLM、Flash Attention 协同等）             │
  │  Demo: + 01 → 02 → 03 → 08 → 13                        │
  └─────────────────────────────────────────────────────────┘
```

### 不同角色的推荐路线

| 你的角色 | 推荐路线 | 理由 |
|---------|---------|------|
| AI/ML 工程师，做模型推理部署 | 生产路线 | 需要 Graph Pool、显存管理、性能调优 |
| AI/ML 研究员，做模型训练 | 进阶路线 | 重点看训练加速和梯度累积 |
| CUDA/C++ 开发者 | 专家路线 | 需要底层 API 和多流并行 |
| 刚接触 GPU 编程的新人 | 入门路线 | 先建立直觉，后续按需深入 |
| 面试准备 | 入门 + Part 1 原理 | 能讲清楚原理和基本用法即可 |

## 0.4 全部 Demo 文件清单

| # | 文件名 | 语言 | 运行命令 | 需要 | 一句话说明 |
|---|--------|------|---------|------|-----------|
| 01 | `demo_01_stream_capture.cu` | CUDA C++ | `nvcc -o demo01 demo_01_stream_capture.cu && ./demo01` | nvcc | Stream Capture 基础 |
| 02 | `demo_02_manual_build.cu` | CUDA C++ | `nvcc -o demo02 demo_02_manual_build.cu && ./demo02` | nvcc | 手动构建 Graph 节点 |
| 03 | `demo_03_graph_update.cu` | CUDA C++ | `nvcc -o demo03 demo_03_graph_update.cu && ./demo03` | nvcc | 不重建图，原地更新参数 |
| 04 | `demo_04_torch_cuda_graph.py` | Python | `python demo_04_torch_cuda_graph.py` | PyTorch | **入门首选**，CUDAGraph + 性能对比 |
| 05 | `demo_05_make_graphed_callables.py` | Python | `python demo_05_make_graphed_callables.py` | PyTorch | 一行代码封装 |
| 06 | `demo_06_torch_compile.py` | Python | `python demo_06_torch_compile.py` | PyTorch 2.0+ | torch.compile 透明加速 |
| 07 | `demo_07_autoregressive_inference.py` | Python | `python demo_07_autoregressive_inference.py` | PyTorch | LLM decode 场景 |
| 08 | `demo_08_multi_stream_graph.cu` | CUDA C++ | `nvcc -o demo08 demo_08_multi_stream_graph.cu && ./demo08` | nvcc | 多流并行 Graph |
| 09 | `demo_09_training_cuda_graph.py` | Python | `python demo_09_training_cuda_graph.py` | PyTorch | 训练加速 + 梯度累积 |
| 10 | `demo_10_dynamic_shape_pool.py` | Python | `python demo_10_dynamic_shape_pool.py` | PyTorch | 动态 Shape 的 Graph Pool |
| 11 | `demo_11_graph_debug.py` | Python | `python demo_11_graph_debug.py` | PyTorch | 调试方法 + 正确性验证 |
| 12 | `demo_12_memory_pool.py` | Python | `python demo_12_memory_pool.py` | PyTorch | 显存池共享机制 |
| 13 | `demo_13_conditional_node.cu` | CUDA C++ | `nvcc -arch=sm_90 -o demo13 demo_13_conditional_node.cu && ./demo13` | nvcc + CUDA 12.4+ | GPU-side 条件分支和循环 |
| 14 | `demo_14_benchmark_all.py` | Python | `python demo_14_benchmark_all.py` | PyTorch 2.0+ | 全方位性能基准测试 |

---

# Part 1: 原理篇

## 1.1 GPU 启动开销问题

### 要解决的问题

GPU 的调用模型是异步的：CPU 把内核（kernel）放进队列，GPU 依次执行。每次内核发射（kernel launch）都需要：

1. CPU 端驱动调用（`cuLaunchKernel` 或 PyTorch dispatch）
2. 参数验证、格式转换
3. 把命令写入 GPU 命令缓冲区

对于一个典型的 Transformer 推理，每个 forward pass 可能涉及**数百到数千次 kernel launch**。当每个 kernel 本身很短（比如 attention mask、bias add）时，CPU 调度成本占比极高。

```
不用 CUDA Graph 时的时序：

CPU → launch kernel1 → launch kernel2 → launch kernel3 → ...
       ↑ 每次都有 CPU-GPU 通信往返开销
```

### 数字参考

| 场景 | kernel 数量 | 单次 launch 开销 | 总 CPU 调度开销 |
|------|------------|-----------------|----------------|
| ResNet-50 forward | ~500 | ~5μs | ~2.5ms |
| GPT-2 forward | ~1000 | ~5μs | ~5ms |
| GPT-2 (小 batch) | ~1000 | ~5μs | 占总时间 30%+ |

## 1.2 什么是 CUDA Graph

### 采取的方法

CUDA Graph 的思路很简单：**把一系列 kernel 的调用录制下来，之后整体回放**。

```
录制阶段（只做一次）：
CPU → 开始录制 → launch k1 → launch k2 → ... → 结束录制
                  ↓ 生成 Graph 对象（描述所有 kernel 及其依赖关系）

回放阶段（每次推理）：
CPU → cudaGraphLaunch(graph) → GPU 直接执行全部 kernel
      ↑ 只有一次 CPU-GPU 通信！
```

本质上，CUDA Graph 是一个**有向无环图（DAG）**：

- **节点（Node）**：一个操作，如 kernel launch、memcpy、memset、event record
- **边（Edge）**：依赖关系，决定执行顺序

### 一图胜千言

```
              ┌──────────────────────────────────────────┐
              │           CUDA Graph 工作流程              │
              └──────────────────────────────────────────┘

  ┌──────────┐     ┌──────────┐     ┌──────────┐
  │ 正常调用  │ ──→ │  录制    │ ──→ │  实例化  │
  │ (warmup) │     │ (capture)│     │(instantiate)│
  └──────────┘     └──────────┘     └────┬─────┘
                                         │
                                         ↓
                                    ┌──────────┐
                                    │  回放    │ ←── 循环执行
                                    │ (replay) │     （每次推理）
                                    └──────────┘

  时间线对比：
  ─────────────────────────────────────────────────────

  Eager:  |--k1--|--k2--|--k3--|--k4--|--k5--|   每个 |-| 都有 launch 开销
              ↑       ↑       ↑       ↑       ↑
          CPU dispatch overhead (5μs each)

  Graph:  |============ graph replay ============|   整体一次 launch
              ↑
          一次 CPU-GPU 通信 (5μs total)
```

## 1.3 核心概念速查

| 概念 | 说明 |
|------|------|
| `cudaGraph_t` | Graph 对象，描述操作拓扑 |
| `cudaGraphExec_t` | 可执行 Graph，编译后的图，可以反复 launch |
| `cudaStream_t` | 流，Graph 必须在某个流上 launch |
| **捕获模式（stream capture）** | 在流上执行的 kernel 被"录制"进图，**最常用** |
| 手动构建模式 | 直接用 API 添加节点，细粒度控制 |
| `cudaGraphInstantiate` | 把 Graph → GraphExec（编译/实例化） |
| `cudaGraphLaunch` | 执行 GraphExec |
| **静态输入地址** | 录制时用的指针地址在回放时不能变，**只能改数据！** |

---

# Part 2: CUDA C++ 底层实现

> 本章面向需要 CUDA C++ 底层控制的开发者。如果你只用 PyTorch，可以跳到 [Part 3](#part-3-pytorch-接口篇)。

## 2.1 Stream Capture 方式（Demo 01）

**最常用的方式**。步骤：

1. 创建一个流（`cudaStreamCreate`）
2. 调用 `cudaStreamBeginCapture` 开始录制
3. 在该流上正常调用 kernel（**实际不执行，只录制**）
4. 调用 `cudaStreamEndCapture` 得到 `cudaGraph_t`
5. 调用 `cudaGraphInstantiate` 编译成 `cudaGraphExec_t`
6. 用 `cudaGraphLaunch` 反复执行

### 完整代码

```cpp
// demo_01_stream_capture.cu
#include <cuda_runtime.h>
#include <stdio.h>

// 简单内核：y = a * x + b
__global__ void saxpy(int n, float a, float *x, float *y, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + b;
}

int main() {
    const int N = 1 << 20;  // 1M 元素
    const int REPS = 1000;  // 回放次数

    float *d_x, *d_y;
    cudaMalloc(&d_x, N * sizeof(float));
    cudaMalloc(&d_y, N * sizeof(float));

    // 初始化输入
    cudaMemset(d_x, 0, N * sizeof(float));

    // ---- Step 1: 创建专用流 ----
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // ---- Step 2: 预热（warm-up），避免第一次有额外初始化开销 ----
    saxpy<<<(N+255)/256, 256, 0, stream>>>(N, 2.0f, d_x, d_y, 1.0f);
    cudaStreamSynchronize(stream);

    // ---- Step 3: 开始捕获 ----
    cudaGraph_t graph;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

    // 在捕获期间"调用"kernel（实际没有执行，只是录制）
    saxpy<<<(N+255)/256, 256, 0, stream>>>(N, 2.0f, d_x, d_y, 1.0f);
    saxpy<<<(N+255)/256, 256, 0, stream>>>(N, 0.5f, d_y, d_x, 0.0f);

    // ---- Step 4: 结束捕获 ----
    cudaStreamEndCapture(stream, &graph);

    // ---- Step 5: 实例化（编译）为可执行图 ----
    cudaGraphExec_t graphExec;
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    // ---- Step 6: 反复执行 ----
    for (int i = 0; i < REPS; i++) {
        cudaGraphLaunch(graphExec, stream);
    }
    cudaStreamSynchronize(stream);
    printf("CUDA Graph executed %d times successfully!\n", REPS);

    // 清理
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}
```

### 编译运行

```bash
nvcc -o demo01 demo_01_stream_capture.cu
./demo01
# 输出: CUDA Graph executed 1000 times successfully!
```

### 要点总结

- `cudaStreamBeginCapture` 到 `cudaStreamEndCapture` 之间的 kernel 调用**不会真正执行**，只是被录制
- `cudaGraphInstantiate` 是一次性开销（编译图），之后 `cudaGraphLaunch` 极快
- 同一个 `graphExec` 可以在循环中反复 launch

## 2.2 手动构建方式（Demo 02）

直接用 API 添加节点，适合需要精确控制依赖关系的复杂场景。

### 完整代码

```cpp
// demo_02_manual_build.cu
#include <cuda_runtime.h>
#include <stdio.h>

__global__ void fill(float *arr, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arr[i] = val;
}

__global__ void scale(float *arr, float factor, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arr[i] *= factor;
}

int main() {
    const int N = 1024;
    float *d_arr;
    cudaMalloc(&d_arr, N * sizeof(float));

    // ---- 手动创建 Graph ----
    cudaGraph_t graph;
    cudaGraphCreate(&graph, 0);

    // 配置 kernel 节点参数
    cudaKernelNodeParams fill_params = {};
    void *fill_args[] = {(void*)&d_arr, (void*)&(float){1.0f}, (void*)&N};
    fill_params.func = (void*)fill;
    fill_params.gridDim  = dim3((N+255)/256);
    fill_params.blockDim = dim3(256);
    fill_params.kernelParams = fill_args;

    cudaKernelNodeParams scale_params = {};
    void *scale_args[] = {(void*)&d_arr, (void*)&(float){2.0f}, (void*)&N};
    scale_params.func = (void*)scale;
    scale_params.gridDim  = dim3((N+255)/256);
    scale_params.blockDim = dim3(256);
    scale_params.kernelParams = scale_args;

    // 添加节点：fill → scale（scale 依赖 fill）
    cudaGraphNode_t fill_node, scale_node;
    cudaGraphAddKernelNode(&fill_node, graph, NULL, 0, &fill_params);
    cudaGraphAddKernelNode(&scale_node, graph, &fill_node, 1, &scale_params);

    // 实例化并执行
    cudaGraphExec_t exec;
    cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);

    // 验证结果
    float result[4];
    cudaMemcpy(result, d_arr, 4*sizeof(float), cudaMemcpyDeviceToHost);
    printf("result[0] = %f (expected 2.0)\n", result[0]);

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_arr);
    return 0;
}
```

### 编译运行

```bash
nvcc -o demo02 demo_02_manual_build.cu
./demo02
# 输出: result[0] = 2.000000 (expected 2.0)
```

### 要点总结

- `cudaGraphAddKernelNode` 的第三、四个参数指定**依赖节点**（前驱）
- 没有依赖的节点可以被 GPU 并行执行
- 手动构建比 stream capture 更灵活，但代码也更冗长

## 2.3 动态更新 Graph Update（Demo 03）

### 要解决的问题

实际推理中参数（如 sequence length）可能变化，但 graph 中的 kernel 参数是固定的。

### 方法

使用 `cudaGraphExecKernelNodeSetParams` 原地更新节点参数，**无需重新实例化**。

### 完整代码

```cpp
// demo_03_graph_update.cu — 更新 kernel 参数而不重建图
#include <cuda_runtime.h>
#include <stdio.h>

__global__ void add_scalar(float *arr, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arr[i] += val;
}

int main() {
    const int N = 1024;
    float *d_arr;
    cudaMalloc(&d_arr, N * sizeof(float));
    cudaMemset(d_arr, 0, N * sizeof(float));

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    float val = 1.0f;
    void *args[] = {(void*)&d_arr, (void*)&val, (void*)&N};

    // 录制图
    cudaGraph_t graph;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    add_scalar<<<(N+255)/256, 256, 0, stream>>>(d_arr, val, N);
    cudaStreamEndCapture(stream, &graph);

    // 获取节点列表
    size_t num_nodes;
    cudaGraphGetNodes(graph, NULL, &num_nodes);
    cudaGraphNode_t *nodes = new cudaGraphNode_t[num_nodes];
    cudaGraphGetNodes(graph, nodes, &num_nodes);

    cudaGraphExec_t exec;
    cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);

    // 第一次 launch（val=1.0）
    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);

    // 更新参数 val=5.0，不重建图
    val = 5.0f;
    cudaKernelNodeParams new_params = {};
    cudaGraphKernelNodeGetParams(nodes[0], &new_params);
    new_params.kernelParams[1] = (void*)&val;  // 修改第二个参数
    cudaGraphExecKernelNodeSetParams(exec, nodes[0], &new_params);

    // 第二次 launch（val=5.0）
    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);

    float result;
    cudaMemcpy(&result, d_arr, sizeof(float), cudaMemcpyDeviceToHost);
    printf("result[0] = %f (expected 6.0 = 1.0 + 5.0)\n", result);

    delete[] nodes;
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_arr);
    return 0;
}
```

### 编译运行

```bash
nvcc -o demo03 demo_03_graph_update.cu
./demo03
# 输出: result[0] = 6.000000 (expected 6.0 = 1.0 + 5.0)
```

### 要点总结

- `cudaGraphExecKernelNodeSetParams` 原地更新参数，开销远小于重新 `Instantiate`
- 适合参数频繁变化但图结构不变的场景

## 2.4 多流并行 Graph（Demo 08）

### 要解决的问题

前面的 Demo 都在单个 stream 上线性执行 kernel。但现实中很多模型有**独立的并行分支**（双塔模型、多头输出、Mixture of Experts）。单流执行时，这些独立分支被强制串行化。

### 核心原理

当你用多个 stream 捕获，stream 之间通过 event 同步，捕获到的 Graph 会自动保留**并行结构**：

```
录制时的 stream 结构：

stream_main:  [fork_event] ─────────────────── [wait join_a] [wait join_b] → [merge]
stream_a:     [wait fork]  → [heavy_compute_a] → [join_a]
stream_b:     [wait fork]  → [heavy_compute_b] → [join_b]

Graph 内部的 DAG：

     ┌─ heavy_compute_a ─┐
fork─┤                    ├─ merge
     └─ heavy_compute_b ─┘

两个 branch 可以在 GPU 上并行执行，总耗时 ≈ max(A, B) 而非 A + B
```

### 完整代码

```cpp
// demo_08_multi_stream_graph.cu
#include <cuda_runtime.h>
#include <stdio.h>

__global__ void heavy_compute(float *out, const float *in, int n, float factor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float val = in[i];
        for (int j = 0; j < 100; j++) {
            val = val * factor + 0.001f;
        }
        out[i] = val;
    }
}

__global__ void merge_results(float *out, const float *a, const float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

int main() {
    const int N = 1 << 20;
    const int REPS = 100;
    size_t bytes = N * sizeof(float);

    float *d_input, *d_branch_a, *d_branch_b, *d_output;
    cudaMalloc(&d_input,    bytes);
    cudaMalloc(&d_branch_a, bytes);
    cudaMalloc(&d_branch_b, bytes);
    cudaMalloc(&d_output,   bytes);
    cudaMemset(d_input, 1, bytes);

    dim3 block(256);
    dim3 grid((N + 255) / 256);

    // === 串行基线 ===
    cudaStream_t stream_serial;
    cudaStreamCreate(&stream_serial);

    // warmup
    heavy_compute<<<grid, block, 0, stream_serial>>>(d_branch_a, d_input, N, 1.001f);
    heavy_compute<<<grid, block, 0, stream_serial>>>(d_branch_b, d_input, N, 0.999f);
    merge_results<<<grid, block, 0, stream_serial>>>(d_output, d_branch_a, d_branch_b, N);
    cudaStreamSynchronize(stream_serial);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start, stream_serial);
    for (int i = 0; i < REPS; i++) {
        heavy_compute<<<grid, block, 0, stream_serial>>>(d_branch_a, d_input, N, 1.001f);
        heavy_compute<<<grid, block, 0, stream_serial>>>(d_branch_b, d_input, N, 0.999f);
        merge_results<<<grid, block, 0, stream_serial>>>(d_output, d_branch_a, d_branch_b, N);
    }
    cudaEventRecord(stop, stream_serial);
    cudaEventSynchronize(stop);
    float ms_serial;
    cudaEventElapsedTime(&ms_serial, start, stop);

    // === 多流 CUDA Graph ===
    cudaStream_t stream_main, stream_a, stream_b;
    cudaStreamCreate(&stream_main);
    cudaStreamCreate(&stream_a);
    cudaStreamCreate(&stream_b);

    cudaEvent_t fork_event, join_a, join_b;
    cudaEventCreate(&fork_event);
    cudaEventCreate(&join_a);
    cudaEventCreate(&join_b);

    // warmup
    heavy_compute<<<grid, block, 0, stream_a>>>(d_branch_a, d_input, N, 1.001f);
    heavy_compute<<<grid, block, 0, stream_b>>>(d_branch_b, d_input, N, 0.999f);
    cudaStreamSynchronize(stream_a);
    cudaStreamSynchronize(stream_b);
    merge_results<<<grid, block, 0, stream_main>>>(d_output, d_branch_a, d_branch_b, N);
    cudaStreamSynchronize(stream_main);

    // 开始捕获多流 Graph
    cudaGraph_t graph;
    cudaStreamBeginCapture(stream_main, cudaStreamCaptureModeGlobal);

    cudaEventRecord(fork_event, stream_main);

    // 分支 A
    cudaStreamWaitEvent(stream_a, fork_event, 0);
    heavy_compute<<<grid, block, 0, stream_a>>>(d_branch_a, d_input, N, 1.001f);
    cudaEventRecord(join_a, stream_a);

    // 分支 B
    cudaStreamWaitEvent(stream_b, fork_event, 0);
    heavy_compute<<<grid, block, 0, stream_b>>>(d_branch_b, d_input, N, 0.999f);
    cudaEventRecord(join_b, stream_b);

    // 合并
    cudaStreamWaitEvent(stream_main, join_a, 0);
    cudaStreamWaitEvent(stream_main, join_b, 0);
    merge_results<<<grid, block, 0, stream_main>>>(d_output, d_branch_a, d_branch_b, N);

    cudaStreamEndCapture(stream_main, &graph);

    size_t num_nodes;
    cudaGraphGetNodes(graph, NULL, &num_nodes);
    printf("Graph contains %zu nodes\n", (size_t)num_nodes);

    cudaGraphExec_t exec;
    cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);

    // warmup graph
    cudaGraphLaunch(exec, stream_main);
    cudaStreamSynchronize(stream_main);

    cudaEventRecord(start, stream_main);
    for (int i = 0; i < REPS; i++) {
        cudaGraphLaunch(exec, stream_main);
    }
    cudaEventRecord(stop, stream_main);
    cudaEventSynchronize(stop);
    float ms_graph;
    cudaEventElapsedTime(&ms_graph, start, stop);

    printf("\n--- Multi-Stream CUDA Graph (%d reps) ---\n", REPS);
    printf("Serial:      %.3f ms/iter\n", ms_serial / REPS);
    printf("Graph:       %.3f ms/iter\n", ms_graph / REPS);
    printf("Speedup:     %.2fx\n", ms_serial / ms_graph);

    // 清理（省略细节）
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaEventDestroy(fork_event); cudaEventDestroy(join_a); cudaEventDestroy(join_b);
    cudaStreamDestroy(stream_serial); cudaStreamDestroy(stream_main);
    cudaStreamDestroy(stream_a); cudaStreamDestroy(stream_b);
    cudaFree(d_input); cudaFree(d_branch_a); cudaFree(d_branch_b); cudaFree(d_output);
    return 0;
}
```

### 编译运行

```bash
nvcc -o demo08 demo_08_multi_stream_graph.cu
./demo08
```

### 什么时候用多流 Graph

| 场景 | 适合？ |
|------|-------|
| 双塔推荐模型（user tower + item tower） | ✅ 两个塔完全独立 |
| Mixture of Experts | ✅ 不同专家并行计算 |
| 多头输出模型 | ✅ 各头独立 |
| 顺序 Transformer layers | ❌ 每层依赖前一层 |

## 2.5 CUDA 12.x 条件节点（Demo 13）

### 要解决的问题

CUDA Graph 传统上**不支持动态控制流**（见 [6.2 节](#62-cpu-分支问题)）。CUDA 12.4 引入了 **Conditional Nodes**，允许在 Graph 内部做 GPU-side 的条件分支和循环——无需 CPU 参与。

### 两种条件节点

**IF 节点**：根据 GPU 上的值决定是否执行子图

```
[check_condition kernel] → [IF node]
                              │
                         condition=1 → [body: multiply ×10]
                         condition=0 → [skip]
```

**WHILE 节点**：GPU-side 循环

```
[WHILE node] ──→ [decrement] → [check: data > 0?]
     ↑                              │
     └────── condition=1 ───────────┘
             condition=0 → exit
```

### 完整代码

```cpp
// demo_13_conditional_node.cu
// 需要 CUDA 12.4+ 和 compute capability >= 9.0
// 编译：nvcc -arch=sm_90 -o demo13 demo_13_conditional_node.cu

#include <cuda_runtime.h>
#include <stdio.h>

__global__ void set_condition(cudaGraphConditionalHandle handle, float *data, float threshold) {
    float val = data[0];
    if (val > threshold) {
        cudaGraphSetConditional(handle, 1);
    } else {
        cudaGraphSetConditional(handle, 0);
    }
}

__global__ void multiply(float *data, float factor, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] *= factor;
}

__global__ void check_loop_condition(cudaGraphConditionalHandle handle, float *data) {
    if (data[0] > 0.0f) {
        cudaGraphSetConditional(handle, 1);
    } else {
        cudaGraphSetConditional(handle, 0);
    }
}

__global__ void decrement(float *data, float amount) {
    if (threadIdx.x == 0) data[0] -= amount;
}

void demo_if_node() {
    printf("=== IF Conditional Node ===\n");
    const int N = 1024;
    float *d_data;
    cudaMalloc(&d_data, N * sizeof(float));

    cudaGraph_t graph;
    cudaGraphCreate(&graph, 0);

    // 创建条件 handle
    cudaGraphConditionalHandle if_handle;
    cudaGraphConditionalHandleCreate(&if_handle, graph, 1, cudaGraphCondAssignDefault);

    // 条件检查节点
    cudaGraphNode_t check_node;
    float threshold = 5.0f;
    void *check_args[] = {(void*)&if_handle, (void*)&d_data, (void*)&threshold};
    cudaKernelNodeParams check_params = {};
    check_params.func = (void*)set_condition;
    check_params.gridDim = dim3(1);
    check_params.blockDim = dim3(1);
    check_params.kernelParams = check_args;
    cudaGraphAddKernelNode(&check_node, graph, NULL, 0, &check_params);

    // IF 条件节点
    cudaGraphNode_t if_node;
    cudaGraphNodeParams cond_params = {};
    cond_params.type = cudaGraphNodeTypeConditional;
    cond_params.conditional.handle = if_handle;
    cond_params.conditional.type = cudaGraphCondTypeIf;
    cond_params.conditional.size = 1;
    cudaGraph_t if_body;
    cond_params.conditional.phGraph_out = &if_body;
    cond_params.conditional.ctx = NULL;
    cudaGraphAddNode(&if_node, graph, &check_node, 1, &cond_params);

    // IF body: multiply by 10
    float factor = 10.0f;
    void *mul_args[] = {(void*)&d_data, (void*)&factor, (void*)&N};
    cudaKernelNodeParams mul_params = {};
    mul_params.func = (void*)multiply;
    mul_params.gridDim = dim3((N+255)/256);
    mul_params.blockDim = dim3(256);
    mul_params.kernelParams = mul_args;
    cudaGraphNode_t body_node;
    cudaGraphAddKernelNode(&body_node, if_body, NULL, 0, &mul_params);

    // 执行
    cudaGraphExec_t exec;
    cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // 测试: data[0]=10 > 5 → multiply
    float init_val = 10.0f;
    cudaMemcpy(d_data, &init_val, sizeof(float), cudaMemcpyHostToDevice);
    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);
    float result;
    cudaMemcpy(&result, d_data, sizeof(float), cudaMemcpyDeviceToHost);
    printf("  data=10 > 5: result = %.1f (expected 100.0)\n", result);

    // 测试: data[0]=2 < 5 → skip
    init_val = 2.0f;
    cudaMemcpy(d_data, &init_val, sizeof(float), cudaMemcpyHostToDevice);
    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(&result, d_data, sizeof(float), cudaMemcpyDeviceToHost);
    printf("  data=2  < 5: result = %.1f (expected 2.0)\n", result);

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph);
    cudaStreamDestroy(stream); cudaFree(d_data);
}

int main() {
    printf("CUDA Conditional Graph Nodes Demo\n");
    printf("Requires CUDA 12.4+ and sm_90+\n\n");

    int cuda_version;
    cudaRuntimeGetVersion(&cuda_version);
    printf("CUDA Runtime: %d.%d\n\n", cuda_version / 1000, (cuda_version % 1000) / 10);

    if (cuda_version < 12040) {
        printf("Your CUDA version does not support conditional nodes.\n");
        printf("Key API summary:\n");
        printf("  cudaGraphConditionalHandleCreate() - create handle\n");
        printf("  cudaGraphSetConditional(handle, 0|1) - set in kernel\n");
        printf("  cudaGraphCondTypeIf - IF branch\n");
        printf("  cudaGraphCondTypeWhile - WHILE loop\n");
        return 0;
    }

    demo_if_node();
    printf("\nDone!\n");
    return 0;
}
```

### 编译运行

```bash
# 需要 CUDA 12.4+ 和 sm_90+ GPU（如 H100）
nvcc -arch=sm_90 -o demo13 demo_13_conditional_node.cu
./demo13
```

### 适用版本

| CUDA 版本 | 支持情况 |
|-----------|---------|
| < 12.4 | 不支持条件节点 |
| 12.4+ | 支持 IF 和 WHILE |
| 所需 GPU | Compute Capability ≥ 9.0 (H100 等) |

---

# Part 3: PyTorch 接口篇

> 大多数用户应从这里开始。PyTorch 封装了底层 CUDA API，提供三种由低到高的接口。

## 3.1 torch.cuda.CUDAGraph（Demo 04）

### 要解决的问题

直接用 CUDA C++ 太麻烦。`torch.cuda.CUDAGraph` 让 Python 用户能直接用上 CUDA Graph。

### 关键约束

> **⚠ 静态内存约束（最重要的一条规则）**：Graph 捕获的张量地址在回放时不能变。你必须用同一块内存（`static_input`），每次 launch 前只用 `.copy_()` 更新里面的数据，**不能换新 tensor**。

### 实现步骤图解

```
Step 1: 定义模型 + 创建静态输入 tensor
         │
Step 2: Warmup（在 side stream 上跑几次，初始化 cuBLAS 等）
         │
Step 3: with torch.cuda.graph(graph): 捕获
         │    └── static_output = model(static_input)  ← 录制，不真正执行
         │
Step 4: 循环推理
         ├── static_input.copy_(real_data)  ← 只改数据，不换 tensor
         ├── graph.replay()                 ← 一次 launch
         └── result = static_output.clone() ← 取结果
```

### 完整代码

```python
# demo_04_torch_cuda_graph.py
import torch
import torch.nn as nn
import time

# ==============================
# Step 1: 定义模型和静态张量
# ==============================
device = "cuda"

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
        )

    def forward(self, x):
        return self.layers(x)

model = SimpleMLP().to(device)
model.eval()

batch_size = 32
# "静态"输入：捕获时和回放时都用这块内存
static_input = torch.zeros(batch_size, 512, device=device)
static_output = None  # 将由捕获填充

# ==============================
# Step 2: 预热（warmup）
# ==============================
# 目的：让 CUDA 初始化 cuBLAS handle、分配 workspace 等
# 如果不预热，这些初始化会被录进图里，造成首次以后 launch 出错
print("Warming up...")
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    for _ in range(3):
        _ = model(static_input)
torch.cuda.current_stream().wait_stream(s)

# ==============================
# Step 3: 捕获 Graph
# ==============================
print("Capturing CUDA Graph...")
graph = torch.cuda.CUDAGraph()

with torch.cuda.graph(graph):
    static_output = model(static_input)

print(f"Graph captured! static_output shape: {static_output.shape}")

# ==============================
# Step 4: 回放（推理）
# ==============================
# 关键：只修改 static_input 的数据，不要重新赋值 static_input！
real_input = torch.randn(batch_size, 512, device=device)
static_input.copy_(real_input)   # ← 把新数据拷贝进静态内存
graph.replay()                    # ← 执行整个捕获的操作序列
result = static_output.clone()   # ← 取出结果（static_output 下次 replay 会被覆盖）

# ==============================
# Step 5: 性能对比
# ==============================
REPS = 500

# 无 Graph 的推理
torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(REPS):
        out = model(real_input)
torch.cuda.synchronize()
t_eager = (time.perf_counter() - t0) * 1000 / REPS

# 有 Graph 的推理
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(REPS):
    static_input.copy_(real_input)
    graph.replay()
torch.cuda.synchronize()
t_graph = (time.perf_counter() - t0) * 1000 / REPS

print(f"\n--- Performance Comparison ({batch_size}x512 MLP) ---")
print(f"Eager mode:  {t_eager:.3f} ms/iter")
print(f"CUDA Graph:  {t_graph:.3f} ms/iter")
print(f"Speedup:     {t_eager/t_graph:.2f}x")
```

### 运行

```bash
python demo_04_torch_cuda_graph.py
```

### 典型输出

```
Warming up...
Capturing CUDA Graph...
Graph captured! static_output shape: torch.Size([32, 128])

--- Performance Comparison (32x512 MLP) ---
Eager mode:  0.312 ms/iter
CUDA Graph:  0.089 ms/iter
Speedup:     3.51x
```

## 3.2 make_graphed_callables（Demo 05）

### 要解决的问题

`CUDAGraph` 需要手动管理 warmup、静态张量、`copy_`，比较繁琐。`make_graphed_callables` 把这些**全部封装好了**。

### 方法

传入 callable（模型/函数）+ 样本输入 → 返回一个可直接调用的图版本，内部自动管理静态缓冲区。

### 完整代码

```python
# demo_05_make_graphed_callables.py
import torch
import torch.nn as nn
import time

device = "cuda"

class TwoHeadModel(nn.Module):
    """模拟双头模型：共享编码器 + 两个独立头"""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
        )
        self.head_a = nn.Linear(256, 64)
        self.head_b = nn.Linear(256, 32)

    def forward(self, x):
        enc = self.encoder(x)
        return self.head_a(enc), self.head_b(enc)

model = TwoHeadModel().to(device).eval()

# 样本输入（用于捕获，决定了 graph 支持的 shape）
sample_input = (torch.randn(16, 256, device=device),)

# ==============================
# make_graphed_callables 一行搞定
# ==============================
graphed_model = torch.cuda.make_graphed_callables(model, sample_input)
# ↑ 内部自动做了：warmup × 3 次 + graph capture + 静态 buffer 管理

# 推理时直接调用，接口与原模型完全相同
real_input = torch.randn(16, 256, device=device)
out_a, out_b = graphed_model(real_input)
print(f"head_a output: {out_a.shape}, head_b output: {out_b.shape}")

# 性能对比
REPS = 1000

torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(REPS):
        model(real_input)
torch.cuda.synchronize()
t_eager = (time.perf_counter() - t0) * 1000 / REPS

torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(REPS):
    graphed_model(real_input)
torch.cuda.synchronize()
t_graph = (time.perf_counter() - t0) * 1000 / REPS

print(f"\nEager: {t_eager:.3f} ms | Graph: {t_graph:.3f} ms | Speedup: {t_eager/t_graph:.2f}x")
```

### 运行

```bash
python demo_05_make_graphed_callables.py
```

### 对比三种接口

| | 手动 CUDAGraph | make_graphed_callables | torch.compile |
|---|---|---|---|
| 代码量 | ~30 行 | ~3 行 | ~1 行 |
| 需要手动 warmup | ✅ | ❌ 自动 | ❌ 自动 |
| 需要管理静态 tensor | ✅ | ❌ 自动 | ❌ 自动 |
| 灵活性 | 最高 | 中等 | 最低 |
| 适合场景 | 需要细粒度控制 | 普通模型封装 | 大多数场景 |

## 3.3 torch.compile + CUDA Graph（Demo 06）

### 要解决的问题

`torch.compile` 是 PyTorch 2.0 引入的全新编译路径，默认就会使用 CUDA Graph（通过 cudagraphs backend）。对用户**几乎透明**。

### 完整代码

```python
# demo_06_torch_compile.py
import torch
import torch.nn as nn
import time

device = "cuda"

class TransformerBlock(nn.Module):
    def __init__(self, d_model=256, nhead=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ffn  = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))
        return x

model = TransformerBlock().to(device).eval()

# ==============================
# 方式 A：默认 inductor backend（含 CUDA Graph）
# ==============================
compiled_model = torch.compile(model)

# ==============================
# 方式 B：显式指定 cudagraphs backend
# ==============================
# compiled_model = torch.compile(model, backend="cudagraphs")

# ==============================
# 方式 C：减少编译开销的 reduce-overhead 模式
# ==============================
# compiled_model = torch.compile(model, mode="reduce-overhead")

x = torch.randn(8, 64, 256, device=device)  # (batch, seq_len, d_model)

# 首次调用会触发编译（JIT），后续调用走 graph
print("First call (triggers compilation)...")
with torch.no_grad():
    out = compiled_model(x)
print(f"Output shape: {out.shape}")

# 性能对比
REPS = 500

torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(REPS):
        model(x)
torch.cuda.synchronize()
t_eager = (time.perf_counter() - t0) * 1000 / REPS

torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(REPS):
        compiled_model(x)
torch.cuda.synchronize()
t_compile = (time.perf_counter() - t0) * 1000 / REPS

print(f"\nEager:   {t_eager:.3f} ms")
print(f"Compile: {t_compile:.3f} ms")
print(f"Speedup: {t_eager/t_compile:.2f}x")
```

### 运行

```bash
python demo_06_torch_compile.py
```

### torch.compile 的三种模式

| 模式 | 用法 | 特点 |
|------|------|------|
| 默认 | `torch.compile(model)` | 平衡编译速度和运行速度 |
| reduce-overhead | `torch.compile(model, mode="reduce-overhead")` | 更激进地使用 CUDA Graph |
| max-autotune | `torch.compile(model, mode="max-autotune")` | 编译最慢，运行最快 |

### 最佳实践选择路径

```
能用 torch.compile？（PyTorch ≥ 2.0）
├─ 是 → torch.compile（推荐大多数场景）
└─ 否 → 模型有多个子模块？
      ├─ 是 → make_graphed_callables
      └─ 否 → 手动 CUDAGraph
```

---

# Part 4: 实战篇

## 4.1 LLM 自回归推理（Demo 07）

### 场景

自回归推理（逐 token 生成）的每一步 shape 相同（`new_token_len=1`），是 CUDA Graph 的完美场景。

### 完整代码

```python
# demo_07_autoregressive_inference.py
"""
模拟 LLM decode 阶段：
- 每步输入一个 token（seq_len=1）
- KV cache 静态分配，不重新 malloc
"""
import torch
import torch.nn as nn

device = "cuda"

class DecodeLayer(nn.Module):
    def __init__(self, d=256, heads=4, max_len=512):
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, d*4), nn.GELU(), nn.Linear(d*4, d))
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.d = d
        self.heads = heads

    def forward(self, x, k_cache, v_cache, pos):
        """
        x:       (B, 1, D)    — 当前 token
        k_cache: (B, max_len, D)
        v_cache: (B, max_len, D)
        pos:     scalar — 当前位置
        """
        B, _, D = x.shape

        # 更新 KV cache（inplace，地址不变）
        k_cache[:, pos:pos+1, :] = self.k_proj(x)
        v_cache[:, pos:pos+1, :] = self.v_proj(x)

        k = k_cache[:, :pos+1, :]
        v = v_cache[:, :pos+1, :]
        q = self.q_proj(x)

        scale = (D // self.heads) ** -0.5
        attn = torch.bmm(q, k.transpose(1, 2)) * scale
        attn = torch.softmax(attn, dim=-1)
        ctx = torch.bmm(attn, v)

        x = self.norm1(x + self.out_proj(ctx))
        x = self.norm2(x + self.ffn(x))
        return x

# 初始化
B, D, MAX_LEN = 4, 256, 128
model = DecodeLayer(d=D, heads=4, max_len=MAX_LEN).to(device).eval()

# 静态缓冲区（地址固定！）
static_x       = torch.zeros(B, 1, D, device=device)
static_k_cache = torch.zeros(B, MAX_LEN, D, device=device)
static_v_cache = torch.zeros(B, MAX_LEN, D, device=device)
static_output  = None

# Warmup
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    for _ in range(3):
        _ = model(static_x, static_k_cache, static_v_cache, 0)
torch.cuda.current_stream().wait_stream(s)

# 捕获：pos=0 时的单步 decode
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    static_output = model(static_x, static_k_cache, static_v_cache, 0)

# 模拟自回归生成
print("Simulating autoregressive decode...")
outputs = []
for step in range(32):
    token_emb = torch.randn(B, 1, D, device=device)
    static_x.copy_(token_emb)
    graph.replay()
    outputs.append(static_output.clone())

print(f"Generated {len(outputs)} steps, each output: {outputs[0].shape}")
print("Done!")
```

### 运行

```bash
python demo_07_autoregressive_inference.py
```

### 注意

这是一个**简化的教学示例**。真实 LLM 推理中：
- `pos` 每步递增，但 graph 里记录的是 `pos=0` 的逻辑
- 生产系统（如 vLLM）用 **paged attention** + 为每个 `batch_size` 单独捕获 graph 来解决这个问题
- 详见 [7.2 节](#72-cuda-graph-在-vllm-中的应用)

## 4.2 训练加速与梯度累积（Demo 09）

### 要解决的问题

原教程聚焦推理场景，但 CUDA Graph 在训练中同样能显著加速，尤其是小 batch 训练。

### 训练 vs 推理的关键区别

| 维度 | 推理 | 训练 |
|------|------|------|
| 捕获范围 | forward only | forward + backward + optimizer.step |
| Warmup 需求 | 3 次 | 11+ 次（optimizer state 初始化更多） |
| Kernel 数量 | N | ~3N |
| 静态张量 | input + output | input + label + loss + gradients |
| Dropout | `eval()` 关掉 | 需要特殊处理 |

### 完整代码

```python
# demo_09_training_cuda_graph.py
import torch
import torch.nn as nn
import time

device = "cuda"

class SimpleClassifier(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=1024, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )
    def forward(self, x):
        return self.net(x)

model = SimpleClassifier().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

batch_size, input_dim, num_classes = 64, 512, 10

# --- Step 1: 创建静态缓冲区 ---
static_x = torch.randn(batch_size, input_dim, device=device)
static_y = torch.randint(0, num_classes, (batch_size,), device=device)

# --- Step 2: 充分 Warmup ---
# 训练比推理有更多需要初始化的状态：
# cuDNN autotuner、cuBLAS workspace、Adam 的 exp_avg/exp_avg_sq
print("Warming up (11 iters for training)...")
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(11):
        optimizer.zero_grad(set_to_none=True)
        logits = model(static_x)
        loss = loss_fn(logits, static_y)
        loss.backward()
        optimizer.step()
torch.cuda.current_stream().wait_stream(s)

# --- Step 3: 捕获完整训练步 ---
print("Capturing training graph...")
graph = torch.cuda.CUDAGraph()
optimizer.zero_grad(set_to_none=True)

with torch.cuda.graph(graph):
    static_logits = model(static_x)
    static_loss = loss_fn(static_logits, static_y)
    static_loss.backward()
    optimizer.step()

print(f"Graph captured!")

# --- Step 4: 使用 Graph 训练 ---
STEPS = 500

# 基线：Eager 训练
model_eager = SimpleClassifier().to(device)
opt_eager = torch.optim.Adam(model_eager.parameters(), lr=1e-3)

torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(STEPS):
    x = torch.randn(batch_size, input_dim, device=device)
    y = torch.randint(0, num_classes, (batch_size,), device=device)
    opt_eager.zero_grad(set_to_none=True)
    loss = loss_fn(model_eager(x), y)
    loss.backward()
    opt_eager.step()
torch.cuda.synchronize()
t_eager = (time.perf_counter() - t0) * 1000

# Graph 训练
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(STEPS):
    static_x.copy_(torch.randn(batch_size, input_dim, device=device))
    static_y.copy_(torch.randint(0, num_classes, (batch_size,), device=device))
    graph.replay()
torch.cuda.synchronize()
t_graph = (time.perf_counter() - t0) * 1000

print(f"\n--- Training ({STEPS} steps) ---")
print(f"Eager:  {t_eager:.1f} ms ({t_eager/STEPS:.3f} ms/step)")
print(f"Graph:  {t_graph:.1f} ms ({t_graph/STEPS:.3f} ms/step)")
print(f"Speedup: {t_eager/t_graph:.2f}x")

# ==============================
# 附加：梯度累积 + CUDA Graph
# ==============================
print("\n=== Gradient Accumulation ===")

model_ga = SimpleClassifier().to(device)
opt_ga = torch.optim.Adam(model_ga.parameters(), lr=1e-3)
accum_steps = 4

static_x_ga = torch.randn(batch_size, input_dim, device=device)
static_y_ga = torch.randint(0, num_classes, (batch_size,), device=device)

# Warmup
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(11):
        logits = model_ga(static_x_ga)
        loss = loss_fn(logits, static_y_ga) / accum_steps
        loss.backward()
        opt_ga.step()
        opt_ga.zero_grad(set_to_none=True)
torch.cuda.current_stream().wait_stream(s)
opt_ga.zero_grad(set_to_none=True)

# Graph A: 只做 forward + backward（梯度累积中间步）
graph_accum = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph_accum):
    logits_ga = model_ga(static_x_ga)
    loss_ga = loss_fn(logits_ga, static_y_ga) / accum_steps
    loss_ga.backward()

# Graph B: forward + backward + step + zero_grad（累积完成步）
graph_step = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph_step):
    logits_gs = model_ga(static_x_ga)
    loss_gs = loss_fn(logits_gs, static_y_ga) / accum_steps
    loss_gs.backward()
    opt_ga.step()
    opt_ga.zero_grad(set_to_none=True)

# 训练循环
for i in range(100):
    static_x_ga.copy_(torch.randn(batch_size, input_dim, device=device))
    static_y_ga.copy_(torch.randint(0, num_classes, (batch_size,), device=device))
    if (i + 1) % accum_steps == 0:
        graph_step.replay()    # 最后一个 micro-batch
    else:
        graph_accum.replay()   # 中间 micro-batch
torch.cuda.synchronize()

print(f"Gradient accumulation done (100 micro-steps, accum={accum_steps})")
print("Done!")
```

### 运行

```bash
python demo_09_training_cuda_graph.py
```

### 梯度累积策略图解

```
micro-batch 1:  graph_accum.replay()   → forward + backward（梯度累积）
micro-batch 2:  graph_accum.replay()   → forward + backward（梯度累积）
micro-batch 3:  graph_accum.replay()   → forward + backward（梯度累积）
micro-batch 4:  graph_step.replay()    → forward + backward + optimizer.step + zero_grad
                                          ↑ 第 4 步才更新参数
```

## 4.3 动态 Shape 的 Graph Pool（Demo 10）

### 要解决的问题

CUDA Graph 不支持动态 shape（[6.1 节](#61-动态-shape-问题)），但真实场景中请求 shape 千变万化。本 demo 展示生产框架（vLLM、TensorRT-LLM）的核心策略：**Graph Pool 模式**。

### 核心思路

```
预捕获阶段（服务启动时）：
  为 batch_size ∈ {1, 4, 8, 16} × seq_len ∈ {32, 64, 128, 256, 512}
  各捕获一个 Graph → 共 20 个 Graph

请求到达时：
  输入 shape = (6, 100, 256)
  → batch_size=6 没有精确匹配
  → 选择策略：pad 到 (8, 128, 256)，使用 graph[(8, 128)]
  → 输出截取 [:6, :100, :]
  → 如果完全没有合适的 graph → 回退到 eager 模式
```

### 完整代码

```python
# demo_10_dynamic_shape_pool.py
import torch
import torch.nn as nn
import time
from typing import Dict, Tuple, Optional

device = "cuda"

class EncoderModel(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
            batch_first=True, dropout=0.0  # Graph 捕获时 dropout 必须关掉
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
    def forward(self, x):
        return self.encoder(x)

class CUDAGraphPool:
    """
    为一组预定义的 (batch_size, seq_len) 各捕获一个 CUDA Graph。
    运行时根据输入 shape 选择最优的 graph。
    """
    def __init__(self, model: nn.Module, d_model: int = 256):
        self.model = model
        self.d_model = d_model
        self.graphs: Dict[Tuple[int, int], dict] = {}
        self._pool = torch.cuda.graph_pool_handle()  # 共享显存池

    def capture(self, batch_sizes: list, seq_lens: list, warmup_iters: int = 3):
        """为每个 (batch_size, seq_len) 组合捕获一个 graph"""
        self.model.eval()
        total = len(batch_sizes) * len(seq_lens)
        captured = 0

        for bs in batch_sizes:
            for sl in seq_lens:
                static_input = torch.randn(bs, sl, self.d_model, device=device)
                static_output = None

                # Warmup
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(warmup_iters):
                        _ = self.model(static_input)
                torch.cuda.current_stream().wait_stream(s)

                # 捕获（使用共享 pool 节省显存）
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._pool):
                    static_output = self.model(static_input)

                self.graphs[(bs, sl)] = {
                    "graph": graph,
                    "static_input": static_input,
                    "static_output": static_output,
                }
                captured += 1
                print(f"  Captured {captured}/{total}: batch={bs}, seq_len={sl}")

        print(f"Graph pool ready: {len(self.graphs)} graphs")

    def find_best_graph(self, batch_size: int, seq_len: int) -> Optional[Tuple[int, int]]:
        """找到能容纳给定 shape 的最小 graph"""
        if (batch_size, seq_len) in self.graphs:
            return (batch_size, seq_len)
        candidates = [(bs, sl) for bs, sl in self.graphs
                      if bs == batch_size and sl >= seq_len]
        if candidates:
            return min(candidates, key=lambda x: x[1])
        return None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, sl, _ = x.shape
        key = self.find_best_graph(bs, sl)

        if key is None:
            return self.model(x)  # 回退 eager

        entry = self.graphs[key]
        graph_sl = key[1]

        if sl == graph_sl:
            entry["static_input"].copy_(x)
            entry["graph"].replay()
            return entry["static_output"].clone()
        else:
            padded = torch.zeros(bs, graph_sl, self.d_model, device=device)
            padded[:, :sl, :] = x
            entry["static_input"].copy_(padded)
            entry["graph"].replay()
            return entry["static_output"][:, :sl, :].clone()

# ==============================
# 使用示例
# ==============================
if __name__ == "__main__":
    model = EncoderModel(d_model=256, nhead=8, num_layers=2).to(device).eval()
    pool = CUDAGraphPool(model, d_model=256)

    print("=== Capturing graphs ===")
    pool.capture(
        batch_sizes=[1, 4, 8, 16],
        seq_lens=[32, 64, 128, 256, 512],
    )

    # 测试
    print("\n=== Tests ===")

    # 精确匹配
    x = torch.randn(8, 128, 256, device=device)
    out = pool.forward(x)
    print(f"Exact match (8,128): output {out.shape}")

    # Padding 匹配
    x = torch.randn(8, 100, 256, device=device)
    key = pool.find_best_graph(8, 100)
    out = pool.forward(x)
    print(f"Padded (8,100) → graph {key}: output {out.shape}")

    # 无匹配，回退 eager
    x = torch.randn(3, 100, 256, device=device)
    key = pool.find_best_graph(3, 100)
    out = pool.forward(x)
    print(f"No match (3,100) → eager fallback: output {out.shape}")

    # 性能对比
    print("\n=== Benchmark ===")
    REPS = 500
    for bs, sl in [(1, 64), (8, 128), (16, 256)]:
        x = torch.randn(bs, sl, 256, device=device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(REPS): model(x)
        torch.cuda.synchronize()
        t_eager = (time.perf_counter() - t0) * 1000 / REPS

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(REPS): pool.forward(x)
        torch.cuda.synchronize()
        t_graph = (time.perf_counter() - t0) * 1000 / REPS

        print(f"  ({bs:2d},{sl:3d}): eager={t_eager:.3f}ms, "
              f"graph={t_graph:.3f}ms, speedup={t_eager/t_graph:.2f}x")
    print("Done!")
```

### 运行

```bash
python demo_10_dynamic_shape_pool.py
```

---

# Part 5: 调试与生产篇

## 5.1 调试与正确性验证（Demo 11）

### 捕获失败速查表

| 症状 | 原因 | 修复 |
|------|------|------|
| `operation not permitted when stream is capturing` | 捕获期间有 CPU-GPU 同步 | 移除 `.item()`, `.cpu()`, `print(tensor)` |
| `out of memory` | 捕获期间有新的 cudaMalloc | 预分配所有 tensor |
| 结果全零 | `static_input` 地址变了 | 用 `.copy_()` 而非赋值 |
| 结果不变 | Dropout mask 被冻结 | `model.eval()` |
| 结果微小偏差（1e-5 级别） | 浮点运算顺序差异 | 正常现象 |
| Segfault | static tensor 被 GC | 保持引用 |

### 正确性验证模板

**每次捕获 graph 后都应该运行这个检查：**

```python
def verify_graph(model, graph, static_input, static_output, num_tests=10):
    """验证 graph 输出与 eager 模式一致"""
    model.eval()
    mismatches = 0
    for i in range(num_tests):
        test = torch.randn_like(static_input)

        with torch.no_grad():
            expected = model(test)

        static_input.copy_(test)
        graph.replay()
        actual = static_output.clone()

        if torch.allclose(expected, actual, atol=1e-5, rtol=1e-4):
            max_diff = (expected - actual).abs().max().item()
            print(f"  Test {i}: PASS (max diff={max_diff:.8f})")
        else:
            max_diff = (expected - actual).abs().max().item()
            print(f"  Test {i}: FAIL (max diff={max_diff:.8f})")
            mismatches += 1

    print(f"\n  Result: {num_tests - mismatches}/{num_tests} passed")
    return mismatches == 0
```

### Dropout 在 Graph 中的行为

```python
model.train()  # Dropout 开启
with torch.cuda.graph(graph):
    output = model(input)  # Dropout mask 在此刻生成并固定

graph.replay()  # mask 不变
graph.replay()  # mask 仍然不变

# 结论：推理时务必 model.eval()
# 训练时见 Demo 09 的处理方式
```

### 调试工具

```bash
# 1. 同步模式（定位哪个 kernel 出错）
CUDA_LAUNCH_BLOCKING=1 python your_script.py

# 2. Nsight Systems 性能分析
nsys profile -t cuda,nvtx --gpu-metrics-device=0 python your_script.py

# 3. 在代码中用 NVTX 标记
import torch.cuda.nvtx as nvtx
nvtx.range_push("graph_capture")
with torch.cuda.graph(graph):
    output = model(input)
nvtx.range_pop()
```

### 显存泄漏检测

```python
def check_memory(tag=""):
    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    print(f"[{tag}] Allocated: {allocated:.1f} MB, Reserved: {reserved:.1f} MB")

# 创建 graph 前后对比
check_memory("before")
# ... create graphs ...
check_memory("after")

# 正确销毁
del graph
torch.cuda.empty_cache()
check_memory("cleanup")
```

### 运行完整 demo

```bash
python demo_11_graph_debug.py
```

## 5.2 显存池管理（Demo 12）

### 要解决的问题

每个 CUDA Graph 锁定中间激活的显存。10 个不同 batch size 各一个 graph → 显存占用 ≈ 10 倍。

### Pool 机制

```python
pool = torch.cuda.graph_pool_handle()

# 多个 graph 共享同一个 pool
with torch.cuda.graph(graph_a, pool=pool): ...
with torch.cuda.graph(graph_b, pool=pool): ...
# 显存占用 ≈ max(graph_a, graph_b) 而非 sum
```

### 安全规则

```
✅ 安全：串行选择执行（同一时刻只有一个 graph 在跑）
   if condition:
       graph_a.replay()
   else:
       graph_b.replay()

❌ 危险：并行执行共享 pool 的 graph（内存冲突！）
   stream1.launch(graph_a.replay)
   stream2.launch(graph_b.replay)

✅ 如果需要并行：使用不同的 pool
   pool_1 = torch.cuda.graph_pool_handle()
   pool_2 = torch.cuda.graph_pool_handle()
```

### 完整代码

```python
# demo_12_memory_pool.py
import torch
import torch.nn as nn

device = "cuda"

def get_memory_mb():
    return torch.cuda.memory_allocated() / 1024**2

class HeavyModel(nn.Module):
    def __init__(self, dim=1024):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.ReLU(),
            nn.Linear(dim * 4, dim * 4), nn.ReLU(),
            nn.Linear(dim * 4, dim),
        )
    def forward(self, x):
        return self.layers(x)

model = HeavyModel(dim=1024).to(device).eval()
batch_sizes = [1, 2, 4, 8, 16, 32]

# === 实验 1: 不使用 Pool ===
print("=== WITHOUT pool ===")
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
mem_base = get_memory_mb()

graphs_no_pool = []
for bs in batch_sizes:
    si = torch.randn(bs, 1024, device=device)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): _ = model(si)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        so = model(si)
    graphs_no_pool.append((g, si, so))
    print(f"  bs={bs:2d}: +{get_memory_mb() - mem_base:.1f} MB")

peak_no = torch.cuda.max_memory_allocated() / 1024**2

for g, si, so in graphs_no_pool: del g, si, so
del graphs_no_pool
torch.cuda.empty_cache()

# === 实验 2: 使用 Pool ===
print("\n=== WITH pool ===")
torch.cuda.reset_peak_memory_stats()
mem_base = get_memory_mb()
pool = torch.cuda.graph_pool_handle()

graphs_with_pool = []
for bs in batch_sizes:
    si = torch.randn(bs, 1024, device=device)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): _ = model(si)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):  # ← 共享 pool
        so = model(si)
    graphs_with_pool.append((g, si, so))
    print(f"  bs={bs:2d}: +{get_memory_mb() - mem_base:.1f} MB")

peak_with = torch.cuda.max_memory_allocated() / 1024**2
print(f"\nPeak without pool: {peak_no:.1f} MB")
print(f"Peak with pool:    {peak_with:.1f} MB")
print(f"Saved: {peak_no - peak_with:.1f} MB ({(1 - peak_with/peak_no)*100:.1f}%)")

for g, si, so in graphs_with_pool: del g, si, so
del graphs_with_pool
torch.cuda.empty_cache()
print("Done!")
```

### 运行

```bash
python demo_12_memory_pool.py
```

## 5.3 全方位性能基准（Demo 14）

### 要解决的问题

"CUDA Graph 到底能快多少？" 取决于模型复杂度、batch size、使用的接口。本 demo 给出全面的定量对比。

### 测试矩阵

| 模型 | Kernel 数量 | Batch Sizes |
|------|-----------|-------------|
| TinyMLP (1 层) | ~3 | 1, 4, 16, 64, 256 |
| MediumMLP (5 层) | ~12 | 1, 4, 16, 64, 256 |
| Transformer (4 层) | ~200+ | 1, 4, 8, 16, 32 |

每个组合测试 4 种接口：Eager / CUDAGraph / make_graphed_callables / torch.compile

### 结论速查

```
小 batch + 大模型 = 最大收益（3-10x 加速）
大 batch + 小模型 = 收益有限（1.1-1.5x）
```

### 决策树

```
你的推理延迟是否已满足 SLA？
├─ 是 → 不需要 CUDA Graph
└─ 否 → kernel 数量多吗（>50）？
      ├─ 是 → batch size 小吗（≤16）？
      │     ├─ 是 → 强烈推荐（预期 3-10x）
      │     └─ 否 → 推荐（预期 1.5-3x）
      └─ 否 → 帮助有限，考虑 kernel fusion
```

### 运行

```bash
python demo_14_benchmark_all.py
```

## 5.4 生产部署 Checklist

在将 CUDA Graph 部署到生产环境前，逐项确认：

### 功能正确性

- [ ] `model.eval()` 已调用
- [ ] 正确性验证通过（[5.1 节](#51-调试与正确性验证demo-11)的 `verify_graph`）
- [ ] 所有静态缓冲区的生命周期正确管理（不会被 GC）
- [ ] 使用 `.copy_()` 更新输入，没有重新赋值

### 显存管理

- [ ] 使用 `graph_pool_handle()` 共享显存
- [ ] 了解显存峰值，预留足够空间
- [ ] graph 不再使用时正确销毁（`del graph` + `torch.cuda.empty_cache()`）

### 动态 Shape 处理

- [ ] 已为所有常见 shape 预捕获 graph
- [ ] 有 eager 回退路径处理未预见的 shape
- [ ] Padding 策略不会引入过大的计算浪费

### 性能验证

- [ ] 加速比符合预期
- [ ] Nsight Systems profile 确认 graph replay 没有异常
- [ ] 端到端延迟测试（含 `copy_` 和 `clone` 开销）

### 异常处理

- [ ] CUDA OOM 时有降级策略（回退 eager 或减小 graph pool）
- [ ] graph capture 失败时有清晰的错误日志
- [ ] 监控显存使用率，设置告警阈值

---

# Part 6: 常见坑与限制

## 6.1 动态 shape 问题

```python
# ❌ 错误：每次传不同 shape 的 tensor
for seq_len in [64, 128, 256]:
    x = torch.randn(8, seq_len, 256, device="cuda")
    graphed_model(x)  # ← 会报错或结果错误！

# ✅ 正确方式：为每个 shape 捕获独立的 graph
graphs = {}
for seq_len in [64, 128, 256]:
    sample = (torch.randn(8, seq_len, 256, device="cuda"),)
    graphs[seq_len] = torch.cuda.make_graphed_callables(model, sample)

# 推理时按 shape 选图
graphs[128](real_input)

# ✅ 更好的方式：使用 Graph Pool（见 Demo 10）
```

## 6.2 CPU 分支问题

```python
# ❌ 不能捕获含 Python if 的控制流（CPU 分支在捕获时已固定）
class BadModel(nn.Module):
    def forward(self, x):
        if x.sum() > 0:   # ← CPU 读取 GPU 数据会破坏捕获！
            return x * 2
        return x * -1

# ✅ CUDA 12.4+ 可以用条件节点在 GPU 上做分支（见 Demo 13）
# ✅ 或者为两个分支各录一个 graph，在 Python 层选择
```

## 6.3 内存不能重新分配

```python
# ❌ 错误：在 replay 之间重新分配 static_input
static_input = torch.randn(32, 512, device="cuda")
graph.replay()
static_input = torch.randn(32, 512, device="cuda")  # 新地址！
graph.replay()  # ← 图里存的是旧地址，结果未定义

# ✅ 正确：只更新数据，不换指针
new_data = torch.randn(32, 512, device="cuda")
static_input.copy_(new_data)  # ← 就地复制，地址不变
graph.replay()
```

## 6.4 同步操作限制

Graph 捕获期间，**不能有任何会阻塞流的操作**。

```python
# ❌ 这些操作在捕获期间都不能用
with torch.cuda.graph(graph):
    loss = model(x).sum()
    print(loss.item())              # ← D2H 同步
    loss_cpu = loss.cpu()           # ← D2H copy
    torch.cuda.synchronize()        # ← 显式同步
    if loss > 0:                    # ← CPU 读 GPU 值
        pass

# ✅ 把读取操作移到 graph 外面
with torch.cuda.graph(graph):
    static_loss = model(x).sum()   # 只录制计算

graph.replay()
print(static_loss.item())          # replay 之后再读取
```

## 6.5 Dropout 与随机性

```python
# Graph 会捕获随机数生成器的状态
# 每次 replay 用的都是相同的 dropout mask

model.train()
with torch.cuda.graph(graph):
    out = model(input)     # dropout mask 在此刻固定

graph.replay()  # 相同 mask
graph.replay()  # 相同 mask

# ✅ 推理时：model.eval() 关掉 dropout
# ✅ 训练时：每次 replay 前手动设置 RNG 状态
```

## 6.6 捕获失败速查表

| 症状 | 最可能原因 | 修复方法 |
|------|-----------|---------|
| `operation not permitted when stream is capturing` | `.item()`, `.cpu()`, `print(tensor)` | 移到 graph 外 |
| `CUDA error: out of memory` during capture | 捕获期间创建了新 tensor | 预分配所有 buffer |
| 结果全零 | `static_input` 被重新赋值（新地址） | 使用 `.copy_()` |
| 每次结果完全相同 | Dropout mask 被冻结 | `model.eval()` |
| 结果与 eager 有微小差异（<1e-5） | 浮点运算顺序不同 | 正常现象，可忽略 |
| Segfault | static tensor 被 Python GC 回收 | 保持全局引用 |
| Warmup 不够导致第一次正确后续错误 | cuBLAS/cuDNN 初始化被录进图 | 增加 warmup 次数 |

---

# Part 7: 附录

## 7.1 CUDA Graph 与其他技术的协同

### Flash Attention + CUDA Graph

Flash Attention 减少了 kernel 数量，但整个 Transformer 仍有很多 kernel。两者可以叠加：

```python
model = TransformerWithFlashAttn().to(device).eval()
with torch.cuda.graph(graph):
    output = model(static_input)  # Flash Attention kernel 也会被录进 graph
```

**注意**：某些 Flash Attention 实现首次调用会做动态内存分配，需要充分 warmup。

### Quantization + CUDA Graph

量化后 kernel 更快 → CPU 调度开销占比更高 → CUDA Graph 收益反而更大：

```python
model = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
with torch.cuda.graph(graph):
    output = model(static_input)
```

### Multi-GPU + CUDA Graph

每个 GPU 独立捕获自己的 graph。NCCL all-reduce 也可以被捕获进 graph（PyTorch ≥ 2.0）：

```python
for rank in range(world_size):
    with torch.cuda.device(rank):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = model(static_input)
```

### 流水线 Overlap

数据预处理和推理可以在不同 stream 上 overlap：

```python
stream_prep = torch.cuda.Stream()
stream_infer = torch.cuda.Stream()

for batch in dataloader:
    with torch.cuda.stream(stream_prep):
        static_raw.copy_(batch)
        preprocess_graph.replay()

    stream_infer.wait_stream(stream_prep)
    with torch.cuda.stream(stream_infer):
        inference_graph.replay()
```

## 7.2 CUDA Graph 在 vLLM 中的应用

vLLM 的 `CUDAGraphRunner` 就是本文原理的生产级实现：

```
vllm/worker/model_runner.py
  └── CUDAGraphRunner
      ├── capture()      # 对应 Step 3-5（捕获 + 实例化）
      ├── forward()      # 对应 Step 6（replay）
      └── _update_batch  # 对应 static_input.copy_()
```

**关键策略**：vLLM 对不同的 `batch_size`（1, 2, 4, 8, ...）分别捕获图，推理时按实际 batch 选图。这就是 vLLM 推理吞吐极高的核心原因之一——也就是本文 [Demo 10](#43-动态-shape-的-graph-pooldemo-10) 展示的 Graph Pool 模式。

## 7.3 完整 Demo 汇总表

| # | 文件名 | 层级 | 内容 | 难度 | 路线 |
|---|--------|------|------|------|------|
| 01 | `demo_01_stream_capture.cu` | CUDA C++ | Stream Capture 基础 | ⭐ | 专家 |
| 02 | `demo_02_manual_build.cu` | CUDA C++ | 手动构建 Graph 节点 | ⭐⭐ | 专家 |
| 03 | `demo_03_graph_update.cu` | CUDA C++ | 原地更新节点参数 | ⭐⭐ | 专家 |
| 04 | `demo_04_torch_cuda_graph.py` | PyTorch 低层 | **入门首选** CUDAGraph | ⭐ | 入门 |
| 05 | `demo_05_make_graphed_callables.py` | PyTorch 高层 | 一行代码封装 | ⭐ | 入门 |
| 06 | `demo_06_torch_compile.py` | PyTorch 2.x | torch.compile 加速 | ⭐ | 入门 |
| 07 | `demo_07_autoregressive_inference.py` | 实战 | LLM decode 场景 | ⭐⭐⭐ | 进阶 |
| 08 | `demo_08_multi_stream_graph.cu` | CUDA C++ 进阶 | 多流并行 Graph | ⭐⭐⭐ | 专家 |
| 09 | `demo_09_training_cuda_graph.py` | PyTorch 训练 | 训练加速+梯度累积 | ⭐⭐⭐ | 进阶 |
| 10 | `demo_10_dynamic_shape_pool.py` | 生产模式 | 动态 Shape Graph Pool | ⭐⭐⭐ | 生产 |
| 11 | `demo_11_graph_debug.py` | 调试 | 正确性验证+常见坑 | ⭐⭐ | 进阶 |
| 12 | `demo_12_memory_pool.py` | 显存管理 | Pool 机制+显存节省 | ⭐⭐ | 生产 |
| 13 | `demo_13_conditional_node.cu` | CUDA 12.x | GPU-side 条件分支 | ⭐⭐⭐⭐ | 专家 |
| 14 | `demo_14_benchmark_all.py` | 性能分析 | 全方位基准测试 | ⭐⭐ | 生产 |

---

*文档版本：2026-06-22 | 适配：CUDA 11.x+、12.x、PyTorch 2.x*
