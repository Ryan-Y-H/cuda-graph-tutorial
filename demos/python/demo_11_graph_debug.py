# demo_11_graph_debug.py
"""
CUDA Graph 的调试与可视化

CUDA Graph 一旦出错，排查非常困难（因为执行是 opaque 的）。
本 demo 展示实用的调试技巧：

1. 获取 graph 结构信息（节点数、类型、依赖关系）
2. 用 CUDA 工具验证 graph 正确性
3. 捕获失败的常见原因和诊断方法
4. 使用 Nsight Systems 分析 graph 性能
"""

import torch
import torch.nn as nn
import os

device = "cuda"

# ==============================
# 1. Graph 内省 (Introspection)
# ==============================
print("=" * 60)
print("1. Graph Introspection")
print("=" * 60)

model = nn.Sequential(
    nn.Linear(256, 512),
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.LayerNorm(256),
).to(device).eval()

static_input = torch.randn(8, 256, device=device)

# Warmup
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        _ = model(static_input)
torch.cuda.current_stream().wait_stream(s)

# 捕获
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    static_output = model(static_input)

# 打印 graph 基本信息
print(f"Graph object: {graph}")
print(f"Graph pool: {graph.pool()}")

# ==============================
# 2. 捕获失败的常见场景和诊断
# ==============================
print("\n" + "=" * 60)
print("2. Common Capture Failures & Diagnostics")
print("=" * 60)

# --- 场景 A: CPU-GPU 同步操作 ---
print("\n--- Scenario A: CPU-GPU sync during capture ---")
print("以下操作在捕获期间会导致失败:")
print("  - tensor.item()         # 触发 D2H copy + sync")
print("  - tensor.cpu()          # 触发 D2H copy")
print("  - print(tensor)         # 隐式 .item()")
print("  - torch.cuda.synchronize()")
print("  - if tensor.sum() > 0:  # CPU 读取 GPU 值")

print("\n示例（不会真的执行，仅展示错误模式）:")
print("""
    # ❌ 错误代码
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = model(x)
        loss = out.sum()
        print(f"Loss: {loss.item()}")  # ← 这里会报错！
        # RuntimeError: CUDA error: operation not permitted
        # when stream is capturing

    # ✅ 修复：把 .item() 移到 graph 外面
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = model(x)
        static_loss = out.sum()  # 只录制计算，不读取值

    graph.replay()
    print(f"Loss: {static_loss.item()}")  # ← replay 之后再读取
""")

# --- 场景 B: 动态内存分配 ---
print("--- Scenario B: Dynamic memory allocation ---")
print("捕获期间不能有新的 cudaMalloc（PyTorch 的 tensor 创建通常会触发）")
print("""
    # ❌ 可能出问题的代码
    class BadModel(nn.Module):
        def forward(self, x):
            # torch.cat 可能分配新内存
            parts = [x[:, :128], x[:, 128:]]
            return torch.cat(parts, dim=1)  # 新 tensor!

    # ✅ 更安全的做法
    class SafeModel(nn.Module):
        def forward(self, x):
            # 使用 inplace 或预分配的 buffer
            return x * 2 + 1  # element-wise，不产生新 shape
""")

# --- 场景 C: Dropout 和随机性 ---
print("--- Scenario C: Dropout and randomness ---")
print("Graph 会捕获随机数生成器的状态！")

class ModelWithDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(256, 256)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        return self.dropout(self.linear(x))

model_drop = ModelWithDropout().to(device)

# 训练模式下，dropout 在 graph 中的行为
print("\n演示 Dropout 在 graph 中的行为:")
model_drop.train()

x_test = torch.ones(4, 256, device=device)

# Warmup
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        _ = model_drop(x_test)
torch.cuda.current_stream().wait_stream(s)

graph_drop = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph_drop):
    out_drop = model_drop(x_test)

# 多次 replay，检查 dropout mask 是否相同
results = []
for i in range(3):
    graph_drop.replay()
    results.append(out_drop.clone())

# 比较结果
same_01 = torch.equal(results[0], results[1])
same_12 = torch.equal(results[1], results[2])
print(f"  Replay 0 == Replay 1: {same_01}")
print(f"  Replay 1 == Replay 2: {same_12}")
print(f"  ⚠ 如果结果相同，说明 dropout mask 被"冻结"在捕获时的状态！")
print(f"  → 推理时建议 model.eval() 关闭 dropout")
print(f"  → 训练时需要手动管理 RNG 状态")

# ==============================
# 3. Graph 正确性验证模式
# ==============================
print("\n" + "=" * 60)
print("3. Graph Correctness Verification Pattern")
print("=" * 60)

def verify_graph_correctness(model, graph, static_input, static_output,
                              num_tests=10, atol=1e-5, rtol=1e-4):
    """
    验证 graph 输出与 eager 模式输出一致。
    应在捕获后立即运行，确保 graph 是正确的。

    参数:
        atol: 绝对误差容忍度
        rtol: 相对误差容忍度（浮点运算顺序不同可能导致微小差异）
    """
    model.eval()
    mismatches = 0

    for i in range(num_tests):
        test_input = torch.randn_like(static_input)

        # Eager forward
        with torch.no_grad():
            eager_output = model(test_input)

        # Graph replay
        static_input.copy_(test_input)
        graph.replay()
        graph_output = static_output.clone()

        # 比较
        if not torch.allclose(eager_output, graph_output, atol=atol, rtol=rtol):
            max_diff = (eager_output - graph_output).abs().max().item()
            print(f"  ⚠ Test {i}: max diff = {max_diff:.8f}")
            mismatches += 1
        else:
            max_diff = (eager_output - graph_output).abs().max().item()
            print(f"  ✓ Test {i}: max diff = {max_diff:.8f}")

    if mismatches == 0:
        print(f"\n  ✅ All {num_tests} tests passed! Graph is correct.")
    else:
        print(f"\n  ❌ {mismatches}/{num_tests} tests failed! Graph may be incorrect.")

    return mismatches == 0

# 使用之前捕获的 model 和 graph
model_verify = nn.Sequential(
    nn.Linear(256, 512),
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.LayerNorm(256),
).to(device).eval()

static_in = torch.randn(8, 256, device=device)

s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        _ = model_verify(static_in)
torch.cuda.current_stream().wait_stream(s)

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    static_out = model_verify(static_in)

print("\nRunning correctness verification:")
verify_graph_correctness(model_verify, g, static_in, static_out)

# ==============================
# 4. 使用环境变量调试
# ==============================
print("\n" + "=" * 60)
print("4. Debug Environment Variables")
print("=" * 60)

print("""
调试 CUDA Graph 的有用环境变量:

# 1. 查看 Graph 捕获详细日志
CUDA_LAUNCH_BLOCKING=1 python your_script.py
# 将 GPU 操作变为同步，方便定位哪个 kernel 出错

# 2. PyTorch CUDA Graph 调试
TORCH_CUDA_DEBUG_CUDA_GRAPH=1 python your_script.py
# 增加额外检查，捕获期间的非法操作会给出更清晰的错误信息

# 3. Nsight Systems 性能分析
nsys profile -t cuda,nvtx --gpu-metrics-device=0 python your_script.py
# 生成性能报告，可以看到:
#   - Graph 捕获耗时
#   - 每次 replay 的 kernel 执行时间
#   - Graph 内部的 kernel 并行情况

# 4. 使用 NVTX 标记方便在 Nsight 中定位
import torch.cuda.nvtx as nvtx

nvtx.range_push("graph_capture")
with torch.cuda.graph(graph):
    output = model(input)
nvtx.range_pop()

nvtx.range_push("graph_replay_loop")
for i in range(100):
    nvtx.range_push(f"replay_{i}")
    graph.replay()
    nvtx.range_pop()
nvtx.range_pop()
""")

# ==============================
# 5. Graph 显存泄漏检测
# ==============================
print("=" * 60)
print("5. Memory Leak Detection")
print("=" * 60)

def check_memory_usage(tag=""):
    """打印当前 CUDA 显存使用情况"""
    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    print(f"  [{tag}] Allocated: {allocated:.1f} MB, Reserved: {reserved:.1f} MB")

check_memory_usage("Before graph creation")

graphs_list = []
for i in range(5):
    g = torch.cuda.CUDAGraph()
    si = torch.randn(32, 512, device=device)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = model_verify(si[:, :256])
    torch.cuda.current_stream().wait_stream(s)

    with torch.cuda.graph(g):
        so = model_verify(si[:, :256])
    graphs_list.append((g, si, so))
    check_memory_usage(f"After creating graph {i}")

# 正确销毁 graph
print("\nDestroying graphs...")
for i, (g, si, so) in enumerate(graphs_list):
    del g, si, so
del graphs_list
torch.cuda.empty_cache()
check_memory_usage("After cleanup + empty_cache")

print("""
⚠ 注意事项:
- del graph 不会立即释放显存，需要 torch.cuda.empty_cache()
- Graph 持有对 static tensor 的引用，先 del graph 再 del tensor
- 循环中反复创建 graph 而不销毁会导致显存泄漏
- 使用 graph pool (torch.cuda.graph_pool_handle()) 可以复用显存
""")

print("Done!")
