# demo_14_benchmark_all.py
"""
CUDA Graph 全方位性能基准测试

覆盖维度：
1. 不同模型复杂度（浅层 MLP → 深层 Transformer）
2. 不同 batch size（小 batch 受益更大）
3. 不同接口（CUDAGraph / make_graphed_callables / torch.compile）
4. Eager vs Graph 的 CPU/GPU 时间拆解

最终生成一个汇总表格，帮助你判断什么场景下用 CUDA Graph 收益最大。
"""

import torch
import torch.nn as nn
import time
import sys

device = "cuda"

# ==============================
# 模型定义
# ==============================

class TinyMLP(nn.Module):
    """极小模型：kernel 少，单 kernel 开销占比低"""
    def __init__(self, dim=256):
        super().__init__()
        self.fc = nn.Linear(dim, dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.fc(x))

class MediumMLP(nn.Module):
    """中等模型：多个 kernel，典型的推理场景"""
    def __init__(self, dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.ReLU(),
            nn.Linear(dim * 2, dim * 2), nn.ReLU(),
            nn.Linear(dim * 2, dim), nn.LayerNorm(dim),
        )

    def forward(self, x):
        return self.net(x)

class DeepTransformer(nn.Module):
    """大模型：大量 kernel，CPU 调度开销极高"""
    def __init__(self, d_model=256, nhead=8, num_layers=4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
            batch_first=True, dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, d_model)

    def forward(self, x):
        return self.head(self.encoder(x))

# ==============================
# 基准测试工具
# ==============================

def benchmark_eager(model, input_tensor, reps=500, warmup=50):
    """测量 eager 模式的延迟"""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(input_tensor)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(reps):
            model(input_tensor)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000 / reps

def benchmark_cuda_graph(model, input_shape, reps=500, warmup=50):
    """测量手动 CUDAGraph 的延迟（含 copy_ 开销）"""
    model.eval()
    static_input = torch.randn(*input_shape, device=device)

    # Warmup
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = model(static_input)
    torch.cuda.current_stream().wait_stream(s)

    # Capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_output = model(static_input)

    # Warmup replay
    real_input = torch.randn(*input_shape, device=device)
    for _ in range(warmup):
        static_input.copy_(real_input)
        graph.replay()
    torch.cuda.synchronize()

    # Benchmark
    t0 = time.perf_counter()
    for _ in range(reps):
        static_input.copy_(real_input)
        graph.replay()
    torch.cuda.synchronize()
    latency = (time.perf_counter() - t0) * 1000 / reps

    del graph
    return latency

def benchmark_make_graphed(model, input_shape, reps=500, warmup=50):
    """测量 make_graphed_callables 的延迟"""
    model.eval()
    sample = (torch.randn(*input_shape, device=device),)

    try:
        graphed = torch.cuda.make_graphed_callables(model, sample)
    except Exception as e:
        return None  # 某些模型可能不兼容

    real_input = torch.randn(*input_shape, device=device)
    for _ in range(warmup):
        graphed(real_input)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(reps):
        graphed(real_input)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / reps

def benchmark_compile(model, input_shape, reps=500, warmup=50):
    """测量 torch.compile 的延迟"""
    model.eval()
    try:
        compiled = torch.compile(model, mode="reduce-overhead")
    except Exception:
        return None

    real_input = torch.randn(*input_shape, device=device)

    # torch.compile 的首次调用会触发编译
    with torch.no_grad():
        for _ in range(warmup + 5):  # 额外的 warmup 确保编译完成
            compiled(real_input)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(reps):
            compiled(real_input)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / reps

# ==============================
# 主测试
# ==============================

def run_benchmark():
    print("=" * 80)
    print("CUDA Graph Comprehensive Benchmark")
    print("=" * 80)

    # GPU 信息
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"PyTorch: {torch.__version__}")
    print()

    # 测试配置
    configs = [
        # (名称, 模型工厂, batch_sizes, 额外 shape 维度)
        ("TinyMLP (1 layer)",    lambda: TinyMLP(256).to(device),
         [1, 4, 16, 64, 256], lambda bs: (bs, 256)),
        ("MediumMLP (5 layers)", lambda: MediumMLP(512).to(device),
         [1, 4, 16, 64, 256], lambda bs: (bs, 512)),
        ("Transformer (4 layers, seq=64)", lambda: DeepTransformer(256, 8, 4).to(device),
         [1, 4, 8, 16, 32],  lambda bs: (bs, 64, 256)),
    ]

    REPS = 300

    for model_name, model_fn, batch_sizes, shape_fn in configs:
        print("-" * 80)
        print(f"Model: {model_name}")
        print("-" * 80)
        print(f"{'BS':>4} | {'Eager':>10} | {'CUDAGraph':>10} | {'Graphed':>10} | "
              f"{'Compile':>10} | {'Best Speedup':>12}")
        print(f"{'':>4} | {'(ms)':>10} | {'(ms)':>10} | {'(ms)':>10} | "
              f"{'(ms)':>10} | {'':>12}")
        print("-" * 80)

        for bs in batch_sizes:
            shape = shape_fn(bs)
            model = model_fn()
            x = torch.randn(*shape, device=device)

            t_eager = benchmark_eager(model, x, REPS)
            t_graph = benchmark_cuda_graph(model, shape, REPS)
            t_graphed = benchmark_make_graphed(model, shape, REPS)

            # torch.compile 可能很慢，大 batch 时跳过以节省时间
            if bs <= 64:
                t_compile = benchmark_compile(model, shape, REPS)
            else:
                t_compile = None

            # 计算最佳加速比
            times = [t for t in [t_graph, t_graphed, t_compile] if t is not None]
            best = min(times) if times else t_eager
            speedup = t_eager / best

            def fmt(t):
                return f"{t:.3f}" if t is not None else "N/A"

            print(f"{bs:4d} | {fmt(t_eager):>10} | {fmt(t_graph):>10} | "
                  f"{fmt(t_graphed):>10} | {fmt(t_compile):>10} | "
                  f"{speedup:>10.2f}x")

            del model
            torch.cuda.empty_cache()

        print()

    # ==============================
    # 关键发现总结
    # ==============================
    print("=" * 80)
    print("Key Findings")
    print("=" * 80)
    print("""
    1. 小 batch + 大模型 = CUDA Graph 收益最大
       → kernel 本身很快，CPU 调度开销占比高
       → CUDA Graph 消除了大部分 CPU-side 开销

    2. 大 batch = CUDA Graph 收益递减
       → kernel 执行时间占主导，CPU 调度开销占比变低
       → 但 Graph 仍有 10-30% 的加速（消除 dispatch 开销）

    3. 极小模型（1-2 个 kernel）= CUDA Graph 收益最小
       → 只有 1-2 次 kernel launch，节省的调度开销有限
       → 但 copy_ 的开销几乎可忽略

    4. torch.compile 在大多数场景下表现最好
       → 自动融合 kernel（减少 kernel 数量）+ 自动 CUDA Graph
       → 缺点：首次编译耗时较长（秒级）
       → 适合长期运行的推理服务

    5. 手动 CUDAGraph vs make_graphed_callables
       → make_graphed_callables 更简洁，性能几乎相同
       → 手动 CUDAGraph 提供更细粒度的控制（如多流、参数更新）

    最佳实践选择路径：
    ┌──────────────────────────────────────┐
    │ 能用 torch.compile？                  │
    │   ├─ 是 → torch.compile               │
    │   └─ 否 → 模型有多个子模块？            │
    │         ├─ 是 → make_graphed_callables │
    │         └─ 否 → 手动 CUDAGraph          │
    └──────────────────────────────────────┘
    """)


if __name__ == "__main__":
    run_benchmark()
