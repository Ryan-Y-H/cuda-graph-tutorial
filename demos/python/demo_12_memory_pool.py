# demo_12_memory_pool.py
"""
CUDA Graph 的显存管理：Memory Pool 机制

问题：
  每个 CUDA Graph 捕获时会"锁定"一块显存，多个 graph 各自独占显存 → 显存爆炸。

解决：
  PyTorch 的 graph_pool_handle() 允许多个 graph 共享同一个内存池。
  前提：共享池的 graph 不会同时执行（串行关系）。

本 demo 展示：
1. 不使用 pool 时的显存占用
2. 使用 pool 时的显存节省
3. Pool 的正确使用方式和注意事项
"""

import torch
import torch.nn as nn

device = "cuda"

# ==============================
# 辅助函数
# ==============================
def get_memory_mb():
    return torch.cuda.memory_allocated() / 1024**2

def get_reserved_mb():
    return torch.cuda.memory_reserved() / 1024**2

class HeavyModel(nn.Module):
    """一个参数量较大的模型，便于观察显存差异"""
    def __init__(self, dim=1024):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim),
        )
    def forward(self, x):
        return self.layers(x)

model = HeavyModel(dim=1024).to(device).eval()

# ==============================
# 实验 1: 不使用 Pool（每个 graph 独占显存）
# ==============================
print("=" * 60)
print("Experiment 1: WITHOUT memory pool")
print("=" * 60)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
mem_baseline = get_memory_mb()
print(f"Baseline memory: {mem_baseline:.1f} MB")

graphs_no_pool = []
batch_sizes = [1, 2, 4, 8, 16, 32]

for bs in batch_sizes:
    static_in = torch.randn(bs, 1024, device=device)

    # Warmup
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = model(static_in)
    torch.cuda.current_stream().wait_stream(s)

    # 捕获（不使用 pool）
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):  # 没有 pool 参数
        static_out = model(static_in)

    graphs_no_pool.append((g, static_in, static_out))
    print(f"  batch_size={bs:2d}: allocated={get_memory_mb():.1f} MB "
          f"(+{get_memory_mb() - mem_baseline:.1f} MB)")

peak_no_pool = torch.cuda.max_memory_allocated() / 1024**2
print(f"\nPeak memory (no pool): {peak_no_pool:.1f} MB")

# 清理
for g, si, so in graphs_no_pool:
    del g, si, so
del graphs_no_pool
torch.cuda.empty_cache()

# ==============================
# 实验 2: 使用 Pool（共享显存）
# ==============================
print("\n" + "=" * 60)
print("Experiment 2: WITH memory pool")
print("=" * 60)

torch.cuda.reset_peak_memory_stats()
mem_baseline = get_memory_mb()
print(f"Baseline memory: {mem_baseline:.1f} MB")

# 创建共享内存池
pool = torch.cuda.graph_pool_handle()

graphs_with_pool = []

for bs in batch_sizes:
    static_in = torch.randn(bs, 1024, device=device)

    # Warmup
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = model(static_in)
    torch.cuda.current_stream().wait_stream(s)

    # 捕获（使用共享 pool）
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):  # ← 关键：传入 pool
        static_out = model(static_in)

    graphs_with_pool.append((g, static_in, static_out))
    print(f"  batch_size={bs:2d}: allocated={get_memory_mb():.1f} MB "
          f"(+{get_memory_mb() - mem_baseline:.1f} MB)")

peak_with_pool = torch.cuda.max_memory_allocated() / 1024**2
print(f"\nPeak memory (with pool): {peak_with_pool:.1f} MB")
print(f"Memory saved: {peak_no_pool - peak_with_pool:.1f} MB "
      f"({(1 - peak_with_pool/peak_no_pool)*100:.1f}%)")

# ==============================
# 验证使用 Pool 时的正确性
# ==============================
print("\n" + "=" * 60)
print("Verification: Pool graphs produce correct results")
print("=" * 60)

for i, bs in enumerate(batch_sizes):
    test_input = torch.randn(bs, 1024, device=device)

    # Eager
    with torch.no_grad():
        expected = model(test_input)

    # Graph
    g, static_in, static_out = graphs_with_pool[i]
    static_in.copy_(test_input)
    g.replay()
    actual = static_out.clone()

    max_diff = (expected - actual).abs().max().item()
    status = "OK" if max_diff < 1e-4 else "MISMATCH"
    print(f"  batch_size={bs:2d}: max_diff={max_diff:.8f} [{status}]")

# ==============================
# Pool 使用注意事项
# ==============================
print("\n" + "=" * 60)
print("Important: Pool Safety Rules")
print("=" * 60)

print("""
Pool 共享内存的前提：共享同一个 pool 的 graph 不会同时执行。

✅ 安全用法（串行执行）:
    pool = torch.cuda.graph_pool_handle()

    # graph_a 和 graph_b 共享 pool，但交替执行，不同时
    for batch in dataloader:
        if batch.type == "short":
            static_in_a.copy_(batch.data)
            graph_a.replay()        # 某一时刻只有一个在执行
        else:
            static_in_b.copy_(batch.data)
            graph_b.replay()        # 另一个此时没有在执行

❌ 危险用法（并行执行，共享 pool 的 graph 会互相覆盖中间结果）:
    stream1 = torch.cuda.Stream()
    stream2 = torch.cuda.Stream()

    # 两个 stream 同时 launch 共享 pool 的 graph → 内存冲突！
    with torch.cuda.stream(stream1):
        graph_a.replay()
    with torch.cuda.stream(stream2):
        graph_b.replay()      # ← graph_a 和 graph_b 的中间 tensor 可能用了同一块显存

✅ 如果需要并行执行，使用不同的 pool:
    pool_1 = torch.cuda.graph_pool_handle()
    pool_2 = torch.cuda.graph_pool_handle()

    with torch.cuda.graph(graph_a, pool=pool_1): ...
    with torch.cuda.graph(graph_b, pool=pool_2): ...
    # 现在可以安全地并行 replay
""")

# 清理
for g, si, so in graphs_with_pool:
    del g, si, so
del graphs_with_pool
torch.cuda.empty_cache()

print("Done!")
