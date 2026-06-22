# demo_10_dynamic_shape_pool.py
"""
动态 Shape 的 Graph Pool 模式

原教程 8.1 节提到"不同 shape 不能复用同一个 graph"，但没有给出完整的解决方案。
本 demo 展示生产中最常用的 Graph Pool 模式：
- 预先为一组 shape 各捕获一个 graph
- 运行时根据实际 shape 选择对应的 graph
- 这也是 vLLM、TensorRT-LLM 等框架的核心策略

核心思想：用空间（多个 graph 占显存）换时间（每次 launch 极快）
"""

import torch
import torch.nn as nn
import time
from typing import Dict, Tuple, Optional

device = "cuda"

# ==============================
# 待加速的模型
# ==============================
class EncoderModel(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
            batch_first=True, dropout=0.0  # Graph 捕获时 dropout 必须关掉或固定
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x):
        return self.encoder(x)


# ==============================
# Graph Pool 管理器
# ==============================
class CUDAGraphPool:
    """
    为一组预定义的 (batch_size, seq_len) 各捕获一个 CUDA Graph。
    运行时根据输入 shape 选择最优的 graph。

    策略：
    - 精确匹配：输入 shape 刚好命中已捕获的 shape
    - Padding 匹配：输入 shape 小于某个已捕获的 shape，pad 到该 shape 后使用
    - 回退到 eager：没有合适的 graph 时走正常推理
    """

    def __init__(self, model: nn.Module, d_model: int = 256):
        self.model = model
        self.d_model = d_model
        self.graphs: Dict[Tuple[int, int], dict] = {}
        self._pool = torch.cuda.graph_pool_handle()

    def capture(self, batch_sizes: list, seq_lens: list, warmup_iters: int = 3):
        """为每个 (batch_size, seq_len) 组合捕获一个 graph"""
        self.model.eval()
        total = len(batch_sizes) * len(seq_lens)
        captured = 0

        for bs in batch_sizes:
            for sl in seq_lens:
                # 静态缓冲区
                static_input = torch.randn(bs, sl, self.d_model, device=device)
                static_output = None

                # Warmup
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(warmup_iters):
                        _ = self.model(static_input)
                torch.cuda.current_stream().wait_stream(s)

                # 捕获
                # 关键：使用 pool 参数共享内存池，减少总显存占用
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._pool):
                    static_output = self.model(static_input)

                self.graphs[(bs, sl)] = {
                    "graph": graph,
                    "static_input": static_input,
                    "static_output": static_output,
                }

                captured += 1
                print(f"  Captured graph {captured}/{total}: "
                      f"batch={bs}, seq_len={sl}")

        print(f"Graph pool ready: {len(self.graphs)} graphs captured")

    def find_best_graph(self, batch_size: int, seq_len: int) -> Optional[Tuple[int, int]]:
        """
        找到能容纳给定 shape 的最小 graph。
        策略：batch_size 必须精确匹配，seq_len 可以 pad 到更大的值。
        """
        # 精确匹配
        if (batch_size, seq_len) in self.graphs:
            return (batch_size, seq_len)

        # 找最小的能容纳的 seq_len
        candidates = []
        for (bs, sl) in self.graphs:
            if bs == batch_size and sl >= seq_len:
                candidates.append((bs, sl))

        if candidates:
            return min(candidates, key=lambda x: x[1])

        return None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        智能推理：
        1. 尝试找到匹配的 graph
        2. 如果找到，pad 输入 → replay → 截取有效输出
        3. 如果找不到，回退到 eager 模式
        """
        bs, sl, _ = x.shape
        key = self.find_best_graph(bs, sl)

        if key is None:
            # 回退到 eager 模式
            return self.model(x)

        entry = self.graphs[key]
        graph_sl = key[1]

        if sl == graph_sl:
            # 精确匹配，直接使用
            entry["static_input"].copy_(x)
            entry["graph"].replay()
            return entry["static_output"].clone()
        else:
            # 需要 padding
            padded = torch.zeros(bs, graph_sl, self.d_model, device=device)
            padded[:, :sl, :] = x
            entry["static_input"].copy_(padded)
            entry["graph"].replay()
            return entry["static_output"][:, :sl, :].clone()

    def memory_usage(self) -> str:
        """报告 graph pool 的显存占用"""
        total_params = 0
        for key, entry in self.graphs.items():
            inp = entry["static_input"]
            out = entry["static_output"]
            total_params += inp.numel() + out.numel()
        mb = total_params * 4 / (1024 * 1024)  # float32
        return f"{len(self.graphs)} graphs, ~{mb:.1f} MB static buffers"


# ==============================
# 使用示例
# ==============================
if __name__ == "__main__":
    model = EncoderModel(d_model=256, nhead=8, num_layers=2).to(device).eval()

    # 创建 Graph Pool
    pool = CUDAGraphPool(model, d_model=256)

    # 为常见 shape 预捕获 graph
    print("=== Capturing graphs for common shapes ===")
    batch_sizes = [1, 4, 8, 16]
    seq_lens = [32, 64, 128, 256, 512]
    pool.capture(batch_sizes, seq_lens)

    print(f"\nMemory usage: {pool.memory_usage()}")

    # ==============================
    # 测试不同场景
    # ==============================
    print("\n=== Test: Exact match ===")
    x = torch.randn(8, 128, 256, device=device)
    out = pool.forward(x)
    out_eager = model(x)
    diff = (out - out_eager).abs().max().item()
    print(f"  Input: (8, 128, 256) → exact match graph (8, 128)")
    print(f"  Max diff vs eager: {diff:.6f}")

    print("\n=== Test: Padded match ===")
    x = torch.randn(8, 100, 256, device=device)
    key = pool.find_best_graph(8, 100)
    out = pool.forward(x)
    print(f"  Input: (8, 100, 256) → padded to graph {key}")
    print(f"  Output shape: {out.shape}")

    print("\n=== Test: No match (fallback to eager) ===")
    x = torch.randn(3, 100, 256, device=device)
    key = pool.find_best_graph(3, 100)
    out = pool.forward(x)
    print(f"  Input: (3, 100, 256) → key={key}, fallback to eager")
    print(f"  Output shape: {out.shape}")

    # ==============================
    # 性能对比
    # ==============================
    print("\n=== Performance benchmark ===")
    REPS = 500

    for bs, sl in [(1, 64), (8, 128), (16, 256)]:
        x = torch.randn(bs, sl, 256, device=device)

        # Eager
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(REPS):
                model(x)
        torch.cuda.synchronize()
        t_eager = (time.perf_counter() - t0) * 1000 / REPS

        # Graph pool
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(REPS):
            pool.forward(x)
        torch.cuda.synchronize()
        t_graph = (time.perf_counter() - t0) * 1000 / REPS

        print(f"  Shape ({bs:2d}, {sl:3d}): eager={t_eager:.3f}ms, "
              f"graph={t_graph:.3f}ms, speedup={t_eager/t_graph:.2f}x")

    # ==============================
    # 模拟真实推理场景：请求 shape 不固定
    # ==============================
    print("\n=== Simulating real inference with variable shapes ===")
    import random
    random.seed(42)

    request_shapes = [(random.choice([1, 4, 8, 16]),
                       random.choice([32, 50, 64, 80, 100, 128, 200, 256]))
                      for _ in range(100)]

    hits = 0
    padded = 0
    misses = 0
    for bs, sl in request_shapes:
        key = pool.find_best_graph(bs, sl)
        if key is None:
            misses += 1
        elif key == (bs, sl):
            hits += 1
        else:
            padded += 1

    print(f"  100 requests: {hits} exact hits, {padded} padded, {misses} misses")
    print(f"  Graph utilization: {(hits + padded) / 100 * 100:.0f}%")
    print("\nDone!")
