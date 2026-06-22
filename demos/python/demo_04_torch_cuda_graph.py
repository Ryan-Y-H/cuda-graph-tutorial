# demo_04_torch_cuda_graph.py
"""
PyTorch CUDAGraph 基础用法 + 性能对比

入门首选 Demo：展示 CUDA Graph 的核心流程
  warmup → capture → copy_ → replay → clone
"""

import torch
import torch.nn as nn
import time

device = "cuda"

# ==============================
# Step 1: 定义模型和静态张量
# ==============================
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
static_input = torch.zeros(batch_size, 512, device=device)
static_output = None

# ==============================
# Step 2: 预热（warmup）
# ==============================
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
real_input = torch.randn(batch_size, 512, device=device)
static_input.copy_(real_input)
graph.replay()
result = static_output.clone()

# ==============================
# Step 5: 性能对比
# ==============================
REPS = 500

torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(REPS):
        out = model(real_input)
torch.cuda.synchronize()
t_eager = (time.perf_counter() - t0) * 1000 / REPS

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
