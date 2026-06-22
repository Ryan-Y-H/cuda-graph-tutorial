# demo_05_make_graphed_callables.py
"""
make_graphed_callables：一行代码封装 CUDA Graph

自动处理 warmup、capture、静态 buffer 管理，接口与原模型完全相同。
"""

import torch
import torch.nn as nn
import time

device = "cuda"

class TwoHeadModel(nn.Module):
    """双头模型：共享编码器 + 两个独立头"""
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

sample_input = (torch.randn(16, 256, device=device),)

# 一行搞定
graphed_model = torch.cuda.make_graphed_callables(model, sample_input)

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
