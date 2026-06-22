# demo_06_torch_compile.py
"""
torch.compile + CUDA Graph（PyTorch 2.x）

torch.compile 默认使用 inductor backend，会自动利用 CUDA Graph。
对用户几乎透明，首次调用触发 JIT 编译，后续走 graph。
"""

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

# 方式 A：默认 inductor backend（含 CUDA Graph）
compiled_model = torch.compile(model)

# 方式 B（可选）：显式指定 cudagraphs backend
# compiled_model = torch.compile(model, backend="cudagraphs")

# 方式 C（可选）：减少开销模式
# compiled_model = torch.compile(model, mode="reduce-overhead")

x = torch.randn(8, 64, 256, device=device)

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
