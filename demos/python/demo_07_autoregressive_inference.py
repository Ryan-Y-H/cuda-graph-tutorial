# demo_07_autoregressive_inference.py
"""
模拟 LLM decode 阶段的 CUDA Graph 加速

场景：
- 每步输入一个 token（seq_len=1）
- KV cache 静态分配，不重新 malloc
- 是 CUDA Graph 的完美场景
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

# 捕获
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
