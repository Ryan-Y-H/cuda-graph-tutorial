# demo_09_training_cuda_graph.py
"""
CUDA Graph 在训练中的应用

原教程主要讲推理场景，但 CUDA Graph 同样可以加速训练。
核心区别：训练时需要捕获 forward + backward + optimizer.step 三个阶段。

注意事项：
1. 训练的 graph 比推理更大（包含反向传播的所有 kernel）
2. loss.backward() 也必须在捕获期间执行
3. optimizer.step() 可以一起捕获
4. gradient 累积场景需要特殊处理
"""

import torch
import torch.nn as nn
import time

device = "cuda"

# ==============================
# 模型定义
# ==============================
class SimpleClassifier(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=1024, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)

model = SimpleClassifier().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

batch_size = 64
input_dim = 512
num_classes = 10

# ==============================
# 方案 1: 普通训练循环（基线）
# ==============================
def train_eager(model, optimizer, loss_fn, num_steps=500):
    model.train()
    for step in range(num_steps):
        x = torch.randn(batch_size, input_dim, device=device)
        y = torch.randint(0, num_classes, (batch_size,), device=device)

        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

# ==============================
# 方案 2: CUDA Graph 加速训练
# ==============================

# Step 1: 创建静态缓冲区
# 关键：所有参与 graph 的 tensor 地址必须在捕获和回放时保持不变
static_x = torch.randn(batch_size, input_dim, device=device)
static_y = torch.randint(0, num_classes, (batch_size,), device=device)

# Step 2: Warmup（非常重要！）
# 训练比推理有更多需要初始化的状态：
# - cuDNN autotuner 选择最优算法
# - cuBLAS workspace 分配
# - Adam optimizer 的 state（exp_avg, exp_avg_sq）初始化
print("=== Warmup phase ===")
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(11):  # 训练场景建议 warmup 更多次
        optimizer.zero_grad(set_to_none=True)
        logits = model(static_x)
        loss = loss_fn(logits, static_y)
        loss.backward()
        optimizer.step()
torch.cuda.current_stream().wait_stream(s)

# Step 3: 捕获完整的训练步骤
# 包含：zero_grad + forward + loss + backward + optimizer.step
print("=== Capturing training graph ===")
graph = torch.cuda.CUDAGraph()

# 捕获前先 zero_grad
optimizer.zero_grad(set_to_none=True)

with torch.cuda.graph(graph):
    # 注意：整个训练步都在捕获范围内
    static_logits = model(static_x)
    static_loss = loss_fn(static_logits, static_y)
    static_loss.backward()
    optimizer.step()

print(f"Graph captured! Loss tensor shape: {static_loss.shape}")

# Step 4: 使用 Graph 训练
def train_graph(graph, static_x, static_y, num_steps=500):
    for step in range(num_steps):
        # 每步生成新数据，拷贝到静态缓冲区
        new_x = torch.randn(batch_size, input_dim, device=device)
        new_y = torch.randint(0, num_classes, (batch_size,), device=device)
        static_x.copy_(new_x)
        static_y.copy_(new_y)

        # replay 执行完整的 zero_grad + forward + backward + step
        graph.replay()

# ==============================
# 性能对比
# ==============================
STEPS = 500

# 重新初始化模型确保公平对比
model_eager = SimpleClassifier().to(device)
opt_eager = torch.optim.Adam(model_eager.parameters(), lr=1e-3)

print(f"\n=== Benchmarking ({STEPS} steps) ===")

# Eager
torch.cuda.synchronize()
t0 = time.perf_counter()
train_eager(model_eager, opt_eager, loss_fn, STEPS)
torch.cuda.synchronize()
t_eager = (time.perf_counter() - t0) * 1000

# Graph
torch.cuda.synchronize()
t0 = time.perf_counter()
train_graph(graph, static_x, static_y, STEPS)
torch.cuda.synchronize()
t_graph = (time.perf_counter() - t0) * 1000

print(f"\n--- Training Performance ({batch_size}x{input_dim} classifier, {STEPS} steps) ---")
print(f"Eager training:  {t_eager:.1f} ms total ({t_eager/STEPS:.3f} ms/step)")
print(f"Graph training:  {t_graph:.1f} ms total ({t_graph/STEPS:.3f} ms/step)")
print(f"Speedup:         {t_eager/t_graph:.2f}x")

# 验证 loss 在下降（Graph 训练确实在更新参数）
print("\n=== Verifying graph training actually learns ===")
static_x_fixed = torch.randn(batch_size, input_dim, device=device)
static_y_fixed = torch.randint(0, num_classes, (batch_size,), device=device)

# 训练前的 loss
with torch.no_grad():
    loss_before = loss_fn(model(static_x_fixed), static_y_fixed).item()

# 用 graph 训练 200 步（固定相同数据以便观察 loss 下降）
static_x.copy_(static_x_fixed)
static_y.copy_(static_y_fixed)
for _ in range(200):
    graph.replay()

with torch.no_grad():
    loss_after = loss_fn(model(static_x_fixed), static_y_fixed).item()

print(f"Loss before training: {loss_before:.4f}")
print(f"Loss after 200 steps: {loss_after:.4f}")
print(f"Loss decreased: {loss_before > loss_after}")

# ==============================
# 附加：梯度累积 + CUDA Graph
# ==============================
print("\n=== Gradient Accumulation with CUDA Graph ===")
"""
梯度累积的关键：
- 需要两个不同的 graph：一个只做 forward+backward（累积），一个做 forward+backward+step（更新）
- 或者：只捕获 forward+backward，optimizer.step 在 graph 外面做

推荐方案：分离 graph

graph_accum: forward + backward (不含 optimizer.step)
graph_step:  forward + backward + optimizer.step + zero_grad
"""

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

# Graph A：只做 forward + backward（梯度会自动累积）
graph_accum = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph_accum):
    logits_ga = model_ga(static_x_ga)
    loss_ga = loss_fn(logits_ga, static_y_ga) / accum_steps
    loss_ga.backward()

# Graph B：forward + backward + optimizer step + zero_grad
graph_step = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph_step):
    logits_gs = model_ga(static_x_ga)
    loss_gs = loss_fn(logits_gs, static_y_ga) / accum_steps
    loss_gs.backward()
    opt_ga.step()
    opt_ga.zero_grad(set_to_none=True)

# 使用：每 accum_steps 步执行一次 step
total_steps = 100
for i in range(total_steps):
    new_x = torch.randn(batch_size, input_dim, device=device)
    new_y = torch.randint(0, num_classes, (batch_size,), device=device)
    static_x_ga.copy_(new_x)
    static_y_ga.copy_(new_y)

    if (i + 1) % accum_steps == 0:
        graph_step.replay()    # 最后一个 micro-step：backward + step + zero_grad
    else:
        graph_accum.replay()   # 中间 micro-step：只 backward

torch.cuda.synchronize()
print(f"Gradient accumulation training completed ({total_steps} micro-steps, "
      f"accum={accum_steps}, effective {total_steps//accum_steps} optimizer steps)")
print("Done!")
