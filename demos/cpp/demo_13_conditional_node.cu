// demo_13_conditional_node.cu
// CUDA 12.x 条件节点（Conditional Nodes）
//
// CUDA 12.4+ 引入了 cudaGraphConditionalHandle，支持在 Graph 内部做条件分支和循环。
// 这解决了原教程 8.2 节提到的"CPU 分支在捕获时已固定"的问题。
//
// 本 demo 展示两种条件节点：
//   1. IF 条件节点：根据 GPU 上的值决定是否执行某个子图
//   2. WHILE 循环节点：在 GPU 上循环直到条件不满足
//
// 编译（需要 CUDA 12.4+）：
//   nvcc -arch=sm_90 -o demo13 demo_13_conditional_node.cu
//
// 注意：如果你的 CUDA 版本 < 12.4，本代码无法编译。
//       但原理和 API 结构值得学习。

#include <cuda_runtime.h>
#include <stdio.h>

// ============================================
// 辅助 kernel
// ============================================

// 设置条件变量（在 GPU 上）
__global__ void set_condition(cudaGraphConditionalHandle handle, float *data, float threshold) {
    // 如果 data[0] > threshold，则条件为 true（1）
    float val = data[0];
    if (val > threshold) {
        cudaGraphSetConditional(handle, 1);  // 执行条件体
    } else {
        cudaGraphSetConditional(handle, 0);  // 跳过条件体
    }
}

// 简单计算 kernel
__global__ void multiply(float *data, float factor, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] *= factor;
    }
}

__global__ void add_value(float *data, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] += val;
    }
}

// 循环条件检查：data[0] > 0 则继续循环
__global__ void check_loop_condition(cudaGraphConditionalHandle handle, float *data) {
    if (data[0] > 0.0f) {
        cudaGraphSetConditional(handle, 1);  // 继续循环
    } else {
        cudaGraphSetConditional(handle, 0);  // 退出循环
    }
}

// 每次循环减少 data[0]
__global__ void decrement(float *data, float amount) {
    if (threadIdx.x == 0) {
        data[0] -= amount;
    }
}

// ============================================
// Demo 1: IF 条件节点
// ============================================
void demo_if_node() {
    printf("=== Demo 1: IF Conditional Node ===\n");
    printf("根据 GPU 上的值决定是否执行某个分支\n\n");

    const int N = 1024;
    float *d_data;
    cudaMalloc(&d_data, N * sizeof(float));

    // --- 手动构建包含条件节点的 Graph ---
    cudaGraph_t graph;
    cudaGraphCreate(&graph, 0);

    // 1. 创建条件 handle
    cudaGraphConditionalHandle if_handle;
    cudaGraphConditionalHandleCreate(&if_handle, graph, 1, cudaGraphCondAssignDefault);
    // defaultLaunchValue=1 表示默认执行条件体

    // 2. 创建条件检查节点（set_condition kernel）
    cudaGraphNode_t check_node;
    float threshold = 5.0f;
    void *check_args[] = {(void*)&if_handle, (void*)&d_data, (void*)&threshold};
    cudaKernelNodeParams check_params = {};
    check_params.func = (void*)set_condition;
    check_params.gridDim = dim3(1);
    check_params.blockDim = dim3(1);
    check_params.kernelParams = check_args;
    cudaGraphAddKernelNode(&check_node, graph, NULL, 0, &check_params);

    // 3. 创建条件节点（IF body）
    cudaGraphNode_t if_node;
    cudaGraphNodeParams cond_params = {};
    cond_params.type = cudaGraphNodeTypeConditional;
    cond_params.conditional.handle = if_handle;
    cond_params.conditional.type = cudaGraphCondTypeIf;
    cond_params.conditional.size = 1;
    // IF body 是一个子图
    cudaGraph_t if_body;
    cond_params.conditional.phGraph_out = &if_body;  // 输出：body 子图
    cond_params.conditional.ctx = NULL;

    cudaGraphAddNode(&if_node, graph, &check_node, 1, &cond_params);

    // 4. 在 IF body 子图中添加操作
    float factor = 10.0f;
    void *mul_args[] = {(void*)&d_data, (void*)&factor, (void*)&N};
    cudaKernelNodeParams mul_params = {};
    mul_params.func = (void*)multiply;
    mul_params.gridDim = dim3((N+255)/256);
    mul_params.blockDim = dim3(256);
    mul_params.kernelParams = mul_args;
    cudaGraphNode_t body_node;
    cudaGraphAddKernelNode(&body_node, if_body, NULL, 0, &mul_params);

    // 5. 实例化并执行
    cudaGraphExec_t exec;
    cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // 测试 1: data[0] = 10.0 > threshold(5.0) → 条件成立，执行 multiply
    float init_val = 10.0f;
    cudaMemset(d_data, 0, N * sizeof(float));
    cudaMemcpy(d_data, &init_val, sizeof(float), cudaMemcpyHostToDevice);

    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);

    float result;
    cudaMemcpy(&result, d_data, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Test 1: data[0]=10.0 > threshold=5.0 → multiply by 10\n");
    printf("  result = %.1f (expected 100.0)\n", result);

    // 测试 2: data[0] = 2.0 < threshold(5.0) → 条件不成立，跳过 multiply
    init_val = 2.0f;
    cudaMemcpy(d_data, &init_val, sizeof(float), cudaMemcpyHostToDevice);

    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);

    cudaMemcpy(&result, d_data, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Test 2: data[0]=2.0 < threshold=5.0 → skip multiply\n");
    printf("  result = %.1f (expected 2.0)\n", result);

    // 清理
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_data);
}

// ============================================
// Demo 2: WHILE 循环节点
// ============================================
void demo_while_node() {
    printf("\n=== Demo 2: WHILE Loop Node ===\n");
    printf("在 Graph 内部实现 GPU-side 循环\n\n");

    float *d_data;
    cudaMalloc(&d_data, sizeof(float));

    cudaGraph_t graph;
    cudaGraphCreate(&graph, 0);

    // 1. 创建循环条件 handle
    cudaGraphConditionalHandle while_handle;
    cudaGraphConditionalHandleCreate(&while_handle, graph, 1, cudaGraphCondAssignDefault);

    // 2. 创建 WHILE 条件节点
    cudaGraphNode_t while_node;
    cudaGraphNodeParams while_params = {};
    while_params.type = cudaGraphNodeTypeConditional;
    while_params.conditional.handle = while_handle;
    while_params.conditional.type = cudaGraphCondTypeWhile;
    while_params.conditional.size = 1;
    cudaGraph_t while_body;
    while_params.conditional.phGraph_out = &while_body;
    while_params.conditional.ctx = NULL;

    cudaGraphAddNode(&while_node, graph, NULL, 0, &while_params);

    // 3. 在循环体中添加操作

    // 3a. 减少 data[0]
    float amount = 1.0f;
    void *dec_args[] = {(void*)&d_data, (void*)&amount};
    cudaKernelNodeParams dec_params = {};
    dec_params.func = (void*)decrement;
    dec_params.gridDim = dim3(1);
    dec_params.blockDim = dim3(1);
    dec_params.kernelParams = dec_args;
    cudaGraphNode_t dec_node;
    cudaGraphAddKernelNode(&dec_node, while_body, NULL, 0, &dec_params);

    // 3b. 检查循环条件（data[0] > 0 则继续）
    void *check_args[] = {(void*)&while_handle, (void*)&d_data};
    cudaKernelNodeParams check_params = {};
    check_params.func = (void*)check_loop_condition;
    check_params.gridDim = dim3(1);
    check_params.blockDim = dim3(1);
    check_params.kernelParams = check_args;
    cudaGraphNode_t check_node;
    cudaGraphAddKernelNode(&check_node, while_body, &dec_node, 1, &check_params);

    // 4. 实例化并执行
    cudaGraphExec_t exec;
    cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // 设置 data[0] = 5.0，循环应该执行 5 次（5→4→3→2→1→0，然后退出）
    float init_val = 5.0f;
    cudaMemcpy(d_data, &init_val, sizeof(float), cudaMemcpyHostToDevice);

    printf("Initial data[0] = %.1f\n", init_val);
    printf("Loop body: data[0] -= 1.0, continue while data[0] > 0\n");

    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);

    float result;
    cudaMemcpy(&result, d_data, sizeof(float), cudaMemcpyDeviceToHost);
    printf("Final data[0] = %.1f (expected 0.0 after 5 iterations)\n", result);

    // 清理
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_data);
}

// ============================================
// Main
// ============================================
int main() {
    printf("CUDA Conditional Graph Nodes Demo\n");
    printf("Requires CUDA 12.4+ and compute capability >= 9.0\n\n");

    int cuda_version;
    cudaRuntimeGetVersion(&cuda_version);
    printf("CUDA Runtime Version: %d.%d\n\n", cuda_version / 1000, (cuda_version % 1000) / 10);

    if (cuda_version < 12040) {
        printf("WARNING: CUDA 12.4+ required for conditional nodes.\n");
        printf("Your version: %d.%d\n", cuda_version / 1000, (cuda_version % 1000) / 10);
        printf("Showing code structure for educational purposes.\n\n");

        printf("=== Conditional Node API Summary ===\n\n");

        printf("IF node:\n");
        printf("  1. cudaGraphConditionalHandleCreate(&handle, graph, default, flags)\n");
        printf("  2. Add a kernel that calls cudaGraphSetConditional(handle, 0|1)\n");
        printf("  3. cudaGraphNodeParams.conditional.type = cudaGraphCondTypeIf\n");
        printf("  4. The body subgraph runs only when condition == 1\n\n");

        printf("WHILE node:\n");
        printf("  1. cudaGraphConditionalHandleCreate(&handle, graph, default, flags)\n");
        printf("  2. cudaGraphNodeParams.conditional.type = cudaGraphCondTypeWhile\n");
        printf("  3. Body must include a kernel that updates the condition\n");
        printf("  4. Loop continues as long as condition == 1\n\n");

        printf("Key benefit:\n");
        printf("  Branching and looping happen entirely on GPU,\n");
        printf("  no CPU round-trip needed to evaluate conditions!\n");
        return 0;
    }

    demo_if_node();
    demo_while_node();

    printf("\nAll demos completed!\n");
    return 0;
}
