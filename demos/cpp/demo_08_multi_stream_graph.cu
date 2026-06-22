// demo_08_multi_stream_graph.cu
// 多流 CUDA Graph：展示如何在 Graph 中利用多个流实现 kernel 并行执行
//
// 场景：模型有两个独立分支（如双塔模型），分支间无依赖，可以并行执行。
// CUDA Graph 的 DAG 结构天然支持这种并行性。
//
// 编译：nvcc -o demo08 demo_08_multi_stream_graph.cu

#include <cuda_runtime.h>
#include <stdio.h>
#include <chrono>

__global__ void heavy_compute(float *out, const float *in, int n, float factor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float val = in[i];
        // 模拟较重的计算
        for (int j = 0; j < 100; j++) {
            val = val * factor + 0.001f;
        }
        out[i] = val;
    }
}

__global__ void merge_results(float *out, const float *a, const float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

int main() {
    const int N = 1 << 20;
    const int REPS = 100;
    size_t bytes = N * sizeof(float);

    // 分配设备内存
    float *d_input, *d_branch_a, *d_branch_b, *d_output;
    cudaMalloc(&d_input,    bytes);
    cudaMalloc(&d_branch_a, bytes);
    cudaMalloc(&d_branch_b, bytes);
    cudaMalloc(&d_output,   bytes);

    // 初始化
    cudaMemset(d_input, 1, bytes);

    dim3 block(256);
    dim3 grid((N + 255) / 256);

    // ============================================
    // 方案 1：串行执行（基线）
    // ============================================
    cudaStream_t stream_serial;
    cudaStreamCreate(&stream_serial);

    // warmup
    heavy_compute<<<grid, block, 0, stream_serial>>>(d_branch_a, d_input, N, 1.001f);
    heavy_compute<<<grid, block, 0, stream_serial>>>(d_branch_b, d_input, N, 0.999f);
    merge_results<<<grid, block, 0, stream_serial>>>(d_output, d_branch_a, d_branch_b, N);
    cudaStreamSynchronize(stream_serial);

    // 计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start, stream_serial);
    for (int i = 0; i < REPS; i++) {
        heavy_compute<<<grid, block, 0, stream_serial>>>(d_branch_a, d_input, N, 1.001f);
        heavy_compute<<<grid, block, 0, stream_serial>>>(d_branch_b, d_input, N, 0.999f);
        merge_results<<<grid, block, 0, stream_serial>>>(d_output, d_branch_a, d_branch_b, N);
    }
    cudaEventRecord(stop, stream_serial);
    cudaEventSynchronize(stop);
    float ms_serial;
    cudaEventElapsedTime(&ms_serial, start, stop);

    // ============================================
    // 方案 2：多流 CUDA Graph（分支并行）
    // ============================================
    // 创建三个流：主流 + 两个分支流
    cudaStream_t stream_main, stream_a, stream_b;
    cudaStreamCreate(&stream_main);
    cudaStreamCreate(&stream_a);
    cudaStreamCreate(&stream_b);

    // 用于流间同步的 event
    cudaEvent_t fork_event, join_a, join_b;
    cudaEventCreate(&fork_event);
    cudaEventCreate(&join_a);
    cudaEventCreate(&join_b);

    // warmup
    heavy_compute<<<grid, block, 0, stream_a>>>(d_branch_a, d_input, N, 1.001f);
    heavy_compute<<<grid, block, 0, stream_b>>>(d_branch_b, d_input, N, 0.999f);
    cudaStreamSynchronize(stream_a);
    cudaStreamSynchronize(stream_b);
    merge_results<<<grid, block, 0, stream_main>>>(d_output, d_branch_a, d_branch_b, N);
    cudaStreamSynchronize(stream_main);

    // ---- 开始捕获多流 Graph ----
    cudaGraph_t graph;
    cudaStreamBeginCapture(stream_main, cudaStreamCaptureModeGlobal);

    // 主流 → 发出 fork event
    cudaEventRecord(fork_event, stream_main);

    // 分支 A：等待 fork → 执行 → 通知完成
    cudaStreamWaitEvent(stream_a, fork_event, 0);
    heavy_compute<<<grid, block, 0, stream_a>>>(d_branch_a, d_input, N, 1.001f);
    cudaEventRecord(join_a, stream_a);

    // 分支 B：等待 fork → 执行 → 通知完成
    cudaStreamWaitEvent(stream_b, fork_event, 0);
    heavy_compute<<<grid, block, 0, stream_b>>>(d_branch_b, d_input, N, 0.999f);
    cudaEventRecord(join_b, stream_b);

    // 主流等待两个分支完成 → 合并
    cudaStreamWaitEvent(stream_main, join_a, 0);
    cudaStreamWaitEvent(stream_main, join_b, 0);
    merge_results<<<grid, block, 0, stream_main>>>(d_output, d_branch_a, d_branch_b, N);

    cudaStreamEndCapture(stream_main, &graph);

    // 打印 graph 节点数
    size_t num_nodes;
    cudaGraphGetNodes(graph, NULL, &num_nodes);
    printf("Graph contains %zu nodes\n", (size_t)num_nodes);

    // 实例化并执行
    cudaGraphExec_t exec;
    cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);

    // warmup graph
    cudaGraphLaunch(exec, stream_main);
    cudaStreamSynchronize(stream_main);

    cudaEventRecord(start, stream_main);
    for (int i = 0; i < REPS; i++) {
        cudaGraphLaunch(exec, stream_main);
    }
    cudaEventRecord(stop, stream_main);
    cudaEventSynchronize(stop);
    float ms_graph;
    cudaEventElapsedTime(&ms_graph, start, stop);

    // ============================================
    // 结果
    // ============================================
    printf("\n--- Multi-Stream CUDA Graph Benchmark (%d reps) ---\n", REPS);
    printf("Serial execution:      %.3f ms total (%.3f ms/iter)\n", ms_serial, ms_serial / REPS);
    printf("Multi-stream Graph:    %.3f ms total (%.3f ms/iter)\n", ms_graph, ms_graph / REPS);
    printf("Speedup:               %.2fx\n", ms_serial / ms_graph);

    printf("\n--- 原理说明 ---\n");
    printf("Graph 的 DAG 结构:\n");
    printf("  [fork] ──→ [branch_a: heavy_compute] ──→ [join]\n");
    printf("         └─→ [branch_b: heavy_compute] ──→ [join] → [merge]\n");
    printf("两个 branch 在 GPU 上可以并行执行，总耗时 ≈ max(A, B) 而非 A + B\n");

    // 清理
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaEventDestroy(fork_event);
    cudaEventDestroy(join_a);
    cudaEventDestroy(join_b);
    cudaStreamDestroy(stream_serial);
    cudaStreamDestroy(stream_main);
    cudaStreamDestroy(stream_a);
    cudaStreamDestroy(stream_b);
    cudaFree(d_input);
    cudaFree(d_branch_a);
    cudaFree(d_branch_b);
    cudaFree(d_output);

    return 0;
}
