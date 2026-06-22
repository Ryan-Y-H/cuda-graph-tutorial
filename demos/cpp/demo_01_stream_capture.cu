// demo_01_stream_capture.cu
// Stream Capture 方式录制 CUDA Graph（最常用的方式）
//
// 步骤：
//   1. 创建流 → 2. BeginCapture → 3. 调用 kernel（只录制不执行）
//   → 4. EndCapture → 5. Instantiate → 6. 反复 Launch
//
// 编译: nvcc -o demo01 demo_01_stream_capture.cu
// 运行: ./demo01

#include <cuda_runtime.h>
#include <stdio.h>

// 简单内核：y = a * x + b
__global__ void saxpy(int n, float a, float *x, float *y, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + b;
}

int main() {
    const int N = 1 << 20;  // 1M 元素
    const int REPS = 1000;  // 回放次数

    float *d_x, *d_y;
    cudaMalloc(&d_x, N * sizeof(float));
    cudaMalloc(&d_y, N * sizeof(float));

    // 初始化输入
    cudaMemset(d_x, 0, N * sizeof(float));

    // ---- Step 1: 创建专用流 ----
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // ---- Step 2: 预热（warm-up），避免第一次有额外初始化开销 ----
    saxpy<<<(N+255)/256, 256, 0, stream>>>(N, 2.0f, d_x, d_y, 1.0f);
    cudaStreamSynchronize(stream);

    // ---- Step 3: 开始捕获 ----
    cudaGraph_t graph;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

    // 在捕获期间"调用"kernel（实际没有执行，只是录制）
    saxpy<<<(N+255)/256, 256, 0, stream>>>(N, 2.0f, d_x, d_y, 1.0f);
    saxpy<<<(N+255)/256, 256, 0, stream>>>(N, 0.5f, d_y, d_x, 0.0f);

    // ---- Step 4: 结束捕获 ----
    cudaStreamEndCapture(stream, &graph);

    // ---- Step 5: 实例化（编译）为可执行图 ----
    cudaGraphExec_t graphExec;
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

    // ---- Step 6: 反复执行 ----
    for (int i = 0; i < REPS; i++) {
        cudaGraphLaunch(graphExec, stream);
    }
    cudaStreamSynchronize(stream);
    printf("CUDA Graph executed %d times successfully!\n", REPS);

    // 清理
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}
