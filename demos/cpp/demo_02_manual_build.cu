// demo_02_manual_build.cu
// 手动构建 CUDA Graph：用 API 逐个添加节点，精确控制依赖关系
//
// 编译: nvcc -o demo02 demo_02_manual_build.cu
// 运行: ./demo02

#include <cuda_runtime.h>
#include <stdio.h>

__global__ void fill(float *arr, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arr[i] = val;
}

__global__ void scale(float *arr, float factor, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arr[i] *= factor;
}

int main() {
    const int N = 1024;
    float *d_arr;
    cudaMalloc(&d_arr, N * sizeof(float));

    // ---- 手动创建 Graph ----
    cudaGraph_t graph;
    cudaGraphCreate(&graph, 0);

    // 配置 kernel 节点参数
    cudaKernelNodeParams fill_params = {};
    void *fill_args[] = {(void*)&d_arr, (void*)&(float){1.0f}, (void*)&N};
    fill_params.func = (void*)fill;
    fill_params.gridDim  = dim3((N+255)/256);
    fill_params.blockDim = dim3(256);
    fill_params.kernelParams = fill_args;

    cudaKernelNodeParams scale_params = {};
    void *scale_args[] = {(void*)&d_arr, (void*)&(float){2.0f}, (void*)&N};
    scale_params.func = (void*)scale;
    scale_params.gridDim  = dim3((N+255)/256);
    scale_params.blockDim = dim3(256);
    scale_params.kernelParams = scale_args;

    // 添加节点：fill → scale（scale 依赖 fill）
    cudaGraphNode_t fill_node, scale_node;
    cudaGraphAddKernelNode(&fill_node, graph, NULL, 0, &fill_params);
    cudaGraphAddKernelNode(&scale_node, graph, &fill_node, 1, &scale_params);

    // 实例化并执行
    cudaGraphExec_t exec;
    cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);

    // 验证结果
    float result[4];
    cudaMemcpy(result, d_arr, 4*sizeof(float), cudaMemcpyDeviceToHost);
    printf("result[0] = %f (expected 2.0)\n", result[0]);

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_arr);
    return 0;
}
