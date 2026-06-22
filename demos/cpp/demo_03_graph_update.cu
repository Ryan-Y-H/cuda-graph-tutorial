// demo_03_graph_update.cu
// 动态更新 Graph 节点参数而不重建图
//
// 编译: nvcc -o demo03 demo_03_graph_update.cu
// 运行: ./demo03

#include <cuda_runtime.h>
#include <stdio.h>

__global__ void add_scalar(float *arr, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arr[i] += val;
}

int main() {
    const int N = 1024;
    float *d_arr;
    cudaMalloc(&d_arr, N * sizeof(float));
    cudaMemset(d_arr, 0, N * sizeof(float));

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    float val = 1.0f;
    void *args[] = {(void*)&d_arr, (void*)&val, (void*)&N};

    // 录制图
    cudaGraph_t graph;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    add_scalar<<<(N+255)/256, 256, 0, stream>>>(d_arr, val, N);
    cudaStreamEndCapture(stream, &graph);

    // 获取节点列表
    size_t num_nodes;
    cudaGraphGetNodes(graph, NULL, &num_nodes);
    cudaGraphNode_t *nodes = new cudaGraphNode_t[num_nodes];
    cudaGraphGetNodes(graph, nodes, &num_nodes);

    cudaGraphExec_t exec;
    cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);

    // 第一次 launch（val=1.0）
    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);

    // 更新参数 val=5.0，不重建图
    val = 5.0f;
    cudaKernelNodeParams new_params = {};
    cudaGraphKernelNodeGetParams(nodes[0], &new_params);
    new_params.kernelParams[1] = (void*)&val;  // 修改第二个参数
    cudaGraphExecKernelNodeSetParams(exec, nodes[0], &new_params);

    // 第二次 launch（val=5.0）
    cudaGraphLaunch(exec, stream);
    cudaStreamSynchronize(stream);

    float result;
    cudaMemcpy(&result, d_arr, sizeof(float), cudaMemcpyDeviceToHost);
    printf("result[0] = %f (expected 6.0 = 1.0 + 5.0)\n", result);

    delete[] nodes;
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_arr);
    return 0;
}
