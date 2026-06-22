# CUDA Graph Demos — C++ 编译
#
# 用法:
#   make all        编译全部
#   make demo01     编译单个
#   make clean      清理
#
# 需要: nvcc (CUDA Toolkit)
# Demo 13 需要 CUDA 12.4+ 和 sm_90+，默认跳过，用 make demo13 单独编译

NVCC      := nvcc
NVCCFLAGS := -O2

# 自动检测 GPU 架构（如果 nvidia-smi 可用）
GPU_ARCH := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
ifdef GPU_ARCH
  NVCCFLAGS += -arch=sm_$(GPU_ARCH)
endif

TARGETS := demo01 demo02 demo03 demo08

.PHONY: all clean demo13

all: $(TARGETS)
	@echo ""
	@echo "Built: $(TARGETS)"
	@echo "Note: demo13 requires CUDA 12.4+ and sm_90+, build with: make demo13"

demo01: demo_01_stream_capture.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

demo02: demo_02_manual_build.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

demo03: demo_03_graph_update.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

demo08: demo_08_multi_stream_graph.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

demo13: demo_13_conditional_node.cu
	$(NVCC) -O2 -arch=sm_90 -o $@ $<

clean:
	rm -f demo01 demo02 demo03 demo08 demo13
