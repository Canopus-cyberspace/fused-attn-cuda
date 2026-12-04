# Fused Attention CUDA

在 GPU 上用分块、片上归一化和 FP16 MMA 实现多头因果 Attention，包含独立结果对照、反向梯度、E5M2 前向路径和偏移误差复测。

## 构建和测试

使用 Linux 或 WSL、支持 CUDA 的 NVIDIA GPU 和驱动、CUDA Toolkit（含 NVRTC）、CMake 和 GCC。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/attention-demo "$PWD/labs/fused_attention_precision_cuda/kernels.cu"
```

参考 Triton 的 Fused Attention 教程，版本 75b16128。设备核使用 CUDA C++ 独立实现。
