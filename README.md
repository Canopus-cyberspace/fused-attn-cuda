# Fused Attention CUDA

在 GPU 上用分块、片上归一化和 FP16 MMA 实现多头因果 Attention，包含独立结果对照、反向梯度、E5M2 前向路径和偏移误差复测。

## Kernel 如何工作

- **前向。**每个线程块处理 16 个 query，两个 warp 各做一块 8 列的 QK MMA。循环载入 K/V tile，保留行最大值、分母和输出分子。更新行最大值时，已累积的分母和分子同步换到新的指数基准。最终仅写出归一化输出和 LSE，避免存储完整概率矩阵。
- **共享内存。**同一个 kernel 模板按 64、128、256 三档宽度实例化。主机用满足 head dimension 的最小档，减少短 head 的静态共享内存占用。测试通过 CUDA Driver API 读取每一档的字节数。
- **反向与精度。**反向用前向 LSE 重算概率，分别聚合 dQ 和 dK/dV。对 K 的公共偏移做中心化，降低重算中对梯度无贡献的大数差。E5M2 路径对数据编码和解码，用 FP16 MMA 完成乘加。

实现见 [kernel](labs/fused_attention_precision_cuda/kernels.cu)、[主机发射接口](labs/fused_attention_precision_cuda/operations.hpp) 和 [高精度对照](labs/fused_attention_precision_cuda/witness.cpp)。

## 构建和测试

用 Linux 或 WSL、CUDA Toolkit（含 NVRTC）、CMake 和 GCC 构建。实测设备为 RTX 4060 Laptop GPU（SM89），全套测试包含 E5M2 编解码。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/attention-demo "$PWD/labs/fused_attention_precision_cuda/kernels.cu"
./build/attention-witness "$PWD/labs/fused_attention_precision_cuda/kernels.cu" bounded
```

在 RTX 4060 Laptop GPU 和 NVRTC 12.4 上，FP16、E5M2 两条路径的静态共享内存测量值相同。

| head dimension | 每个线程块共享内存 |
| --- | ---: |
| 16–64 | 11,968 B |
| 80–128 | 22,208 B |
| 144–256 | 42,688 B |

旧版对所有尺寸均分配 42,688 B。D=64 的资源占用下降约 72%，该数据是共享内存分配量。64 组常规回归和 504 组独立高精度对照均通过。

参考 Triton 的 Fused Attention 教程，版本 75b16128。设备核使用 CUDA C++ 独立实现。
