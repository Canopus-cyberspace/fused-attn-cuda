#pragma once
#include "../puzzles_cuda/runtime.hpp"
namespace attention222 {
using puzzles209::check;using puzzles209::Module;using puzzles209::Buffer;using puzzles209::Stream;
struct Shape {int b,h,n,d,causal;float scale;};
struct ForwardKernels {
    CUfunction width64, width128, width256;

    CUfunction for_head_dimension(int dimension) const {
        if (dimension <= 0 || dimension > 256 || dimension % 16 != 0) {
            throw std::invalid_argument("head dimension must be a multiple of 16 in [16, 256]");
        }
        if (dimension <= 64) return width64;
        if (dimension <= 128) return width128;
        return width256;
    }
};

struct Kernels {
    Module module;
    CUfunction encode,decode;
    ForwardKernels half, e5;
    CUfunction material_half,material_e5,delta,dq,dkv;
    explicit Kernels(const std::string& path):module(path),encode(module.function("encode")),decode(module.function("decode")),
        half{module.function("fused_half_64"), module.function("fused_half_128"), module.function("fused_half")},
        e5{module.function("fused_e5_64"), module.function("fused_e5_128"), module.function("fused_e5")},
        material_half(module.function("material_half")),
        material_e5(module.function("material_e5")),delta(module.function("delta_recompute")),dq(module.function("backward_q")),dkv(module.function("backward_kv")){}
};
inline void launch(CUfunction f,int gx,int gy,int threads,void** args,cudaStream_t stream){
    check(cuLaunchKernel(f,gx,gy,1,threads,1,1,0,stream,args,nullptr),"attention launch");
}
inline void convert(CUfunction f,const void* x,void* y,int count,int fp8,cudaStream_t stream){
    void* args[]={&x,&y,&count,&fp8};launch(f,(count+127)/128,1,128,args,stream);
}
inline void forward(const Kernels& k,const void* q,const void* key,const void* v,void* o,float* raw,float* lse,Shape s,bool fp8,cudaStream_t stream){
    CUfunction kernel = (fp8 ? k.e5 : k.half).for_head_dimension(s.d);
    void* args[]={&q,&key,&v,&o,&raw,&lse,&s};
    launch(kernel,(s.n+15)/16,s.b*s.h,64,args,stream);
}
inline void baseline(const Kernels& k,const void* q,const void* key,const void* v,double* p,float* o,float* lse,Shape s,bool fp8,cudaStream_t stream){
    void* args[]={&q,&key,&v,&p,&o,&lse,&s};launch(fp8?k.material_e5:k.material_half,s.n,s.b*s.h,32,args,stream);
}
inline void backward(const Kernels& k,const void* q,const void* key,const void* v,const void* grad,
        const float* lse,float* delta,float* dq,float* dk,float* dv,Shape s,cudaStream_t stream){
    void* a[]={&q,&key,&v,&grad,&lse,&delta,&s};launch(k.delta,s.n,s.b*s.h,32,a,stream);
    void* b[]={&q,&key,&v,&grad,&lse,&delta,&dq,&s};launch(k.dq,s.n,s.b*s.h,32,b,stream);
    void* c[]={&q,&key,&v,&grad,&lse,&delta,&dk,&dv,&s};launch(k.dkv,s.n,s.b*s.h,32,c,stream);
}
}
