#pragma once
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nvrtc.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
namespace puzzles209 {
inline void check(cudaError_t code,const char* stage) {
    if (code!=cudaSuccess) throw std::runtime_error(std::string(stage)+": "+cudaGetErrorString(code));
}
inline void check(CUresult code,const char* stage) {
    if (code==CUDA_SUCCESS) return;
    const char* message=nullptr;cuGetErrorString(code,&message);
    throw std::runtime_error(std::string(stage)+": "+(message?message:"CUDA driver failure"));
}
inline void check(nvrtcResult code,const char* stage) {
    if (code!=NVRTC_SUCCESS) throw std::runtime_error(std::string(stage)+": "+nvrtcGetErrorString(code));
}
inline void cleanup(cudaError_t code) noexcept {
    if (code!=cudaSuccess) { std::fprintf(stderr,"CUDA completion/cleanup failure: %s\n",cudaGetErrorString(code));std::abort(); }
}
struct DeviceScope {
    int previous=0;
    explicit DeviceScope(int device) {check(cudaGetDevice(&previous),"get device");check(cudaSetDevice(device),"select device");}
    ~DeviceScope(){cleanup(cudaSetDevice(previous));}
};
struct Stream {
    cudaStream_t value=nullptr;int device=0;
    Stream(){check(cudaGetDevice(&device),"stream device");check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking),"create stream");}
    Stream(const Stream&)=delete;Stream& operator=(const Stream&)=delete;
    void wait()const{DeviceScope scope(device);check(cudaStreamSynchronize(value),"stream completion");}
    ~Stream(){DeviceScope scope(device);cleanup(cudaStreamSynchronize(value));cleanup(cudaStreamDestroy(value));}
};
// Buffer/Stream are the standalone experiment's resource owners. Their shutdown
// synchronizes conservatively; a service allocator needs finer event retirement.
struct Buffer {
    float* value=nullptr;std::size_t elements;int device=0;
    explicit Buffer(std::size_t count):elements(count) {
        check(cudaGetDevice(&device),"buffer device");void* memory=nullptr;
        if(count)check(cudaMalloc(&memory,count*sizeof(float)),"device allocation");
        value=static_cast<float*>(memory);
    }
    Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){if(value){DeviceScope scope(device);cleanup(cudaDeviceSynchronize());cleanup(cudaFree(value));}}
};
class Module {
    CUmodule value_=nullptr;int device_=0;
public:
    explicit Module(const std::string& file) {
        check(cudaGetDevice(&device_),"module device");check(cudaFree(nullptr),"primary context initialization");
        std::ifstream input(file);if(!input)throw std::runtime_error("cannot read CUDA source: "+file);
        std::string source((std::istreambuf_iterator<char>(input)),{});
        nvrtcProgram program=nullptr;check(nvrtcCreateProgram(&program,source.c_str(),"puzzles.cu",0,nullptr,nullptr),"NVRTC program");
        struct Owner{nvrtcProgram& p;~Owner(){nvrtcDestroyProgram(&p);}}owner{program};
        cudaDeviceProp p{};check(cudaGetDeviceProperties(&p,device_),"properties");
        std::string arch="--gpu-architecture=compute_"+std::to_string(p.major)+std::to_string(p.minor);
        const char* flags[]={"--std=c++17",arch.c_str()};
        if(nvrtcCompileProgram(program,2,flags)!=NVRTC_SUCCESS){
            std::size_t size=0;check(nvrtcGetProgramLogSize(program,&size),"compiler log size");
            std::string log(size,'\0');check(nvrtcGetProgramLog(program,log.data()),"compiler log");throw std::runtime_error(log);
        }
        std::size_t size=0;check(nvrtcGetPTXSize(program,&size),"PTX size");
        std::string ptx(size,'\0');check(nvrtcGetPTX(program,ptx.data()),"PTX");check(cuModuleLoadData(&value_,ptx.data()),"load PTX");
    }
    Module(const Module&)=delete;Module& operator=(const Module&)=delete;
    CUfunction function(const char* name)const{CUfunction f;check(cuModuleGetFunction(&f,value_,name),name);return f;}
    ~Module(){DeviceScope scope(device_);cleanup(cudaDeviceSynchronize());if(cuModuleUnload(value_)!=CUDA_SUCCESS)std::abort();}
};
}
