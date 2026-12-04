#include "operations.hpp"
#include <iostream>
#include <vector>
using namespace attention222;
int main(int argc,char** argv){
    if(argc!=2)return 2;
    Kernels k(argv[1]);Stream stream;Shape s{1,2,17,64,1,.5f};int count=s.b*s.h*s.n*s.d;
    // Host vectors supply fixtures only; Q/K/V, tile state and output live on GPU.
    std::vector<float> host(count,1),result(count);
    Buffer input(count),q((count+1)/2),key((count+1)/2),v((count+1)/2),o((count+1)/2),raw(count),lse(s.b*s.h*s.n);
    check(cudaMemcpyAsync(input.value,host.data(),count*4,cudaMemcpyHostToDevice,stream.value),"upload");
    for(void* p:{static_cast<void*>(q.value),static_cast<void*>(key.value),static_cast<void*>(v.value)})convert(k.encode,input.value,p,count,0,stream.value);
    forward(k,q.value,key.value,v.value,o.value,raw.value,lse.value,s,false,stream.value);
    check(cudaMemcpyAsync(result.data(),raw.value,count*4,cudaMemcpyDeviceToHost,stream.value),"read output");
    stream.wait(); // Downloads and all storage users finish before any owner frees memory.
    std::cout<<"two-head causal N17 D64; O[0]="<<result.front()<<" O[last]="<<result.back()<<" (expected 1,1)\n";
}
