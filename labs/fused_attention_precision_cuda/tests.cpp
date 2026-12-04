#include "operations.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>
using namespace attention222;
using Vec=std::vector<float>;using LD=long double;
static long long launches=0,values=0,guards=0,readonly_bytes=0,predicates=0;
static double worst_o=0,worst_grad=0,worst_lse=0,worst_e5=0;
static void expect(bool x,const char* why){++predicates;if(!x)throw std::runtime_error(why);}
struct Storage {
    unsigned char* base;std::size_t bytes;
    explicit Storage(std::size_t n):bytes(n){
        check(cudaMalloc(reinterpret_cast<void**>(&base),n+128),"test allocation");
        check(cudaMemset(base,0xa5,n+128),"test canary");
        // Canary initialization uses the default stream; the DUT uses a
        // nonblocking stream. Establish completion before handing over storage.
        check(cudaDeviceSynchronize(),"canary initialization completed");
    }
    ~Storage(){puzzles209::cleanup(cudaFree(base));}
    Storage(const Storage&)=delete;
    unsigned char* data()const{return base+64;}
    float* f()const{return reinterpret_cast<float*>(data());}
    std::vector<unsigned char> image()const{std::vector<unsigned char>x(bytes+128);check(cudaMemcpy(x.data(),base,x.size(),cudaMemcpyDeviceToHost),"test read bytes");return x;}
    void guard()const{auto x=image();for(std::size_t i=0;i<64;++i){expect(x[i]==0xa5&&x[bytes+64+i]==0xa5,"device output guard");guards+=2;}}
};
static Vec download(const Storage& x,int n){Vec y(n);check(cudaMemcpy(y.data(),x.data(),n*sizeof(float),cudaMemcpyDeviceToHost),"download");return y;}
struct Ref {std::vector<LD> out,lse,dq,dk,dv;};
static Ref reference(const Vec& q,const Vec& k,const Vec& v,const Vec& g,Shape s,bool fp8){
    int size=s.b*s.h*s.n*s.d;Ref r;for(auto p:{&r.out,&r.dq,&r.dk,&r.dv})p->resize(size);r.lse.resize(s.b*s.h*s.n);
    std::vector<LD> p(s.n),dp(s.n);
    for(int bh=0;bh<s.b*s.h;++bh)for(int i=0;i<s.n;++i){int off=bh*s.n*s.d,keys=s.causal?i+1:s.n;
        LD max=-INFINITY;
        for(int j=0;j<keys;++j){LD x=0;for(int d=0;d<s.d;++d)x+=LD(q[off+i*s.d+d])*k[off+j*s.d+d];p[j]=x*s.scale;max=std::max(max,p[j]);}
        LD den=0;for(int j=0;j<keys;++j){p[j]=std::exp(p[j]-max);den+=p[j];}
        r.lse[bh*s.n+i]=(max+std::log(den))/std::log(LD(2));
        LD delta=0;
        for(int j=0;j<keys;++j){p[j]/=den;dp[j]=0;
            for(int d=0;d<s.d;++d){int vi=fp8?off+d*s.n+j:off+j*s.d+d;
                r.out[off+i*s.d+d]+=p[j]*v[vi];dp[j]+=LD(g[off+i*s.d+d])*v[vi];}
            delta+=p[j]*dp[j];
        }
        if(!fp8)for(int j=0;j<keys;++j){LD ds=p[j]*(dp[j]-delta)*s.scale;
            for(int d=0;d<s.d;++d){r.dq[off+i*s.d+d]+=ds*k[off+j*s.d+d];r.dk[off+j*s.d+d]+=ds*q[off+i*s.d+d];r.dv[off+j*s.d+d]+=p[j]*g[off+i*s.d+d];}
        }
    }
    return r;
}
static void compare(const Vec& got,const std::vector<LD>& target,double tolerance,double& worst,const char* why){
    for(std::size_t i=0;i<got.size();++i){double error=double(std::abs(LD(got[i])-target[i]));worst=std::max(worst,error);++values;
        if(!std::isfinite(got[i])||error>tolerance){std::cerr<<why<<" at "<<i<<" got="<<got[i]<<" ref="<<double(target[i])<<" error="<<error<<" tolerance="<<tolerance<<'\n';throw std::runtime_error(why);}
    }
}
struct Case {Shape s;int pattern;bool fp8;};
static void exercise(const Kernels& f,Case c,int number){
    Shape s=c.s;int count=s.b*s.h*s.n*s.d,rows=s.b*s.h*s.n;
    Vec q(count),k(count),v(count),g(count);
    for(int i=0;i<count;++i){q[i]=float((i*17+number*3)%113-56)/64;k[i]=float((i*29+number*7)%109-54)/64;v[i]=float((i*23+number*11)%107-53)/64;g[i]=float((i*31+number*13)%101-50)/64;}
    if(c.pattern==1){std::fill(q.begin(),q.end(),0);}
    if(c.pattern==2){ // A later key tile increases the max by 16; naive exp overflows.
        std::fill(q.begin(),q.end(),0);std::fill(k.begin(),k.end(),0);
        for(int i=0;i<rows;++i){q[i*s.d]=1;k[i*s.d]=float(1000+i%s.n);}
    }
    if(c.fp8){Vec trans=v;for(int bh=0;bh<s.b*s.h;++bh)for(int j=0;j<s.n;++j)for(int d=0;d<s.d;++d)v[bh*s.n*s.d+d*s.n+j]=trans[(bh*s.n+j)*s.d+d];}
    Stream stream;Storage hq(count*4),hk(count*4),hv(count*4),hg(count*4);
    Storage eq(count*(c.fp8?1:2)),ek(eq.bytes),ev(eq.bytes),eg(count*2),o(eq.bytes),raw(count*4),lse(rows*4),delta(rows*4),dq(count*4),dk(count*4),dv(count*4);
    auto upload=[&](Storage& a,const Vec& x){check(cudaMemcpyAsync(a.data(),x.data(),count*4,cudaMemcpyHostToDevice,stream.value),"fixture upload");};
    upload(hq,q);upload(hk,k);upload(hv,v);upload(hg,g);
    for(auto pair:{std::pair<Storage*,Storage*>{&hq,&eq},{&hk,&ek},{&hv,&ev},{&hg,&eg}}){convert(f.encode,pair.first->data(),pair.second->data(),count,pair.second==&eg?0:c.fp8,stream.value);++launches;}
    convert(f.decode,eq.data(),hq.data(),count,c.fp8,stream.value);convert(f.decode,ek.data(),hk.data(),count,c.fp8,stream.value);convert(f.decode,ev.data(),hv.data(),count,c.fp8,stream.value);convert(f.decode,eg.data(),hg.data(),count,0,stream.value);launches+=4;stream.wait();
    q=download(hq,count);k=download(hk,count);v=download(hv,count);g=download(hg,count);
    auto iq=eq.image(),ik=ek.image(),iv=ev.image(),ig=eg.image();
    Ref ref=reference(q,k,v,g,s,c.fp8);
    Storage prob(std::size_t(rows)*s.n*8),bo(count*4),bl(rows*4);
    baseline(f,eq.data(),ek.data(),ev.data(),reinterpret_cast<double*>(prob.data()),bo.f(),bl.f(),s,c.fp8,stream.value);++launches;
    forward(f,eq.data(),ek.data(),ev.data(),o.data(),raw.f(),lse.f(),s,c.fp8,stream.value);++launches;
    if(!c.fp8){backward(f,eq.data(),ek.data(),ev.data(),eg.data(),lse.f(),delta.f(),dq.f(),dk.f(),dv.f(),s,stream.value);launches+=3;}
    Storage decoded(count*4);convert(f.decode,o.data(),decoded.data(),count,c.fp8,stream.value);++launches;stream.wait();
    double baseline_error=0;compare(download(bo,count),ref.out,1e-5,baseline_error,"GPU double baseline vs independent long double");
    compare(download(bl,rows),ref.lse,.002,worst_lse,"baseline LSE");compare(download(lse,rows),ref.lse,.002,worst_lse,"online LSE2");
    auto actual=download(raw,count);compare(actual,ref.out,c.fp8?.125:.01,c.fp8?worst_e5:worst_o,"fused numerator/output");
    compare(download(decoded,count),ref.out,c.fp8?.125:.01,c.fp8?worst_e5:worst_o,"stored output");
    if(!c.fp8){auto aq=download(dq,count),ak=download(dk,count),av=download(dv,count);
        compare(aq,ref.dq,.01,worst_grad,"dQ");compare(ak,ref.dk,.01,worst_grad,"dK");compare(av,ref.dv,.01,worst_grad,"dV");
        if(s.scale==0)for(int i=0;i<count;++i)expect(aq[i]==0&&ak[i]==0,"zero-scale dQ/dK must be exactly zero");
        if(s.n==1)for(int i=0;i<count;++i)expect(std::abs(av[i]-g[i])<1e-6,"single-key dV=G");
        if(s.causal)for(int bh=0;bh<s.b*s.h;++bh)for(int d=0;d<s.d;++d)expect(actual[bh*s.n*s.d+d]==v[bh*s.n*s.d+d],"causal diagonal row0 sees exactly V0");
    }
    for(auto x:{&eq,&ek,&ev,&eg,&o,&raw,&lse,&delta,&dq,&dk,&dv,&prob,&bo,&bl,&decoded})x->guard();
    for(auto pair:{std::pair<Storage*,std::vector<unsigned char>*>{&eq,&iq},{&ek,&ik},{&ev,&iv},{&eg,&ig}}){expect(pair.first->image()==*pair.second,"source input preservation");readonly_bytes+=pair.second->size();}
    std::cout<<"CASE "<<number<<" B="<<s.b<<" H="<<s.h<<" N="<<s.n<<" D="<<s.d<<" causal="<<s.causal<<" scale="<<s.scale<<" fp8="<<c.fp8<<" pattern="<<c.pattern<<" PASS\n";
}
static void finite_difference(){
    Shape s{1,1,3,16,1,.5f};Vec q(48),k(48),v(48),g(48);
    for(int i=0;i<48;++i){q[i]=float(i%7-3)/8;k[i]=float(i%11-5)/16;v[i]=float(i%13-6)/16;g[i]=float(i%5-2)/8;}
    auto r=reference(q,k,v,g,s,false);LD step=1.0L/4096;
    auto loss=[&](){auto a=reference(q,k,v,g,s,false);LD sum=0;for(int i=0;i<48;++i)sum+=a.out[i]*g[i];return sum;};
    for(int which=0;which<3;++which)for(int at:{0,7,31,47}){auto& x=which==0?q:which==1?k:v;float old=x[at];x[at]=old+float(step);LD plus=loss();x[at]=old-float(step);LD minus=loss();x[at]=old;
        LD exact=(which==0?r.dq:which==1?r.dk:r.dv)[at];expect(std::abs((plus-minus)/(2*step)-exact)<1e-8,"independent analytic reference finite difference");
    }
}
static void codec_known_bits(const Kernels& f){
    // Independently specified IEEE E5M2 codepoints and ties-to-even; this
    // prevents encode/decode sharing the same wrong mapping from self-confirming.
    Vec x{0.0f,-0.0f,1,-.5f,.25f,2,57344,std::ldexp(1.0f,-16),std::ldexp(1.0f,-14),1.125f,1.375f};
    const unsigned char bits[]={0x00,0x80,0x3c,0xb8,0x34,0x40,0x7b,0x01,0x04,0x3c,0x3e};
    const float decoded[]={0,-0.0f,1,-.5f,.25f,2,57344,1.0f/65536,1.0f/16384,1,1.5f};
    int n=int(x.size());Storage input(n*4),output(n),back(n*4);Stream stream;
    check(cudaMemcpyAsync(input.data(),x.data(),n*4,cudaMemcpyHostToDevice,stream.value),"codec fixtures");
    convert(f.encode,input.data(),output.data(),n,1,stream.value);convert(f.decode,output.data(),back.data(),n,1,stream.value);launches+=2;stream.wait();
    auto raw=output.image();auto actual=download(back,n);
    for(int i=0;i<n;++i){expect(raw[64+i]==bits[i],"E5M2 independent known codepoint / ties-to-even");expect(actual[i]==decoded[i]&&std::signbit(actual[i])==std::signbit(decoded[i]),"E5M2 independent decoded value / signed zero");}
    output.guard();back.guard();
}
static void uniform_large(const Kernels& f,Shape s,int number){
    int count=s.b*s.h*s.n*s.d,rows=s.b*s.h*s.n;
    Vec zero(count,0),value(count,.25f),grad(count,.125f);Stream stream;
    Storage input(count*4),q(count*2),k(count*2),v(count*2),g(count*2),o(count*2),raw(count*4),lse(rows*4),delta(rows*4),dq(count*4),dk(count*4),dv(count*4);
    auto encode=[&](const Vec& x,Storage& y){check(cudaMemcpyAsync(input.data(),x.data(),count*4,cudaMemcpyHostToDevice,stream.value),"large upload");convert(f.encode,input.data(),y.data(),count,0,stream.value);++launches;};
    encode(zero,q);encode(zero,k);encode(value,v);encode(grad,g);stream.wait();
    auto iq=q.image(),ik=k.image(),iv=v.image(),ig=g.image();
    forward(f,q.data(),k.data(),v.data(),o.data(),raw.f(),lse.f(),s,false,stream.value);++launches;
    backward(f,q.data(),k.data(),v.data(),g.data(),lse.f(),delta.f(),dq.f(),dk.f(),dv.f(),s,stream.value);launches+=3;stream.wait();
    std::vector<LD> ref(count,.25L),z(count,0),vr(count);Vec actual=download(raw,count);
    compare(actual,ref,1e-6,worst_o,"large uniform forward");compare(download(dq,count),z,1e-6,worst_grad,"large uniform dQ");compare(download(dk,count),z,1e-6,worst_grad,"large uniform dK");
    LD harmonic=0;for(int j=s.n-1;j>=0;--j){harmonic+=1/LD(j+1);for(int bh=0;bh<s.b*s.h;++bh)for(int d=0;d<s.d;++d)vr[(bh*s.n+j)*s.d+d]=.125L*(s.causal?harmonic:1);}
    compare(download(dv,count),vr,.0001,worst_grad,"large uniform analytic dV");
    std::vector<LD> lr(rows);for(int bh=0;bh<s.b*s.h;++bh)for(int i=0;i<s.n;++i)lr[bh*s.n+i]=std::log2(LD(s.causal?i+1:s.n));
    compare(download(lse,rows),lr,.002,worst_lse,"large analytic LSE2");
    for(auto x:{&q,&k,&v,&g,&o,&raw,&lse,&delta,&dq,&dk,&dv})x->guard();
    for(auto pair:{std::pair<Storage*,std::vector<unsigned char>*>{&q,&iq},{&k,&ik},{&v,&iv},{&g,&ig}}){expect(pair.first->image()==*pair.second,"large immutable inputs");readonly_bytes+=pair.second->size();}
    std::cout<<"CASE "<<number<<" B="<<s.b<<" H="<<s.h<<" N="<<s.n<<" D="<<s.d<<" causal="<<s.causal<<" analytic_uniform PASS\n";
}
int main(int argc,char** argv){try{
    if(argc!=2)return 2;
    Kernels f(argv[1]);cudaDeviceProp p{};check(cudaGetDeviceProperties(&p,0),"device");
    int rt,driver,nvmajor,nvminor;check(cudaRuntimeGetVersion(&rt),"runtime version");check(cudaDriverGetVersion(&driver),"driver version");check(nvrtcVersion(&nvmajor,&nvminor),"NVRTC version");
    std::cout<<"DEVICE "<<p.name<<" sm="<<p.major<<p.minor<<" SMs="<<p.multiProcessorCount<<" runtime="<<rt<<" driver="<<driver<<" NVRTC="<<nvmajor<<'.'<<nvminor<<'\n';
    for (bool fp8 : {false, true}) {
        const auto& kernels = fp8 ? f.e5 : f.half;
        int previous = 0;
        for (int width : {64, 128, 256}) {
            int bytes = 0;
            check(cuFuncGetAttribute(&bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                                     kernels.for_head_dimension(width)), "shared memory attribute");
            if (bytes <= previous) throw std::runtime_error("expected increasing shared memory by tile width");
            previous = bytes;
            std::cout << "FORWARD_TILE format=" << (fp8 ? "E5M2" : "FP16")
                      << " width=" << width << " shared_bytes=" << bytes << '\n';
        }
    }
    int number=0;
    codec_known_bits(f);
    for(int d:{16,32,64,128,256})for(int n:{1,17,33,128})for(int causal:{0,1})exercise(f,{{1+(d==64),1+(n==33),n,d,causal,.5f},0,false},++number);
    for(float scale:{0.0f,-.5f,1.0f})for(int causal:{0,1})exercise(f,{{2,3,65,64,causal,scale},0,false},++number);
    for(int pattern:{1,2})for(int causal:{0,1})exercise(f,{{1,2,33,32,causal,1.0f},pattern,false},++number);
    for(int d:{16,64,128,256})for(int causal:{0,1})exercise(f,{{2,2,33,d,causal,.5f},0,true},++number);
    for(int causal:{0,1}){uniform_large(f,{1,2,1024,64,causal,.5f},++number);uniform_large(f,{1,1,4096,16,causal,.5f},++number);uniform_large(f,{4,48,128,64,causal,.5f},++number);}
    finite_difference();
    std::cout<<std::setprecision(10)<<"SUMMARY cases="<<number<<" launches="<<launches<<" values="<<values<<" guards="<<guards<<" readonly_bytes="<<readonly_bytes<<" predicates="<<predicates<<" worst_half="<<worst_o<<" worst_grad="<<worst_grad<<" worst_lse="<<worst_lse<<" worst_e5="<<worst_e5<<" PASS\n";
}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}
