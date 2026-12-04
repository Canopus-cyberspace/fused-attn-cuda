// Independently written public-API cross-test. No private helpers/raw launch/kernel state.
// Oracles derive from the already frozen cold solve; parent tests are not an oracle.
#include "operations.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
using attention222::check;using attention222::Shape;using attention222::Kernels;
using Real=long double;
constexpr size_t GUARD=64;
struct Storage {
    unsigned char* base=nullptr;size_t bytes;
    explicit Storage(size_t n):bytes(n){check(cudaMalloc(reinterpret_cast<void**>(&base),n+2*GUARD),"allocation");check(cudaMemset(base,0xa7,n+2*GUARD),"canary fill");check(cudaDeviceSynchronize(),"default stream init completion");}
    ~Storage(){if(base){puzzles209::cleanup(cudaDeviceSynchronize());puzzles209::cleanup(cudaFree(base));}}
    Storage(const Storage&)=delete;Storage& operator=(const Storage&)=delete;
    void* data()const{return base+GUARD;}float* f()const{return reinterpret_cast<float*>(base+GUARD);}
    void upload(const void* host,size_t n,cudaStream_t s){if(n!=bytes)throw std::runtime_error("upload size");check(cudaMemcpyAsync(data(),host,n,cudaMemcpyHostToDevice,s),"upload");}
    std::vector<unsigned char> image(cudaStream_t s)const{std::vector<unsigned char> a(bytes+2*GUARD);check(cudaMemcpyAsync(a.data(),base,a.size(),cudaMemcpyDeviceToHost,s),"read");check(cudaStreamSynchronize(s),"read completion");for(size_t i=0;i<GUARD;++i)if(a[i]!=0xa7||a[bytes+GUARD+i]!=0xa7)throw std::runtime_error("canary changed");return a;}
    template<class T>std::vector<T> read(cudaStream_t s)const{auto b=image(s);std::vector<T> out(bytes/sizeof(T));std::memcpy(out.data(),b.data()+GUARD,bytes);return out;}
};
uint16_t halfpack(float v){uint32_t u;std::memcpy(&u,&v,4);uint16_t sign=(u>>16)&0x8000u;int e=int((u>>23)&255)-127+15;uint32_t f=u&0x7fffffu;if(e>=31)return sign|0x7c00u;if(e<=0){if(e<-10)return sign;f|=0x800000u;int r=14-e;uint32_t a=f>>r,rem=f&((1u<<r)-1),mid=1u<<(r-1);return sign|uint16_t(a+(rem>mid||(rem==mid&&(a&1))));}uint32_t a=f>>13,rem=f&8191;uint32_t body=(uint32_t(e)<<10)|a;body+=(rem>4096||(rem==4096&&(body&1)));return sign|uint16_t(body);}
Real halfdecode(uint16_t h){int sign=(h&0x8000)?-1:1,e=(h>>10)&31,f=h&1023;if(e==0)return sign*std::ldexp(Real(f),-24);if(e==31)return f?std::numeric_limits<Real>::quiet_NaN():sign*std::numeric_limits<Real>::infinity();return sign*std::ldexp(Real(1024+f),e-25);}
Real e5decode(uint8_t x){int sign=(x&128)?-1:1,e=(x>>2)&31,f=x&3;if(e==0)return sign*std::ldexp(Real(f),-16);if(e==31)return f?std::numeric_limits<Real>::quiet_NaN():sign*std::numeric_limits<Real>::infinity();return sign*std::ldexp(Real(4+f),e-17);}
// Independent nearest-even quantizer defined by the finite E5M2 value set.
// An exhaustive search is intentionally unlike the native PTX implementation.
uint8_t e5pack(float x){bool neg=std::signbit(x);Real a=std::abs(Real(x)),best=std::numeric_limits<Real>::infinity();uint8_t code=0;for(int j=0;j<124;++j){Real distance=std::abs(a-e5decode(uint8_t(j)));if(distance<best||(distance==best&&!(j&1))){best=distance;code=uint8_t(j);}}return code|(neg?128:0);}
struct Fixture{Shape s;bool e5;std::string kind;uint32_t seed;std::vector<Real> q,k,v,g;std::vector<unsigned char> qb,kb,vb,gb;};
Fixture make(Shape s,bool e5,std::string kind,uint32_t seed){Fixture a{s,e5,kind,seed,{},{},{},{},{},{},{},{}};size_t count=size_t(s.b)*s.h*s.n*s.d;a.q.resize(count);a.k.resize(count);a.v.resize(count);a.g.resize(count);a.qb.resize(count*(e5?1:2));a.kb.resize(a.qb.size());a.vb.resize(a.qb.size());a.gb.resize(count*2);uint32_t st=seed;auto rnd=[&](){st=1664525u*st+1013904223u;return float(int((st>>9)%1025)-512)/512.f;};
    for(size_t x=0;x<count;++x){float q=rnd(),k=rnd(),v=rnd(),g=rnd();int d=x%s.d,j=(x/s.d)%s.n;
        if(kind=="uniform"){q=0;k=0;}
        if(kind=="constant"){q=.5f;k=-.25f;v=.75f;g=-.5f;}
        if(kind=="shift0"||kind=="shift1000"){q=d==0?1.f:q;k=d==0?float(j)+(kind=="shift1000"?1000.f:0.f):k;}
        if(kind=="subnormal"){q=(x&1)?0x1p-24f:-0x1p-14f;k=(x&2)?1.f:0x1p-20f;v=(x&4)?0x1p-24f:-0x1p-14f;g=(x&8)?1.f:-.5f;}
        auto write=[&](float value,std::vector<Real>& real,std::vector<unsigned char>& bits,bool fp8){if(fp8){auto b=e5pack(value);bits[x]=b;real[x]=e5decode(b);}else{auto b=halfpack(value);std::memcpy(bits.data()+x*2,&b,2);real[x]=halfdecode(b);}};
        write(q,a.q,a.qb,e5);write(k,a.k,a.kb,e5);write(v,a.v,a.vb,e5);write(g,a.g,a.gb,false);
    }
    // Oracle always retains logical row-major V; only device storage is transposed.
    if(e5){auto row=a.vb;for(int bh=0;bh<s.b*s.h;++bh)for(int j=0;j<s.n;++j)for(int d=0;d<s.d;++d)a.vb[(size_t(bh)*s.d+d)*s.n+j]=row[(size_t(bh)*s.n+j)*s.d+d];}
    return a;
}
struct Target{std::vector<Real> o,lse,dq,dk,dv;};
Target oracle(const Fixture& a){auto s=a.s;size_t count=a.q.size();Target t;t.o.assign(count,0);t.lse.resize(size_t(s.b)*s.h*s.n);t.dq.assign(count,0);t.dk.assign(count,0);t.dv.assign(count,0);for(int h=0;h<s.b*s.h;++h){size_t base=size_t(h)*s.n*s.d;for(int i=0;i<s.n;++i){int end=s.causal?i+1:s.n;std::vector<Real> score(end),prob(end);Real max=-std::numeric_limits<Real>::infinity();for(int j=0;j<end;++j){Real dot=0;for(int d=0;d<s.d;++d)dot+=a.q[base+i*s.d+d]*a.k[base+j*s.d+d];score[j]=dot*Real(s.scale);max=std::max(max,score[j]);}Real den=0;for(int j=0;j<end;++j){prob[j]=std::exp(score[j]-max);den+=prob[j];}t.lse[h*s.n+i]=(max+std::log(den))/std::log(Real(2));for(int j=0;j<end;++j){prob[j]/=den;for(int d=0;d<s.d;++d)t.o[base+i*s.d+d]+=prob[j]*a.v[base+j*s.d+d];}if(a.e5)continue;Real delta=0;for(int d=0;d<s.d;++d)delta+=t.o[base+i*s.d+d]*a.g[base+i*s.d+d];for(int j=0;j<end;++j){Real dp=0;for(int d=0;d<s.d;++d)dp+=a.g[base+i*s.d+d]*a.v[base+j*s.d+d];Real ds=prob[j]*(dp-delta);for(int d=0;d<s.d;++d){t.dq[base+i*s.d+d]+=Real(s.scale)*ds*a.k[base+j*s.d+d];t.dk[base+j*s.d+d]+=Real(s.scale)*ds*a.q[base+i*s.d+d];t.dv[base+j*s.d+d]+=prob[j]*a.g[base+i*s.d+d];}}}}return t;}
Real scalar_loss(const Fixture& a){auto s=a.s;Real loss=0;for(int h=0;h<s.b*s.h;++h){size_t b=size_t(h)*s.n*s.d;for(int i=0;i<s.n;++i){int end=s.causal?i+1:s.n;std::vector<Real> score(end);Real max=-std::numeric_limits<Real>::infinity();for(int j=0;j<end;++j){Real dot=0;for(int d=0;d<s.d;++d)dot+=a.q[b+i*s.d+d]*a.k[b+j*s.d+d];score[j]=dot*s.scale;max=std::max(max,score[j]);}Real den=0,num=0;for(int j=0;j<end;++j){Real p=std::exp(score[j]-max),vg=0;for(int d=0;d<s.d;++d)vg+=a.v[b+j*s.d+d]*a.g[b+i*s.d+d];num+=p*vg;den+=p;}loss+=num/den;}}return loss;}
bool observation_only=false;int failed_comparisons=0;
Real compare(const std::vector<float>& a,const std::vector<Real>& ref,Real tolerance,const char* label){if(a.size()!=ref.size())throw std::runtime_error("compare size");Real error=0;size_t first=a.size(),worst=0;for(size_t i=0;i<a.size();++i){Real e=std::abs(Real(a[i])-ref[i]);if(e>error){error=e;worst=i;}if((!std::isfinite(a[i])||e>tolerance)&&first==a.size())first=i;}if(first!=a.size()){++failed_comparisons;std::cerr<<"MISMATCH "<<label<<" first_index="<<first<<" first_actual="<<a[first]<<" first_expected="<<double(ref[first])<<" first_error="<<double(std::abs(Real(a[first])-ref[first]))<<" max_index="<<worst<<" max_actual="<<a[worst]<<" max_expected="<<double(ref[worst])<<" max_error="<<double(error)<<" tolerance="<<double(tolerance)<<'\n';if(!observation_only)throw std::runtime_error(label);}return error;}
struct Results{std::vector<float> raw,lse,dq,dk,dv;std::array<Real,7> errors{};Real ref_loss=0,raw_loss=0,stored_loss=0;};
struct Review {
    attention222::Stream stream;Kernels parent;int cases=0,e5cases=0,shiftpairs=0,fdprobes=0;size_t elements=0;std::array<Real,7> halfworst{},e5worst{};Real fdworst=0,shiftworst=0;
    explicit Review(const std::string& path):parent(path){}
    void codec(){std::vector<uint8_t> bits;std::vector<float> values;for(int x=0;x<256;++x)if(((x>>2)&31)!=31){bits.push_back(uint8_t(x));values.push_back(float(e5decode(uint8_t(x))));}
        // Decode independently supplied raw bytes; encode independently supplied known values.
        Storage codes(bits.size()),decoded(values.size()*4),input(values.size()*4),encoded(bits.size());codes.upload(bits.data(),bits.size(),stream.value);input.upload(values.data(),values.size()*4,stream.value);attention222::convert(parent.decode,codes.data(),decoded.data(),bits.size(),1,stream.value);attention222::convert(parent.encode,input.data(),encoded.data(),bits.size(),1,stream.value);auto got=decoded.read<float>(stream.value);auto enc=encoded.read<uint8_t>(stream.value);for(size_t i=0;i<bits.size();++i){if(got[i]!=values[i]||std::signbit(got[i])!=std::signbit(values[i])||enc[i]!=bits[i])throw std::runtime_error("exhaustive finite E5 codepoint");}
        std::vector<float> probes={0.f,-0.f,1.f,-.5f,.25f,2.f,57344.f,60000.f,-60000.f,0x1p-16f,0x1p-14f,1.125f,1.375f,-1.125f,-1.375f,0x1p-17f,3*0x1p-17f};
        const std::vector<uint8_t> known={0x00,0x80,0x3c,0xb8,0x34,0x40,0x7b,0x7b,0xfb,0x01,0x04,0x3c,0x3e,0xbc,0xbe,0x00,0x02};
        for(size_t i=0;i<probes.size();++i)if(e5pack(probes[i])!=known[i])throw std::runtime_error("independent E5 quantizer self-check");
        uint32_t state=2220173;for(int i=0;i<2048;++i){state=1664525u*state+1013904223u;probes.push_back(float(int(state%200001)-100000)/256.f);}Storage pin(probes.size()*4),pout(probes.size());pin.upload(probes.data(),probes.size()*4,stream.value);attention222::convert(parent.encode,pin.data(),pout.data(),probes.size(),1,stream.value);auto output=pout.read<uint8_t>(stream.value);for(size_t i=0;i<probes.size();++i)if(output[i]!=e5pack(probes[i]))throw std::runtime_error("independent E5 nearest-even encode");
        // FP16 decode/encode anchors also bypass an encode/decode round-trip target.
        std::vector<uint16_t> hb={0x0000,0x8000,0x3c00,0xbc00,0x0001,0x03ff,0x0400,0x7bff,0xfbff,0x3555};std::vector<float> hv;for(auto b:hb)hv.push_back(float(halfdecode(b)));Storage hin(hb.size()*2),hval(hb.size()*4),hfloat(hb.size()*4),hout(hb.size()*2);hin.upload(hb.data(),hb.size()*2,stream.value);hfloat.upload(hv.data(),hv.size()*4,stream.value);attention222::convert(parent.decode,hin.data(),hval.data(),hb.size(),0,stream.value);attention222::convert(parent.encode,hfloat.data(),hout.data(),hb.size(),0,stream.value);auto hd=hval.read<float>(stream.value);auto he=hout.read<uint16_t>(stream.value);for(size_t i=0;i<hb.size();++i)if(hd[i]!=hv[i]||std::signbit(hd[i])!=std::signbit(hv[i])||he[i]!=hb[i])throw std::runtime_error("FP16 codec anchor");
        std::cout<<"CODEC PASS E5_finite_patterns="<<bits.size()<<" encode_probes="<<probes.size()<<" known_ties_subnormals_signed_zero_saturation=17 half_anchors="<<hb.size()<<'\n';
    }
    Results run(Fixture a,bool finite_diff=false){auto s=a.s;size_t total=a.q.size(),rows=size_t(s.b)*s.h*s.n;Target ref=oracle(a);Storage Q(a.qb.size()),K(a.kb.size()),V(a.vb.size()),G(a.gb.size()),O(a.qb.size()),Raw(total*4),L(rows*4),Delta(rows*4),DQ(total*4),DK(total*4),DV(total*4),Decoded(total*4);Q.upload(a.qb.data(),a.qb.size(),stream.value);K.upload(a.kb.data(),a.kb.size(),stream.value);V.upload(a.vb.data(),a.vb.size(),stream.value);G.upload(a.gb.data(),a.gb.size(),stream.value);stream.wait();auto qi=Q.image(stream.value),ki=K.image(stream.value),vi=V.image(stream.value),gi=G.image(stream.value);
        attention222::forward(parent,Q.data(),K.data(),V.data(),O.data(),Raw.f(),L.f(),s,a.e5,stream.value);
        if(!a.e5)attention222::backward(parent,Q.data(),K.data(),V.data(),G.data(),L.f(),Delta.f(),DQ.f(),DK.f(),DV.f(),s,stream.value);
        attention222::convert(parent.decode,O.data(),Decoded.data(),total,a.e5,stream.value);
        Results r;r.raw=Raw.read<float>(stream.value);r.lse=L.read<float>(stream.value);auto stored=Decoded.read<float>(stream.value);r.errors[0]=compare(r.raw,ref.o,a.e5?.125L:.01L,"raw forward");r.errors[1]=compare(r.lse,ref.lse,.002L,"LSE2");r.errors[5]=compare(stored,ref.o,a.e5?.125L:.01L,"stored output");for(size_t i=0;i<total;++i){r.errors[6]=std::max(r.errors[6],std::abs(Real(stored[i])-Real(r.raw[i])));r.ref_loss+=ref.o[i]*a.g[i];r.raw_loss+=Real(r.raw[i])*a.g[i];r.stored_loss+=Real(stored[i])*a.g[i];}
        if(!a.e5){r.dq=DQ.read<float>(stream.value);r.dk=DK.read<float>(stream.value);r.dv=DV.read<float>(stream.value);r.errors[2]=compare(r.dq,ref.dq,.01L,"dQ");r.errors[3]=compare(r.dk,ref.dk,.01L,"dK");r.errors[4]=compare(r.dv,ref.dv,.01L,"dV");Delta.image(stream.value);if(s.scale==0)for(size_t i=0;i<total;++i)if(r.dq[i]!=0||r.dk[i]!=0)throw std::runtime_error("scale zero dQ/dK");if(s.n==1){for(size_t i=0;i<total;++i)if(r.raw[i]!=a.v[i]||std::abs(r.dq[i])>1e-6||std::abs(r.dk[i])>1e-6||std::abs(Real(r.dv[i])-a.g[i])>1e-6L)throw std::runtime_error("single key tight identity");}
            if(finite_diff){Real eps=1e-5L;for(int kind=0;kind<3;++kind){auto* x=kind==0?&a.q:kind==1?&a.k:&a.v;const auto* g=kind==0?&ref.dq:kind==1?&ref.dk:&ref.dv;const auto* actual=kind==0?&r.dq:kind==1?&r.dk:&r.dv;for(size_t ix:{size_t(0),size_t(s.d-1),total/2,total-1}){Real old=(*x)[ix];(*x)[ix]=old+eps;Real plus=scalar_loss(a);(*x)[ix]=old-eps;Real minus=scalar_loss(a);(*x)[ix]=old;Real fd=(plus-minus)/(2*eps);Real err=std::abs(fd-(*g)[ix]);fdworst=std::max(fdworst,err);if(err>1e-8L||std::abs(fd-Real((*actual)[ix]))>.01L)throw std::runtime_error("finite difference");++fdprobes;}}}
        }
        if(Q.image(stream.value)!=qi||K.image(stream.value)!=ki||V.image(stream.value)!=vi||G.image(stream.value)!=gi){throw std::runtime_error("input mutation");}
        O.image(stream.value);if(!a.e5){DQ.image(stream.value);DK.image(stream.value);DV.image(stream.value);}++cases;if(a.e5)++e5cases;elements+=total*(a.e5?3:6)+rows;auto& worst=a.e5?e5worst:halfworst;for(size_t i=0;i<7;++i)worst[i]=std::max(worst[i],r.errors[i]);
        std::cout<<(observation_only?"OBSERVED":"PASS")<<" case="<<cases<<" B="<<s.b<<" H="<<s.h<<" N="<<s.n<<" D="<<s.d<<" scale="<<s.scale<<" causal="<<s.causal<<" E5="<<a.e5<<" kind="<<a.kind<<" errors(raw,LSE,dQ,dK,dV,stored,quant)=";for(auto e:r.errors)std::cout<<double(e)<<',';std::cout<<" guards=ok immutable=ok\n";if(observation_only)std::cout<<"LOSS case="<<cases<<" oracle="<<double(r.ref_loss)<<" raw="<<double(r.raw_loss)<<" stored="<<double(r.stored_loss)<<" raw_abs_error="<<double(std::abs(r.raw_loss-r.ref_loss))<<" stored_abs_error="<<double(std::abs(r.stored_loss-r.ref_loss))<<'\n';return r;
    }
    void shift(Shape s,uint32_t seed){auto a=make(s,false,"shift0",seed),b=make(s,false,"shift1000",seed);auto x=run(a),y=run(b);Real err=0;for(auto pair:{std::pair<const std::vector<float>*,const std::vector<float>*>{&x.raw,&y.raw},{&x.dq,&y.dq},{&x.dk,&y.dk},{&x.dv,&y.dv}})for(size_t i=0;i<pair.first->size();++i)err=std::max(err,std::abs(Real((*pair.first)[i])-Real((*pair.second)[i])));if(err>.01L){++failed_comparisons;std::cerr<<"MISMATCH constant key shift invariance max_error="<<double(err)<<" tolerance=.01\n";if(!observation_only)throw std::runtime_error("constant key shift invariance");}shiftworst=std::max(shiftworst,err);++shiftpairs;std::cout<<"SHIFT_PAIR "<<(observation_only?"OBSERVED":"PASS")<<" max_output_gradient_difference="<<double(err)<<" oracle_loss_difference="<<double(std::abs(x.ref_loss-y.ref_loss))<<" raw_loss_difference="<<double(std::abs(x.raw_loss-y.raw_loss))<<" stored_loss_difference="<<double(std::abs(x.stored_loss-y.stored_loss))<<'\n';}
};
int main(int argc,char** argv){try{std::cout<<std::setprecision(12);std::cerr<<std::setprecision(17);auto begin=std::chrono::steady_clock::now();std::string mode=argc>2?argv[2]:"all";observation_only=mode=="shift";check(cudaSetDevice(0),"select device");cudaDeviceProp dev{};check(cudaGetDeviceProperties(&dev,0),"properties");int driver=0,runtime=0,maj=0,min=0;check(cudaDriverGetVersion(&driver),"driver");check(cudaRuntimeGetVersion(&runtime),"runtime");check(nvrtcVersion(&maj,&min),"nvrtc");std::cout<<"DEVICE="<<dev.name<<" SM="<<dev.major<<dev.minor<<" DRIVER="<<driver<<" RUNTIME="<<runtime<<" NVRTC="<<maj<<'.'<<min<<" HOST="<<__VERSION__<<" LD_MANT="<<std::numeric_limits<Real>::digits<<" mode="<<mode<<'\n';Review review(argc>1?argv[1]:"../../../labs/fused_attention_cuda/kernels.cu");review.codec();uint32_t seed=3330901;
    if(mode!="shift"){
    for(int d:{16,32,64,128,256})for(int n:{1,2,15,16,17,31,33,65,129})for(int causal:{0,1})for(float scale:{-.75f,0.f,.5f})review.run(make(Shape{n==17||n==33?2:n==2||n==15?3:1,n==17||n==33?3:n==2||n==15?1:2,n,d,causal,scale},false,"random",seed++));
    for(int d:{16,32,64,128,256})for(int causal:{0,1})review.run(make(Shape{2,3,17,d,causal,1.f},false,"random",seed++));
    for(int causal:{0,1})for(float scale:{-.75f,0.f,.5f})review.run(make(Shape{1,2,7,16,causal,scale},false,"random",seed++),true);
    }
    if(mode!="bounded"){seed=3331187;for(int d:{16,32,64,128,256})for(int causal:{0,1})for(float scale:{-.75f,0.f,.5f,1.f})review.shift(Shape{2,3,33,d,causal,scale},seed++);}
    if(mode!="shift"){
    for(int causal:{0,1}){review.run(make(Shape{2,3,65,64,causal,.5f},false,"uniform",seed++));review.run(make(Shape{1,2,128,128,causal,.5f},false,"constant",seed++));review.run(make(Shape{1,2,9,32,causal,-.5f},false,"subnormal",seed++));}
    for(int d:{16,32,64,128,256})for(int n:{1,3,15,16,17,33,65})for(int causal:{0,1})for(float scale:{-.75f,0.f,.5f})review.run(make(Shape{n==17?2:1,n==17?3:2,n,d,causal,scale},true,"random",seed++));
    for(int causal:{0,1})review.run(make(Shape{2,3,65,64,causal,.5f},true,"uniform",seed++));
    }
    std::cout<<"SUMMARY total="<<review.cases<<" FP16="<<review.cases-review.e5cases<<" E5="<<review.e5cases<<" shift_pairs="<<review.shiftpairs<<" FD_probes="<<review.fdprobes<<" FD_max="<<double(review.fdworst)<<" shift_max="<<double(review.shiftworst)<<" element_comparisons="<<review.elements<<" half_max=";for(auto e:review.halfworst)std::cout<<double(e)<<',';std::cout<<" E5_max=";for(auto e:review.e5worst)std::cout<<double(e)<<',';std::cout<<" guards=PASS immutable=PASS failed_comparisons="<<failed_comparisons<<" elapsed_s="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<'\n';return failed_comparisons?1:0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
