using Half = unsigned short;
struct Shape { int b,h,n,d,causal; float scale; };
__device__ float wide(Half x){float f;asm("cvt.f32.f16 %0,%1;":"=f"(f):"h"(x));return f;}
__device__ Half half(float x){Half h;asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(x));return h;}
__device__ Half e5_wide(unsigned char x){unsigned r;Half p=x;asm("cvt.rn.f16x2.e5m2x2 %0,%1;":"=r"(r):"h"(p));return Half(r);}
__device__ unsigned char e5(float x){Half p;asm("cvt.rn.satfinite.e5m2x2.f32 %0,0.0,%1;":"=h"(p):"f"(x));return p&255;}
template<bool F> __device__ Half read(const void* p,int i){
    if constexpr(F)return e5_wide(static_cast<const unsigned char*>(p)[i]);
    else return static_cast<const Half*>(p)[i];
}
template<bool F> __device__ Half probability(float x){
    if constexpr(F)return e5_wide(e5(x)); else return half(x);
}
extern "C" __global__ void encode(const float* x,void* y,int count,int fp8){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count){
        if(fp8)static_cast<unsigned char*>(y)[i]=e5(x[i]);else static_cast<Half*>(y)[i]=half(x[i]);
    }
}
extern "C" __global__ void decode(const void* x,float* y,int count,int fp8){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)y[i]=fp8?wide(read<true>(x,i)):wide(read<false>(x,i));
}
__device__ unsigned pair(Half x,Half y){return unsigned(x)|(unsigned(y)<<16);}
__device__ void mma(float (&c)[4],unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
        :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}

// One CTA owns 16 query rows. Two warps compute the two 8-column QK tiles.
// These are real shared arrays and actual warp MMA, not a host tensor model.
template<bool FP8, int TileWidth> __device__ void fused(const void* q,const void* k,const void* v,
        void* out,float* raw,float* lse,Shape s){
    __shared__ Half qs[16][TileWidth],ks[16][TileWidth],vs[16][TileWidth],ps[16][16];
    __shared__ float os[16][TileWidth],score[16][16],m[16],den[16],alpha[16];
    int t=threadIdx.x,lane=t%32,warp=t/32,g=lane/4,p=(lane%4)*2;
    int bh=blockIdx.y,first=blockIdx.x*16,offset=bh*s.n*s.d;
    for(int x=t;x<16*s.d;x+=64){int r=x/s.d,d=x%s.d;
        qs[r][d]=first+r<s.n?read<FP8>(q,offset+(first+r)*s.d+d):Half(0);os[r][d]=0;
    }
    if(t<16){m[t]=-__int_as_float(0x7f800000);den[t]=0;}
    __syncthreads();
    int end=s.causal?min(s.n,first+16):s.n;
    for(int start=0;start<end;start+=16){
        for(int x=t;x<16*s.d;x+=64){int r=x/s.d,d=x%s.d;
            ks[r][d]=start+r<s.n?read<FP8>(k,offset+(start+r)*s.d+d):Half(0);
            // FP8 V is PHYSICALLY [BH,D,N], not an alias of row-major storage.
            int vi=FP8?offset+d*s.n+start+r:offset+(start+r)*s.d+d;
            vs[r][d]=start+r<s.n?read<FP8>(v,vi):Half(0);
        }
        __syncthreads(); // All K/V producers finish before either warp consumes.
        // Keep real Tensor Core work, but do not let a large first component
        // dominate every later D16 accumulation. The partial is still FP32.
        double total[4]={0,0,0,0};
        for(int d=0;d<s.d;d+=16){int col=warp*8+g;
            float c[4]={0,0,0,0};
            mma(c,pair(qs[g][d+p],qs[g][d+p+1]),pair(qs[g+8][d+p],qs[g+8][d+p+1]),
                pair(qs[g][d+p+8],qs[g][d+p+9]),pair(qs[g+8][d+p+8],qs[g+8][d+p+9]),
                pair(ks[col][d+p],ks[col][d+p+1]),pair(ks[col][d+p+8],ks[col][d+p+9]));
            for(int i=0;i<4;++i)total[i]+=double(c[i]);
        }
        for(int i=0;i<4;++i)score[g+(i/2)*8][warp*8+p+i%2]=float(total[i]*double(s.scale)*1.4426950408889634);
        __syncthreads();
        if(t<16){
            int row=first+t;float next=m[t];
            for(int j=0;j<16;++j){
                if(start+j>=s.n||(s.causal&&start+j>row))score[t][j]=-__int_as_float(0x7f800000);
                next=fmaxf(next,score[t][j]);
            }
            float a=row<s.n?exp2f(m[t]-next):1.0f,sum=0;
            for(int j=0;j<16;++j){float x=row<s.n?exp2f(score[t][j]-next):0;
                sum+=x;ps[t][j]=probability<FP8>(x);
            }
            alpha[t]=a;den[t]=den[t]*a+sum;m[t]=next;
        }
        __syncthreads();
        for(int x=t;x<16*s.d;x+=64)os[x/s.d][x%s.d]*=alpha[x/s.d];
        __syncthreads(); // Every old numerator was put onto the new exponent base.
        for(int d=0;d<s.d;d+=16){int col=d+warp*8+g;
            float acc[4];for(int i=0;i<4;++i)acc[i]=os[g+(i/2)*8][d+warp*8+p+i%2];
            mma(acc,pair(ps[g][p],ps[g][p+1]),pair(ps[g+8][p],ps[g+8][p+1]),
                pair(ps[g][p+8],ps[g][p+9]),pair(ps[g+8][p+8],ps[g+8][p+9]),
                pair(vs[p][col],vs[p+1][col]),pair(vs[p+8][col],vs[p+9][col]));
            for(int i=0;i<4;++i)os[g+(i/2)*8][d+warp*8+p+i%2]=acc[i];
        }
        __syncthreads(); // No warp may overwrite K/V/P while another still reads.
    }
    for(int x=t;x<16*s.d;x+=64){int r=x/s.d,d=x%s.d;
        if(first+r<s.n){int i=offset+(first+r)*s.d+d;float value=os[r][d]/den[r];raw[i]=value;
            if constexpr(FP8)static_cast<unsigned char*>(out)[i]=e5(value);
            else static_cast<Half*>(out)[i]=half(value);
        }
    }
    if(t<16&&first+t<s.n)lse[bh*s.n+first+t]=m[t]+log2f(den[t]);
}
#define DEFINE_FUSED_FORWARD(name, encoded, width) \
    extern "C" __global__ void name(const void* q, const void* k, const void* v, \
                                   void* o, float* raw, float* lse, Shape s) { \
        fused<encoded, width>(q, k, v, o, raw, lse, s); \
    }

DEFINE_FUSED_FORWARD(fused_half_64, false, 64)
DEFINE_FUSED_FORWARD(fused_half_128, false, 128)
DEFINE_FUSED_FORWARD(fused_half, false, 256)
DEFINE_FUSED_FORWARD(fused_e5_64, true, 64)
DEFINE_FUSED_FORWARD(fused_e5_128, true, 128)
DEFINE_FUSED_FORWARD(fused_e5, true, 256)

#undef DEFINE_FUSED_FORWARD

// Deliberately materializes N*N double scores/probabilities on the GPU. A slow,
// independently structured reference; it is not the fused implementation.
template<bool F> __device__ void material(const void* q,const void* k,const void* v,
        double* prob,float* out,float* lse,Shape s){
    int row=blockIdx.x,bh=blockIdx.y,t=threadIdx.x,off=bh*s.n*s.d;
    double* p=prob+(bh*s.n+row)*s.n;
    __shared__ double maximum,denominator;
    for(int j=t;j<s.n;j+=32){double x=0;
        for(int d=0;d<s.d;++d)x+=double(wide(read<F>(q,off+row*s.d+d)))*wide(read<F>(k,off+j*s.d+d));
        p[j]=s.causal&&j>row?-__longlong_as_double(0x7ff0000000000000LL):x*s.scale;
    }
    __syncthreads();
    if(t==0){maximum=p[0];for(int j=1;j<s.n;++j)maximum=fmax(maximum,p[j]);
        denominator=0;for(int j=0;j<s.n;++j)denominator+=exp(p[j]-maximum);
        lse[bh*s.n+row]=float((maximum+log(denominator))*1.4426950408889634);
    }
    __syncthreads();
    for(int j=t;j<s.n;j+=32)p[j]=exp(p[j]-maximum)/denominator;
    __syncthreads();
    for(int d=t;d<s.d;d+=32){double x=0;
        for(int j=0;j<s.n;++j){int vi=F?off+d*s.n+j:off+j*s.d+d;x+=p[j]*wide(read<F>(v,vi));}
        out[off+row*s.d+d]=float(x);
    }
}
extern "C" __global__ void material_half(const void* q,const void* k,const void* v,double* p,float* o,float* l,Shape s){material<false>(q,k,v,p,o,l,s);}
extern "C" __global__ void material_e5(const void* q,const void* k,const void* v,double* p,float* o,float* l,Shape s){material<true>(q,k,v,p,o,l,s);}
// Backward recomputation must not reintroduce a long FP32 score accumulator.
__device__ double sum_warp_wide(double x){for(int d=16;d;d/=2)x+=__shfl_down_sync(0xffffffff,x,d);return __shfl_sync(0xffffffff,x,0);}
extern "C" __global__ void delta_recompute(const Half* q,const Half* k,const Half* v,const Half* grad,
        const float* lse,float* delta,Shape s){
    int row=blockIdx.x,bh=blockIdx.y,lane=threadIdx.x,off=bh*s.n*s.d;
    double moment=0,mass=0;
    for(int j=0;j<(s.causal?row+1:s.n);++j){double score=0,dp=0;
        for(int d=lane;d<s.d;d+=32){score+=double(wide(q[off+row*s.d+d]))*wide(k[off+j*s.d+d]);dp+=double(wide(grad[off+row*s.d+d]))*wide(v[off+j*s.d+d]);}
        score=sum_warp_wide(score);dp=sum_warp_wide(dp);
        double p=exp2(double(score)*s.scale*1.4426950408889634-lse[bh*s.n+row]);
        moment+=p*dp;mass+=p;
    }
    // In exact arithmetic mass=1 and moment=O.G. Recompute this moment rather
    // than amplify FP16 output rounding; division cancels saved-LSE rounding.
    if(lane==0)delta[bh*s.n+row]=float(moment/mass);
}
// Each warp exclusively owns one query's dQ. Recompute probabilities; no N*N
// global array and no atomic updates to a different warp's gradient.
extern "C" __global__ void backward_q(const Half* q,const Half* k,const Half* v,const Half* grad,
        const float* lse,const float* delta,float* dq,Shape s){
    int row=blockIdx.x,bh=blockIdx.y,lane=threadIdx.x,off=bh*s.n*s.d;
    float a[8]={0,0,0,0,0,0,0,0};
    for(int j=0;j<(s.causal?row+1:s.n);++j){double score=0,dp=0;
        for(int d=lane;d<s.d;d+=32){score+=double(wide(q[off+row*s.d+d]))*wide(k[off+j*s.d+d]);dp+=double(wide(grad[off+row*s.d+d]))*wide(v[off+j*s.d+d]);}
        score=sum_warp_wide(score);dp=sum_warp_wide(dp);
        float p=float(exp2(score*double(s.scale)*1.4426950408889634-lse[bh*s.n+row]));
        float ds=p*(dp-delta[bh*s.n+row])*s.scale;
        // sum_j dS_ij=0: subtract a common key before accumulation. This
        // removes a large score shift instead of amplifying a small delta error.
        for(int d=lane;d<s.d;d+=32)a[d/32]+=ds*(wide(k[off+j*s.d+d])-wide(k[off+d]));
    }
    for(int d=lane;d<s.d;d+=32)dq[off+row*s.d+d]=a[d/32];
}
// Transpose ownership: one key now owns dK and dV; summation runs over queries.
extern "C" __global__ void backward_kv(const Half* q,const Half* k,const Half* v,const Half* grad,
        const float* lse,const float* delta,float* dk,float* dv,Shape s){
    int key=blockIdx.x,bh=blockIdx.y,lane=threadIdx.x,off=bh*s.n*s.d;
    float ak[8]={0,0,0,0,0,0,0,0},av[8]={0,0,0,0,0,0,0,0};
    for(int i=s.causal?key:0;i<s.n;++i){double score=0,dp=0;
        for(int d=lane;d<s.d;d+=32){score+=double(wide(q[off+i*s.d+d]))*wide(k[off+key*s.d+d]);dp+=double(wide(grad[off+i*s.d+d]))*wide(v[off+key*s.d+d]);}
        score=sum_warp_wide(score);dp=sum_warp_wide(dp);
        float p=float(exp2(score*double(s.scale)*1.4426950408889634-lse[bh*s.n+i]));
        float ds=p*(dp-delta[bh*s.n+i])*s.scale;
        for(int d=lane;d<s.d;d+=32){ak[d/32]+=ds*wide(q[off+i*s.d+d]);av[d/32]+=p*wide(grad[off+i*s.d+d]);}
    }
    for(int d=lane;d<s.d;d+=32){dk[off+key*s.d+d]=ak[d/32];dv[off+key*s.d+d]=av[d/32];}
}
