// Included by amql_cuda.cu to reuse the NVFP4 plans, stream and device binding.
// Each request owns its live activations. Global scratch is only borrowed during
// a single call under the server's device gate.
#ifndef AMQL_HIP
namespace image_ops {
constexpr int threads = 256;
constexpr int queryTile = 256;

template<bool maximum = false>
__device__ inline float reduce(float v) {
    __shared__ float sums[8];
    for (int i=16; i; i>>=1) {
        float b = __shfl_xor_sync(0xffffffff, v, i);
        v = maximum ? fmaxf(v,b) : v+b;
    }
    __syncthreads();
    if (threadIdx.x % 32 == 0) sums[threadIdx.x/32] = v;
    __syncthreads();
    v = sums[threadIdx.x % 8];
    for (int i=4; i; i>>=1) {
        float b = __shfl_xor_sync(0xffffffff, v, i);
        v = maximum ? fmaxf(v,b) : v+b;
    }
    return v;
}

__global__ void layerNorm(const float* x, float* y, const float* mod, int prefix, int d, float eps) {
    int row = blockIdx.x;
    x += row*d; y += row*d;
    mod += row < prefix ? 0 : 4*d;
    float sum = 0;
    for (int j=threadIdx.x;j<d;j+=threads) sum += x[j];
    float mean = reduce(sum)/d;
    sum = 0;
    for (int j=threadIdx.x;j<d;j+=threads) { float v=x[j]-mean; sum += v*v; }
    float inv = rsqrtf(reduce(sum)/d+eps);
    for (int j=threadIdx.x;j<d;j+=threads) y[j]=(x[j]-mean)*inv*(1+mod[j]);
}

__global__ void addGate(float* x, const float* delta, const float* gate, int prefix, int d, int count) {
    int i=blockIdx.x*threads+threadIdx.x;
    if(i<count) x[i]+=delta[i]*gate[(i<prefix*d ? 0 : 4*d)+i%d];
}

__global__ void swiglu(float* gate, const float* up, int count) {
    int i=blockIdx.x*threads+threadIdx.x;
    if(i<count) gate[i]=gate[i]/(1+__expf(-gate[i]))*up[i];
}

// One warp per head. Rotation is applied to pairs after per-head RMSNorm.
__global__ void rotate(const float2* x, half2* y, const float2* gains, const float2* angles,
                       int heads, int pairs, int count, float eps) {
    int row=(blockIdx.x*threads+threadIdx.x)/32;
    if(row>=count) return;
    int lane=threadIdx.x%32;
    x+=row*pairs; y+=row*pairs; angles+=(row/heads)*pairs;
    float sum=0;
    for(int i=lane;i<pairs;i+=32){float2 p=x[i]; sum+=p.x*p.x+p.y*p.y;}
    for(int i=16;i;i>>=1) sum+=__shfl_xor_sync(0xffffffff,sum,i);
    float inv=rsqrtf(sum/(2*pairs)+eps);
    for(int i=lane;i<pairs;i+=32) {
        float2 p=x[i], g=gains[i], a=angles[i];
        float u=p.x*inv*g.x, v=p.y*inv*g.y;
        y[i]=__floats2half2_rn(u*a.y-v*a.x,u*a.x+v*a.y);
    }
}

__global__ void softmax(half* scores,int n,int start,int queries,int prefix) {
    int q=start+blockIdx.x%queries;
    int limit=q<prefix ? q+1 : n;
    scores+=(size_t)blockIdx.x*n;
    float high=-INFINITY;
    for(int j=threadIdx.x;j<limit;j+=threads) high=fmaxf(high,__half2float(scores[j]));
    high=reduce<true>(high);
    float sum=0;
    for(int j=threadIdx.x;j<limit;j+=threads) sum+=__expf(__half2float(scores[j])-high);
    float inv=1/reduce(sum);
    for(int j=threadIdx.x;j<n;j+=threads)
        scores[j]=__float2half(j<limit ? __expf(__half2float(scores[j])-high)*inv : 0.f);
}

// Tiling over queries bounds storage independently of the number of query
// tiles. The K/V and Q layouts are [token, head, feature].
static int attend(const half* q, const half* k, const half* v, float* out, half* scores,
                  int n, int prefix, int heads, int dim) {
    int stride=heads*dim;
    float scale=1.f/sqrtf((float)dim), zero=0, one=1;
    for(int start=0;start<n;start+=queryTile) {
        int m=std::min(queryTile,n-start);
        if(cublasGemmStridedBatchedEx(gCtx.cublas,CUBLAS_OP_T,CUBLAS_OP_N,n,m,dim,&scale,
           k,CUDA_R_16F,stride,dim,q+(size_t)start*stride,CUDA_R_16F,stride,dim,
           &zero,scores,CUDA_R_16F,n,(long long)m*n,heads,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)) return -21;
        softmax<<<m*heads,threads,0,gCtx.stream>>>(scores,n,start,m,prefix);
        if(cublasGemmStridedBatchedEx(gCtx.cublas,CUBLAS_OP_N,CUBLAS_OP_N,dim,m,n,&one,
           v,CUDA_R_16F,stride,dim,scores,CUDA_R_16F,n,(long long)m*n,
           &zero,out+(size_t)start*stride,CUDA_R_32F,stride,dim,heads,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)) return -22;
    }
    return 0;
}

struct Flow {
    int n,m,prefix,heads,dim,width,inner;
    float eps;
    float *x,*norm,*a,*b,*mod,*angles,*gain;
    half *q,*k,*v,*scores;
};
}

AMQL_EXPORT int amql_image_flow_begin(image_ops::Flow** result, const float* x, const float* modulation,
    const float* angles, int n,int prefix,int heads,int dim,int inner,float eps) {
    AMQL_BIND_DEVICE();
    using namespace image_ops;
    if(ctx_ensure()!=0 || n<=0 || prefix<0 || prefix>n || dim<=0 || dim%2 || heads<=0 ||
       inner<=0 || (long long)heads*dim>inner || (long long)(n+15)*inner>INT_MAX) return -1;
    int d=heads*dim, m=(n+15)&~15;
    size_t len=(size_t)m*d, ff=(size_t)m*inner;
    size_t floats=2*len+2*ff+8*d+(size_t)n*dim+2*dim;
    size_t halves=3*len+(size_t)queryTile*heads*n;
    float* xdev=nullptr;
    if(cudaMalloc(&xdev,4*floats+2*halves)!=cudaSuccess) return -2;
    auto f=new Flow{n,m,prefix,heads,dim,d,inner,eps};
    f->x=xdev; f->norm=xdev+len; f->a=f->norm+len; f->b=f->a+ff;
    f->mod=f->b+ff; f->angles=f->mod+8*d; f->gain=f->angles+(size_t)n*dim;
    f->q=(half*)(xdev+floats); f->k=f->q+len; f->v=f->k+len; f->scores=f->v+len;
    auto s=gCtx.stream;
    if(cudaMemcpyAsync(f->x,x,(size_t)n*d*4,cudaMemcpyHostToDevice,s) ||
       cudaMemcpyAsync(f->mod,modulation,8*d*4,cudaMemcpyHostToDevice,s) ||
       cudaMemcpyAsync(f->angles,angles,(size_t)n*dim*4,cudaMemcpyHostToDevice,s) ||
       cudaMemsetAsync(f->norm+n*d,0,(m-n)*d*4,s) || cudaStreamSynchronize(s)) {
        cudaFree(xdev); delete f; return -3;
    }
    *result=f;
    return 0;
}

AMQL_EXPORT int amql_image_flow_block(image_ops::Flow* f, const unsigned char** weights,
    const float* globals, const float* qgain, const float* kgain) {
    AMQL_BIND_DEVICE();
    using namespace image_ops;
    auto s=gCtx.stream;
    int n=f->n, d=f->width, h=f->inner, p=f->prefix, dim=f->dim;
    auto linear=[&](int index,float* x,float* y,int k,int cols) {
        auto w=weights[index];
        return nvfp4_tensor_core_gemm(w,w+nvfp4_scale_offset(cols,k),x,y,f->m,k,cols,globals[index],s);
    };
    if(cudaMemcpyAsync(f->gain,qgain,dim*4,cudaMemcpyHostToDevice,s) ||
       cudaMemcpyAsync(f->gain+dim,kgain,dim*4,cudaMemcpyHostToDevice,s)) return -4;
    layerNorm<<<n,threads,0,s>>>(f->x,f->norm,f->mod,p,d,f->eps);
    for(int i=0;i<2;i++) {
        if(linear(i,f->norm,f->a,d,d)) return -5;
        rotate<<<(n*f->heads+7)/8,threads,0,s>>>((float2*)f->a,(half2*)(i?f->k:f->q),
            (float2*)(f->gain+i*dim),(float2*)f->angles,f->heads,dim/2,n*f->heads,f->eps);
    }
    if(linear(2,f->norm,f->a,d,d)) return -6;
    cast_f32_to_f16<<<(n*d+255)/256,256,0,s>>>(f->a,f->v,n*d);
    int status=attend(f->q,f->k,f->v,f->norm,f->scores,n,p,f->heads,dim);
    if(status) return status;
    if(linear(3,f->norm,f->a,d,d)) return -7;
    addGate<<<(n*d+255)/256,256,0,s>>>(f->x,f->a,f->mod+d,p,d,n*d);
    layerNorm<<<n,threads,0,s>>>(f->x,f->norm,f->mod+2*d,p,d,f->eps);
    if(linear(4,f->norm,f->a,d,h) || linear(5,f->norm,f->b,d,h)) return -8;
    swiglu<<<(f->m*h+255)/256,256,0,s>>>(f->a,f->b,f->m*h);
    if(linear(6,f->a,f->norm,h,d)) return -9;
    addGate<<<(n*d+255)/256,256,0,s>>>(f->x,f->norm,f->mod+3*d,p,d,n*d);
    if(f->m>n) cudaMemsetAsync(f->norm+n*d,0,(f->m-n)*d*4,s);
    return cudaStreamSynchronize(s)==cudaSuccess ? 0 : -10;
}

AMQL_EXPORT int amql_image_flow_end(image_ops::Flow* f,float* output) {
    AMQL_BIND_DEVICE();
    auto s=gCtx.stream;
    int error=output ? cudaMemcpyAsync(output,f->x,(size_t)f->n*f->width*4,cudaMemcpyDeviceToHost,s) : 0;
    if(cudaStreamSynchronize(s)) error=-1;
    cudaFree(f->x);
    delete f;
    return error;
}

// Masked attention from host rows: a causal prefix, then rows that see every key (prefix=n is
// fully causal, prefix=0 fully bidirectional). Q, K and V are [token, head, feature] with equal
// head counts; the caller shares grouped K/V heads first. Query tiles bound the score storage,
// so the length has no fixed limit; it fails cleanly (nonzero) when memory runs short.
AMQL_EXPORT int amql_image_attention(const float* q,const float* k,const float* v,float* out,
    int n,int prefix,int heads,int dim) {
    AMQL_BIND_DEVICE();
    using namespace image_ops;
    if(ctx_ensure()!=0 || n<=0 || prefix<0 || prefix>n || heads<=0 || dim<=0) return -1;
    size_t count=(size_t)n*heads*dim, tile=(size_t)std::min(queryTile,n)*heads*n;
    float* work=nullptr;
    auto s=gCtx.stream;
    if(cudaMallocAsync((void**)&work,count*4*2+(3*count+tile)*2,s)!=cudaSuccess) return -2;
    float* staged=work; float* result=work+count;
    half* h=(half*)(work+2*count);
    int error=0;
    const float* parts[3]={q,k,v};
    for(int i=0;i<3 && !error;i++) {
        if(cudaMemcpyAsync(staged,parts[i],count*4,cudaMemcpyHostToDevice,s)) error=-3;
        else cast_f32_to_f16<<<(unsigned)((count+255)/256),threads,0,s>>>(staged,h+i*count,(long)count);
    }
    if(!error) error=attend(h,h+count,h+2*count,result,h+3*count,n,prefix,heads,dim);
    if(!error && cudaMemcpyAsync(out,result,count*4,cudaMemcpyDeviceToHost,s)) error=-4;
    cudaFreeAsync(work,s);
    if(cudaStreamSynchronize(s)!=cudaSuccess && !error) error=-5;
    return error;
}
#endif
