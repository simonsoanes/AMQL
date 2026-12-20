// Spatial decoder kernels. Activations stay NHWC on device. Only a tile of
// expanded convolution patches is materialized, even for the final resolution.
#ifndef AMQL_HIP
namespace image_ops {
struct Temp {
    void* data=nullptr;
    ~Temp() { if(data) cudaFreeAsync(data,gCtx.stream); }
    bool alloc(size_t bytes) { return cudaMallocAsync(&data,bytes,gCtx.stream)==cudaSuccess; }
};

__global__ void normalizePixels(const half* x,half* out,const float* gain,int channels,bool silu) {
    int start=blockIdx.x*channels;
    float sum=0;
    for(int i=threadIdx.x;i<channels;i+=threads) {
        float v=__half2float(x[start+i]);
        sum+=v*v;
    }
    float inv=rsqrtf(reduce(sum)/channels+1e-24f);
    for(int i=threadIdx.x;i<channels;i+=threads) {
        float v=__half2float(x[start+i])*inv*gain[i];
        out[start+i]=__float2half(silu ? v/(1+__expf(-v)) : v);
    }
}

__global__ void packFilter(const float* w,half* out,int channels,int kernel,int count) {
    int i=blockIdx.x*threads+threadIdx.x;
    if(i<count) {
        int c=i%channels, offset=i/channels;
        out[i]=__float2half(w[(offset/kernel*channels+c)*kernel+offset%kernel]);
    }
}

__global__ void patches(const half* x,half* out,int w,int h,int channels,int start,int count,bool up) {
    int i=blockIdx.x*threads+threadIdx.x;
    if(i>=count) return;
    int tap=i/channels, pixel=start+tap/9;
    int col=pixel%w+tap%3-1, row=pixel/w+tap/3%3-1;
    if((unsigned)col>=(unsigned)w || (unsigned)row>=(unsigned)h) { out[i]=__float2half(0.f); return; }
    int src=up ? (row/2)*(w/2)+col/2 : row*w+col;
    out[i]=x[src*channels+i%channels];
}

__global__ void finishPixels(half* y,const float* bias,const half* skip,int width,int channels,
                             int original,int frames,int count) {
    int i=blockIdx.x*threads+threadIdx.x;
    if(i>=count) return;
    int c=i%channels;
    float v=__half2float(y[i])+bias[c];
    if(skip) {
        int index=i;
        if(frames) {
            int row=i/channels/width, col=i/channels%width;
            int repeats=channels*frames*4/original;
            int sub=(row%2)*2+col%2;
            index=(row/2*(width/2)+col/2)*original+(((c+1)*frames-1)*4+sub)/repeats;
        }
        v+=__half2float(skip[index]);
    }
    y[i]=__float2half(v);
}

__global__ void splitPlanes(const half* input,half* output,int n,int channels) {
    int i=blockIdx.x*threads+threadIdx.x;
    if(i<n*channels*3) output[i]=(input[(i/channels%n*3+i/(n*channels))*channels+i%channels]);
}
}

AMQL_EXPORT int amql_image_conv(const half* x, half* y, int w, int h, int ci, int co, int size,
        const float* weight, const float* bias, const float* gains, int silu,
        const half* skip, int original, int frames) {
    AMQL_BIND_DEVICE();
    using namespace image_ops;
    if(ctx_ensure()!=0) return -1;
    auto s=gCtx.stream;
    int n=w*h, k=ci*size*size;
    int tile=std::min(n, std::max(1,(32<<20)/k));
    Temp params, expanded, activated;
    size_t filter=(size_t)co*k;
    if(!params.alloc(filter*6+(ci+co)*4) || (size>1 && !expanded.alloc((size_t)tile*k*2))) return -2;
    auto raw=(float*)params.data;
    auto b=raw+filter, gamma=b+co;
    auto packed=(half*)(gamma+ci);
    if(cudaMemcpyAsync(raw,weight,filter*4,cudaMemcpyHostToDevice,s) ||
       cudaMemcpyAsync(b,bias,co*4,cudaMemcpyHostToDevice,s)) return -3;
    packFilter<<<(filter+255)/256,threads,0,s>>>(raw,packed,ci,size*size,(int)filter);
    if(gains) {
        if(!activated.alloc((size_t)n*ci*2) || cudaMemcpyAsync(gamma,gains,ci*4,cudaMemcpyHostToDevice,s)) return -4;
        normalizePixels<<<n,threads,0,s>>>(x,(half*)activated.data,gamma,ci,silu!=0);
        x=(half*)activated.data;
    }
    float one=1, zero=0;
    for(int start=0;start<n;start+=tile) {
        int rows=std::min(tile,n-start);
        const half* input=x;
        if(size==3) {
            patches<<<(rows*k+255)/256,threads,0,s>>>(x,(half*)expanded.data,w,h,ci,start,rows*k,frames!=0);
            input=(half*)expanded.data;
        } else input+=start*ci;
        if(cublasGemmEx(gCtx.cublas,CUBLAS_OP_T,CUBLAS_OP_N,co,rows,k,&one,packed,CUDA_R_16F,k,
            input,CUDA_R_16F,k,&zero,y+(size_t)start*co,CUDA_R_16F,co,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT))
            return -5;
    }
    finishPixels<<<(n*co+255)/256,threads,0,s>>>(y,b,skip,w,co,original,frames,n*co);
    return cudaStreamSynchronize(s)==cudaSuccess ? 0 : -6;
}

AMQL_EXPORT int amql_image_spatial_attention(const half* input,half* output,int n,int channels) {
    AMQL_BIND_DEVICE();
    using namespace image_ops;
    Temp work;
    size_t count=(size_t)n*channels;
    if(!work.alloc(count*10+(size_t)n*queryTile*2)) return -1;
    auto result=(float*)work.data;
    auto q=(half*)(result+count);
    auto s=gCtx.stream;
    splitPlanes<<<(3*count+255)/256,threads,0,s>>>(input,q,n,channels);
    int error=attend(q,q+count,q+2*count,result,q+3*count,n,0,1,channels);
    if(error) return error;
    cast_f32_to_f16<<<(count+255)/256,threads,0,s>>>(result,output,(long)count);
    return cudaStreamSynchronize(s)==cudaSuccess ? 0 : -2;
}

AMQL_EXPORT int amql_image_pixels(const half* image,half* pixels,int count) {
    AMQL_BIND_DEVICE();
    return cudaMemcpy(pixels,image,(size_t)count*2,cudaMemcpyDeviceToHost);
}
#endif
