// Launch the unmodified bitsandbytes 0.41 kernels on the caller's CUDA stream.
// Original kernels remain MIT licensed in the separately pinned source checkout.
#include <kernels.cuh>
#define GEMV(NAME,T,BITS) \
extern "C" int NAME(int m,int n,int k,T*a,unsigned char*b,float*scale,float*table,T*out,int lda,int ldb,int ldc,int blocksize,cudaStream_t stream){ \
kgemm_4bit_inference_naive<T,128,BITS><<<(m+3)/4,128,0,stream>>>(m,n,k,a,b,scale,table,out,lda,ldb,ldc,blocksize);return cudaPeekAtLastError();}
GEMV(cgemm_4bit_inference_naive_fp16,half,16)
GEMV(cgemm_4bit_inference_naive_bf16,__nv_bfloat16,16)
GEMV(cgemm_4bit_inference_naive_fp32,float,32)
#define DEQUANT(NAME,T,TYPE) \
extern "C" int NAME(float*code,unsigned char*a,float*scale,T*out,int blocksize,int n,cudaStream_t stream){ \
int tile=TYPE>0?1024:512; \
kDequantizeBlockwise<T,512,64,8,TYPE><<<(n+tile-1)/tile,64,0,stream>>>(code,a,scale,out,TYPE>0?blocksize/2:blocksize,n);return cudaPeekAtLastError();}
DEQUANT(cdequantize_blockwise_fp32,float,General8bit)
DEQUANT(cdequantize_blockwise_fp16,half,General8bit)
DEQUANT(cdequantize_blockwise_bf16,__nv_bfloat16,General8bit)
DEQUANT(cdequantize_blockwise_fp16_nf4,half,NF4)
DEQUANT(cdequantize_blockwise_bf16_nf4,__nv_bfloat16,NF4)
DEQUANT(cdequantize_blockwise_fp32_nf4,float,NF4)
DEQUANT(cdequantize_blockwise_fp16_fp4,half,FP4)
DEQUANT(cdequantize_blockwise_bf16_fp4,__nv_bfloat16,FP4)
DEQUANT(cdequantize_blockwise_fp32_fp4,float,FP4)
