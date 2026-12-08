// Bounded SM89 experiment: full MLP in one cooperative kernel, and tile handoff.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg=cooperative_groups;
__device__ float sumwarp(float x){for(int s=16;s;s/=2)x+=__shfl_down_sync(0xffffffff,x,s);return x;}
__device__ half gateup(const half*x,const half*g,const half*u,int row,int n){
 int lane=threadIdx.x%32;float a=0,b=0;
 for(int k=lane;k<n;k+=32){float v=__half2float(x[k]);a+=v*__half2float(g[row*n+k]);b+=v*__half2float(u[row*n+k]);}
 a=sumwarp(a);b=sumwarp(b);a=__half2float(__float2half(a));b=__half2float(__float2half(b));
 float silu=__half2float(__float2half(a/(1.f+expf(-a))));return __float2half(silu*b);
}
__global__ void full_mlp(const half*x,const half*g,const half*u,const half*d,half*tmp,half*y,int n,int h){
 int lane=threadIdx.x%32,warp=blockIdx.x*4+threadIdx.x/32,stride=gridDim.x*4;
 for(int row=warp;row<h;row+=stride){half z=gateup(x,g,u,row,n);if(!lane)tmp[row]=z;}
 cg::this_grid().sync();
 for(int row=warp;row<n;row+=stride){float z=0;for(int k=lane;k<h;k+=32)z+=__half2float(tmp[k])*__half2float(d[row*h+k]);z=sumwarp(z);if(!lane)y[row]=__float2half(z);}
}
__global__ void tile_mlp(const half*x,const half*g,const half*u,const half*d,half*tmp,half*y,int*ready,int n,int h,int tile,int producers){
 int lane=threadIdx.x%32,warp=threadIdx.x/32;
 if(blockIdx.x<producers){
  for(int row=blockIdx.x*4+warp;row<h;row+=producers*4){
   half z=gateup(x,g,u,row,n);
   if(!lane){tmp[row]=z;__threadfence();atomicAdd(ready+row/tile,1);}
  }
 }else{
  int consumers=gridDim.x-producers;
  for(int row=(blockIdx.x-producers)*4+warp;row<n;row+=consumers*4){
   float z=0;
   for(int start=0;start<h;start+=tile){
    int count=min(tile,h-start);
    if(!lane)while(atomicAdd(ready+start/tile,0)<count){}
    __syncwarp();__threadfence();
    for(int k=start+lane;k<start+count;k+=32)z+=__half2float(tmp[k])*__half2float(d[row*h+k]);
   }
   z=sumwarp(z);if(!lane)y[row]=__float2half(z);
  }
 }
}
extern "C" int launch_mlp(const half*x,const half*g,const half*u,const half*d,half*tmp,half*y,int*ready,int n,int h,int tile,int producers,int blocks,cudaStream_t stream){
 void*args[]={&x,&g,&u,&d,&tmp,&y,&ready,&n,&h,&tile,&producers};
 if(producers){cudaError_t e=cudaMemsetAsync(ready,0,((h+tile-1)/tile)*sizeof(int),stream);if(e)return e;return cudaLaunchCooperativeKernel((void*)tile_mlp,blocks,128,args,0,stream);}
 void*fullargs[]={&x,&g,&u,&d,&tmp,&y,&n,&h};
 return cudaLaunchCooperativeKernel((void*)full_mlp,blocks,128,fullargs,0,stream);
}
extern "C" int capacity(int tilemode){int blocks;cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,tilemode?(void*)tile_mlp:(void*)full_mlp,128,0);return e?-int(e):blocks;}
