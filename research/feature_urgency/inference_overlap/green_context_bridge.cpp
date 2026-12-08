// Small process-local bridge for the existing driver API; no CUDA toolkit linking.
#include <cuda.h>
#include <dlfcn.h>
#include <cstdint>

static CUgreenCtx contexts[2];
static CUstream streams[2];
static void* lib;

extern "C" int overlap_create(unsigned int first_sm, std::uint64_t* handles) {
    lib=dlopen("libcuda.so.1",RTLD_NOW);
    if(!lib) return -1;
#define LOAD(name) auto name##_fn=reinterpret_cast<decltype(&name)>(dlsym(lib,#name)); if(!name##_fn) return -2;
    LOAD(cuInit)
    LOAD(cuDeviceGet)
    LOAD(cuDeviceGetDevResource)
    LOAD(cuDevSmResourceSplitByCount)
    LOAD(cuDevResourceGenerateDesc)
    LOAD(cuGreenCtxCreate)
    LOAD(cuGreenCtxStreamCreate)
#define TRY(call) do { auto result=(call); if(result!=CUDA_SUCCESS) return int(result); } while(0)
    TRY(cuInit_fn(0));
    CUdevice device; TRY(cuDeviceGet_fn(&device,0));
    CUdevResource all={},parts[2]={}; unsigned int count=1;
    TRY(cuDeviceGetDevResource_fn(device,&all,CU_DEV_RESOURCE_TYPE_SM));
    TRY(cuDevSmResourceSplitByCount_fn(parts,&count,&all,&parts[1],0,first_sm));
    for(int i=0;i<2;i++) {
        CUdevResourceDesc desc;
        TRY(cuDevResourceGenerateDesc_fn(&desc,&parts[i],1));
        TRY(cuGreenCtxCreate_fn(&contexts[i],desc,device,CU_GREEN_CTX_DEFAULT_STREAM));
        TRY(cuGreenCtxStreamCreate_fn(&streams[i],contexts[i],CU_STREAM_NON_BLOCKING,0));
        handles[i]=reinterpret_cast<std::uint64_t>(streams[i]);
        handles[i+2]=parts[i].sm.smCount;
    }
    return 0;
}

extern "C" int overlap_destroy() {
    auto destroy_stream=reinterpret_cast<decltype(&cuStreamDestroy)>(dlsym(lib,"cuStreamDestroy_v2"));
    LOAD(cuGreenCtxDestroy)
    for(int i=0;i<2;i++) {
        TRY(destroy_stream(streams[i]));
        TRY(cuGreenCtxDestroy_fn(contexts[i]));
    }
    dlclose(lib);
    return 0;
}
