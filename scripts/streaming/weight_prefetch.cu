#include <stddef.h>
extern "C" __global__ void prefetch_weights(const unsigned char* data, size_t bytes) {
    for (size_t i=(blockIdx.x*blockDim.x+threadIdx.x)*128ULL;
         i<bytes; i+=gridDim.x*blockDim.x*128ULL) {
        const unsigned char* address=data+i;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(address));
    }
}
