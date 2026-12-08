#include "reduce.cuh"
#include <cuda.h>

__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n) {
  extern __shared__ float sdata[];

  unsigned int tid = threadIdx.x;
  unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

  float sum = 0.0f;
  if (i < n) {
    sum = g_idata[i];
  }
  if (i + blockDim.x < n) {
    sum += g_idata[i + blockDim.x];
  }
  sdata[tid] = sum;
  __syncthreads();

  // sequential addressing: halve the number of active threads each step.
  // start from the largest power of 2 below blockDim.x so that block sizes
  // that are not a power of 2 (e.g. 1000) don't drop any partial sums
  unsigned int s = 1;
  while (s * 2 < blockDim.x) {
    s *= 2;
  }
  for (; s > 0; s >>= 1) {
    if (tid < s && tid + s < blockDim.x) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }

  // thread 0 writes this block's partial sum
  if (tid == 0) {
    g_odata[blockIdx.x] = sdata[0];
  }
}

__host__ void reduce(float **input, float **output, unsigned int N,
                     unsigned int threads_per_block) {
  // each block handles 2 * threads_per_block elements
  unsigned int elements_per_block = 2 * threads_per_block;
  size_t shared_mem_size = threads_per_block * sizeof(float);

  // keep reducing until one value is left. after each call the partial sums
  // in *output become the input of the next call, so the two pointers are
  // swapped. the old input array is at least as long as the new output, so
  // it can hold the next round's partial sums.
  while (N > 1) {
    unsigned int num_blocks = (N + elements_per_block - 1) / elements_per_block;

    reduce_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(
        *input, *output, N);

    float *temp = *input;
    *input = *output;
    *output = temp;

    N = num_blocks;
  }

  cudaDeviceSynchronize();
}
