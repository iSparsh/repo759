#include "matmul.cuh"
#include <cuda.h>

__global__ void matmul_kernel(const float *A, const float *B, float *C,
                              size_t n) {
  // flat = block_id * threads_per_block + thread_index_inside_block;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n * n)
    return;

  size_t row = idx / n;
  size_t col = idx % n;

  float sum = 0.0f;

  for (size_t k = 0; k < n; k++) {
    // select the next index in the same row for A
    // select the next index in the same column for B
    sum += A[row * n + k] * B[k * n + col];
  }
  C[idx] = sum;
}

void matmul(const float *A, const float *B, float *C, size_t n,
            unsigned int threads_per_block) {
  size_t num_blocks = (n * n + threads_per_block - 1) / threads_per_block;
  matmul_kernel<<<num_blocks, threads_per_block>>>(A, B, C, n);
  // cudaDeviceSynchronize();
}
