#include "matmul.cuh"
#include <cuda.h>

__global__ void matmul_kernel_1(const int *A, const int *B, int *C,
                                unsigned int n) {
  // dynamic shared memory holds two block_dim x block_dim tiles: As then Bs
  extern __shared__ int shared_int[];

  unsigned int block_dim = blockDim.x;
  int *As = shared_int;
  int *Bs = shared_int + block_dim * block_dim;

  unsigned int bx = blockIdx.x;  // tile column index in C (and B)
  unsigned int by = blockIdx.y;  // tile row index in C (and A)
  unsigned int tx = threadIdx.x; // column inside the tile
  unsigned int ty = threadIdx.y; // row inside the tile

  // the element of C this thread computes
  unsigned int row = by * block_dim + ty;
  unsigned int col = bx * block_dim + tx;

  int Csub = 0;

  // number of tiles along a row of A / down a column of B (round up)
  unsigned int num_tiles = (n + block_dim - 1) / block_dim;

  for (unsigned int t = 0; t < num_tiles; t++) {
    // column of A and row of B that this thread loads for tile t
    unsigned int a_col = t * block_dim + tx;
    unsigned int b_row = t * block_dim + ty;

    // load one element of each tile, padding with 0 outside the matrix
    if (row < n && a_col < n) {
      As[ty * block_dim + tx] = A[(size_t)row * n + a_col];
    } else {
      As[ty * block_dim + tx] = 0;
    }

    if (b_row < n && col < n) {
      Bs[ty * block_dim + tx] = B[(size_t)b_row * n + col];
    } else {
      Bs[ty * block_dim + tx] = 0;
    }

    // make sure both tiles are fully loaded
    __syncthreads();

    for (unsigned int k = 0; k < block_dim; k++) {
      Csub += As[ty * block_dim + k] * Bs[k * block_dim + tx];
    }

    // make sure everyone is done with the tiles before they get overwritten
    __syncthreads();
  }

  if (row < n && col < n) {
    C[(size_t)row * n + col] = Csub;
  }
}

__global__ void matmul_kernel_2(const float *A, const float *B, float *C,
                                unsigned int n) {
  // dynamic shared memory holds two block_dim x block_dim tiles: As then Bs
  extern __shared__ float shared_float[];

  unsigned int block_dim = blockDim.x;
  float *As = shared_float;
  float *Bs = shared_float + block_dim * block_dim;

  unsigned int bx = blockIdx.x;  // tile column index in C (and B)
  unsigned int by = blockIdx.y;  // tile row index in C (and A)
  unsigned int tx = threadIdx.x; // column inside the tile
  unsigned int ty = threadIdx.y; // row inside the tile

  // the element of C this thread computes
  unsigned int row = by * block_dim + ty;
  unsigned int col = bx * block_dim + tx;

  float Csub = 0.0f;

  // number of tiles along a row of A / down a column of B (round up)
  unsigned int num_tiles = (n + block_dim - 1) / block_dim;

  for (unsigned int t = 0; t < num_tiles; t++) {
    // column of A and row of B that this thread loads for tile t
    unsigned int a_col = t * block_dim + tx;
    unsigned int b_row = t * block_dim + ty;

    // load one element of each tile, padding with 0 outside the matrix
    if (row < n && a_col < n) {
      As[ty * block_dim + tx] = A[(size_t)row * n + a_col];
    } else {
      As[ty * block_dim + tx] = 0.0f;
    }

    if (b_row < n && col < n) {
      Bs[ty * block_dim + tx] = B[(size_t)b_row * n + col];
    } else {
      Bs[ty * block_dim + tx] = 0.0f;
    }

    // make sure both tiles are fully loaded
    __syncthreads();

    for (unsigned int k = 0; k < block_dim; k++) {
      Csub += As[ty * block_dim + k] * Bs[k * block_dim + tx];
    }

    // make sure everyone is done with the tiles before they get overwritten
    __syncthreads();
  }

  if (row < n && col < n) {
    C[(size_t)row * n + col] = Csub;
  }
}

__global__ void matmul_kernel_3(const double *A, const double *B, double *C,
                                unsigned int n) {
  // dynamic shared memory holds two block_dim x block_dim tiles: As then Bs
  extern __shared__ double shared_double[];

  unsigned int block_dim = blockDim.x;
  double *As = shared_double;
  double *Bs = shared_double + block_dim * block_dim;

  unsigned int bx = blockIdx.x;  // tile column index in C (and B)
  unsigned int by = blockIdx.y;  // tile row index in C (and A)
  unsigned int tx = threadIdx.x; // column inside the tile
  unsigned int ty = threadIdx.y; // row inside the tile

  // the element of C this thread computes
  unsigned int row = by * block_dim + ty;
  unsigned int col = bx * block_dim + tx;

  double Csub = 0.0;

  // number of tiles along a row of A / down a column of B (round up)
  unsigned int num_tiles = (n + block_dim - 1) / block_dim;

  for (unsigned int t = 0; t < num_tiles; t++) {
    // column of A and row of B that this thread loads for tile t
    unsigned int a_col = t * block_dim + tx;
    unsigned int b_row = t * block_dim + ty;

    // load one element of each tile, padding with 0 outside the matrix
    if (row < n && a_col < n) {
      As[ty * block_dim + tx] = A[(size_t)row * n + a_col];
    } else {
      As[ty * block_dim + tx] = 0.0;
    }

    if (b_row < n && col < n) {
      Bs[ty * block_dim + tx] = B[(size_t)b_row * n + col];
    } else {
      Bs[ty * block_dim + tx] = 0.0;
    }

    // make sure both tiles are fully loaded
    __syncthreads();

    for (unsigned int k = 0; k < block_dim; k++) {
      Csub += As[ty * block_dim + k] * Bs[k * block_dim + tx];
    }

    // make sure everyone is done with the tiles before they get overwritten
    __syncthreads();
  }

  if (row < n && col < n) {
    C[(size_t)row * n + col] = Csub;
  }
}

__host__ void matmul_1(const int *A, const int *B, int *C, unsigned int n,
                       unsigned int block_dim) {
  dim3 threads_per_block(block_dim, block_dim);
  unsigned int blocks_per_side = (n + block_dim - 1) / block_dim;
  dim3 num_blocks(blocks_per_side, blocks_per_side);

  size_t shared_mem_size = 2 * block_dim * block_dim * sizeof(int);

  matmul_kernel_1<<<num_blocks, threads_per_block, shared_mem_size>>>(A, B, C,
                                                                      n);
  cudaDeviceSynchronize();
}

__host__ void matmul_2(const float *A, const float *B, float *C, unsigned int n,
                       unsigned int block_dim) {
  dim3 threads_per_block(block_dim, block_dim);
  unsigned int blocks_per_side = (n + block_dim - 1) / block_dim;
  dim3 num_blocks(blocks_per_side, blocks_per_side);

  size_t shared_mem_size = 2 * block_dim * block_dim * sizeof(float);

  matmul_kernel_2<<<num_blocks, threads_per_block, shared_mem_size>>>(A, B, C,
                                                                      n);
  cudaDeviceSynchronize();
}

__host__ void matmul_3(const double *A, const double *B, double *C,
                       unsigned int n, unsigned int block_dim) {
  dim3 threads_per_block(block_dim, block_dim);
  unsigned int blocks_per_side = (n + block_dim - 1) / block_dim;
  dim3 num_blocks(blocks_per_side, blocks_per_side);

  size_t shared_mem_size = 2 * block_dim * block_dim * sizeof(double);

  matmul_kernel_3<<<num_blocks, threads_per_block, shared_mem_size>>>(A, B, C,
                                                                      n);
  cudaDeviceSynchronize();
}
