#include "stencil.cuh"
#include <cuda.h>

__global__ void stencil_kernel(const float *image, const float *mask,
                               float *output, unsigned int n, unsigned int R) {
  extern __shared__ float shared[];

  unsigned int t = threadIdx.x;

  float *shared_image = shared; // image occupies B+2R floats
  float *shared_mask =
      shared_image + blockDim.x + 2 * R;          // mask occupies 2R+1 floats
  volatile float *shared_output = shared_mask + 2 * R + 1; // B floats

  // global output index start for this sub-region
  size_t block_start = static_cast<size_t>(blockIdx.x) * blockDim.x;

  // load image
  for (unsigned int i = t; i < (blockDim.x + 2 * R); i += blockDim.x) {
    long long image_index = static_cast<long long>(block_start) + i - R;

    if (image_index < 0 || image_index >= n) {
      shared_image[i] = 1.0f;
    } else {
      shared_image[i] = image[image_index];
    }
  }

  // load mask
  for (unsigned int m = t; m < 2 * R + 1; m += blockDim.x) {
    shared_mask[m] = mask[m];
  }

  __syncthreads();

  size_t output_index = block_start + t;

  // calculating one conv. operation
  if (output_index < n) {
    float sum = 0.0f;
    // reading mask
    for (unsigned int m = 0; m < 2 * R + 1; ++m) {
      sum += shared_image[t + m] * shared_mask[m];
    }

    shared_output[t] = sum;
    output[output_index] = shared_output[t];
  }
}

__host__ void stencil(const float *image, const float *mask, float *output,
                      unsigned int n, unsigned int R,
                      unsigned int threads_per_block) {

  unsigned int num_blocks = n / threads_per_block + (n % threads_per_block != 0);

  size_t image_elements = threads_per_block + 2 * R; // -r to +r
  size_t mask_elements = 2 * R + 1;
  size_t output_elements = threads_per_block;

  size_t shared_mem_size =
      (image_elements + mask_elements + output_elements) * sizeof(float);

  stencil_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(
      image, mask, output, n, R);
}
