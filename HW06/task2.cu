#include "stencil.cuh"
#include <cuda.h>
#include <iostream>
#include <random>
#include <string>

int main(int argc, char *argv[]) {
  if (argc != 4) {
    return 1;
  }
  unsigned int n = std::stoi(argv[1]);
  unsigned int R = std::stoi(argv[2]);
  unsigned int threads_per_block = std::stoi(argv[3]);

  float *hImage = new float[n];
  float *hMask = new float[2 * R + 1];
  float *hOutput = new float[n];

  std::mt19937 generator(std::random_device{}());
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (size_t i = 0; i < n; ++i) {
    hImage[i] = dist(generator);
  }
  for (size_t i = 0; i < 2 * R + 1; ++i) {
    hMask[i] = dist(generator);
  }

  // Allocate the device arrays and copy the inputs.
  float *dImage;
  float *dMask;
  float *dOutput;
  const size_t image_bytes = n * sizeof(float);
  const size_t mask_bytes = (2 * R + 1) * sizeof(float);
  cudaMalloc((void **)&dImage, image_bytes);
  cudaMemcpy(dImage, hImage, image_bytes, cudaMemcpyHostToDevice);
  cudaMalloc((void **)&dMask, mask_bytes);
  cudaMemcpy(dMask, hMask, mask_bytes, cudaMemcpyHostToDevice);
  cudaMalloc((void **)&dOutput, image_bytes);

  // -- timing --
  cudaEvent_t start;
  cudaEvent_t stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  stencil(dImage, dMask, dOutput, n, R, threads_per_block);

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms;
  cudaEventElapsedTime(&ms, start, stop);

  // copy only the last element
  cudaMemcpy(&hOutput[n - 1], &dOutput[n - 1], sizeof(float),
             cudaMemcpyDeviceToHost);
  std::cout << hOutput[n - 1] << "\n";
  std::cout << ms << "\n";

  delete[] hImage;
  delete[] hMask;
  delete[] hOutput;
  cudaFree(dImage);
  cudaFree(dMask);
  cudaFree(dOutput);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return 0;
}
