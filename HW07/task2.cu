#include "reduce.cuh"
#include <cuda.h>
#include <iostream>
#include <random>
#include <string>

int main(int argc, char *argv[]) {
  if (argc != 3) {
    return 1;
  }
  unsigned int N = std::stoul(argv[1]);
  unsigned int threads_per_block = std::stoi(argv[2]);

  float *hInput = new float[N];

  std::mt19937 generator(std::random_device{}());
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (size_t i = 0; i < N; ++i) {
    hInput[i] = dist(generator);
  }

  // number of blocks needed for the first call of reduce_kernel
  // (each block handles 2 * threads_per_block elements)
  unsigned int elements_per_block = 2 * threads_per_block;
  unsigned int num_blocks = (N + elements_per_block - 1) / elements_per_block;

  // getting input and output arrays in device
  float *dInput;
  float *dOutput;
  cudaMalloc((void **)&dInput, N * sizeof(float));
  cudaMemcpy(dInput, hInput, N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMalloc((void **)&dOutput, num_blocks * sizeof(float));

  // -- timing --
  cudaEvent_t start;
  cudaEvent_t stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  // reduce may swap dInput and dOutput; the sum always ends up in dInput[0]
  reduce(&dInput, &dOutput, N, threads_per_block);

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms;
  cudaEventElapsedTime(&ms, start, stop);

  float sum;
  cudaMemcpy(&sum, dInput, sizeof(float), cudaMemcpyDeviceToHost);

  std::cout << sum << "\n";
  std::cout << ms << "\n";

  delete[] hInput;
  cudaFree(dInput);
  cudaFree(dOutput);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return 0;
}
