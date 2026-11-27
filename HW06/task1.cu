#include "matmul.cuh"
#include <cuda.h>
#include <iostream>
#include <random>
#include <string>

int main(int argc, char *argv[]) {
  if (argc != 3) {
    return 1;
  }
  size_t n = std::stoi(argv[1]);
  size_t threads_per_block = std::stoi(argv[2]);

  float *hA = new float[n * n];

  std::mt19937 generator(std::random_device{}());
  std::uniform_real_distribution<float> hA_dist(-1.0f, 1.0f);

  for (size_t i = 0; i < n * n; ++i) {
    hA[i] = hA_dist(generator);
  }

  float *hB = new float[n * n];

  std::uniform_real_distribution<float> hB_dist(-1.0f, 1.0f);

  for (size_t i = 0; i < n * n; ++i) {
    hB[i] = hB_dist(generator);
  }

  // getting A, B, C in device
  float *dA;
  float *dB;
  float *dC;
  const size_t bytes = n * n * sizeof(float);
  cudaMalloc((void **)&dA, bytes);
  cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
  cudaMalloc((void **)&dB, bytes);
  cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);
  cudaMalloc((void **)&dC, bytes);

  // --- timing kernel execution ---
  cudaEvent_t start;
  cudaEvent_t stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  matmul(dA, dB, dC, n, threads_per_block);

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms;
  cudaEventElapsedTime(&ms, start, stop);

  // getting only last value from output C matrix
  float last_element;
  cudaMemcpy(&last_element, &dC[n * n - 1], sizeof(float),
             cudaMemcpyDeviceToHost);

  // printing last element an dtime taken
  std::cout << last_element << "\n";
  std::cout << ms << "\n";

  delete[] hA;
  delete[] hB;
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return 0;
}
