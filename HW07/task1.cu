#include "matmul.cuh"
#include <cuda.h>
#include <iostream>
#include <random>
#include <string>

int main(int argc, char *argv[]) {
  if (argc != 3) {
    return 1;
  }
  unsigned int n = std::stoi(argv[1]);
  unsigned int block_dim = std::stoi(argv[2]);

  std::mt19937 generator(std::random_device{}());
  std::uniform_int_distribution<int> int_dist(-10, 10);
  std::uniform_real_distribution<float> float_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<double> double_dist(-1.0, 1.0);

  cudaEvent_t start;
  cudaEvent_t stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // ---------------- matmul_1 (int) ----------------
  {
    int *hA = new int[n * n];
    int *hB = new int[n * n];
    for (size_t i = 0; i < n * n; ++i) {
      hA[i] = int_dist(generator);
      hB[i] = int_dist(generator);
    }

    // getting A, B, C in device
    int *dA;
    int *dB;
    int *dC;
    const size_t bytes = n * n * sizeof(int);
    cudaMalloc((void **)&dA, bytes);
    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&dB, bytes);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&dC, bytes);

    // --- timing kernel execution ---
    cudaEventRecord(start);

    matmul_1(dA, dB, dC, n, block_dim);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // getting only the first and last values from output C matrix
    int first_element;
    int last_element;
    cudaMemcpy(&first_element, &dC[0], sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&last_element, &dC[n * n - 1], sizeof(int),
               cudaMemcpyDeviceToHost);

    std::cout << first_element << "\n";
    std::cout << last_element << "\n";
    std::cout << ms << "\n";

    delete[] hA;
    delete[] hB;
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
  }

  // ---------------- matmul_2 (float) ----------------
  {
    float *hA = new float[n * n];
    float *hB = new float[n * n];
    for (size_t i = 0; i < n * n; ++i) {
      hA[i] = float_dist(generator);
      hB[i] = float_dist(generator);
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
    cudaEventRecord(start);

    matmul_2(dA, dB, dC, n, block_dim);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // getting only the first and last values from output C matrix
    float first_element;
    float last_element;
    cudaMemcpy(&first_element, &dC[0], sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&last_element, &dC[n * n - 1], sizeof(float),
               cudaMemcpyDeviceToHost);

    std::cout << first_element << "\n";
    std::cout << last_element << "\n";
    std::cout << ms << "\n";

    delete[] hA;
    delete[] hB;
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
  }

  // ---------------- matmul_3 (double) ----------------
  {
    double *hA = new double[n * n];
    double *hB = new double[n * n];
    for (size_t i = 0; i < n * n; ++i) {
      hA[i] = double_dist(generator);
      hB[i] = double_dist(generator);
    }

    // getting A, B, C in device
    double *dA;
    double *dB;
    double *dC;
    const size_t bytes = n * n * sizeof(double);
    cudaMalloc((void **)&dA, bytes);
    cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&dB, bytes);
    cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice);
    cudaMalloc((void **)&dC, bytes);

    // --- timing kernel execution ---
    cudaEventRecord(start);

    matmul_3(dA, dB, dC, n, block_dim);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    // getting only the first and last values from output C matrix
    double first_element;
    double last_element;
    cudaMemcpy(&first_element, &dC[0], sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&last_element, &dC[n * n - 1], sizeof(double),
               cudaMemcpyDeviceToHost);

    std::cout << first_element << "\n";
    std::cout << last_element << "\n";
    std::cout << ms << "\n";

    delete[] hA;
    delete[] hB;
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return 0;
}
