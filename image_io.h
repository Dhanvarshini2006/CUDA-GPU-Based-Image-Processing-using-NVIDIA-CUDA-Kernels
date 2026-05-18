#include "cuda_kernels.h"

#include <cuda_runtime.h>

#include <iostream>

namespace {

__device__ unsigned char ClampToByte(int value) {
  if (value < 0) {
    return 0;
  }
  if (value > 255) {
    return 255;
  }
  return static_cast<unsigned char>(value);
}

__global__ void GrayscaleKernel(const unsigned char* input,
                                unsigned char* output,
                                int pixel_count) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= pixel_count) {
    return;
  }

  int base = idx * 3;
  unsigned char red = input[base];
  unsigned char green = input[base + 1];
  unsigned char blue = input[base + 2];

  unsigned char gray = static_cast<unsigned char>(
      0.299f * red + 0.587f * green + 0.114f * blue);

  output[base] = gray;
  output[base + 1] = gray;
  output[base + 2] = gray;
}

__global__ void InvertKernel(const unsigned char* input,
                             unsigned char* output,
                             int total_bytes) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_bytes) {
    return;
  }
  output[idx] = 255 - input[idx];
}

__global__ void BrightnessKernel(const unsigned char* input,
                                 unsigned char* output,
                                 int total_bytes,
                                 int brightness_value) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_bytes) {
    return;
  }
  output[idx] = ClampToByte(static_cast<int>(input[idx]) + brightness_value);
}

bool CheckCuda(cudaError_t status, const char* message) {
  if (status != cudaSuccess) {
    std::cerr << "CUDA Error: " << message << " - "
              << cudaGetErrorString(status) << "\n";
    return false;
  }
  return true;
}

}  // namespace

bool ProcessImageOnGpu(const Image& input,
                       Image* output,
                       FilterType filter_type,
                       int brightness_value) {
  if (output == nullptr || input.pixels.empty()) {
    return false;
  }

  *output = input;
  const int total_bytes = input.width * input.height * input.channels;
  const int pixel_count = input.width * input.height;

  unsigned char* device_input = nullptr;
  unsigned char* device_output = nullptr;

  if (!CheckCuda(cudaMalloc(&device_input, total_bytes),
                 "allocating device input")) {
    return false;
  }

  if (!CheckCuda(cudaMalloc(&device_output, total_bytes),
                 "allocating device output")) {
    cudaFree(device_input);
    return false;
  }

  if (!CheckCuda(cudaMemcpy(device_input,
                            input.pixels.data(),
                            total_bytes,
                            cudaMemcpyHostToDevice),
                 "copying input to GPU")) {
    cudaFree(device_input);
    cudaFree(device_output);
    return false;
  }

  const int threads_per_block = 256;

  if (filter_type == FilterType::kGrayscale) {
    int blocks = (pixel_count + threads_per_block - 1) / threads_per_block;
    GrayscaleKernel<<<blocks, threads_per_block>>>(device_input,
                                                   device_output,
                                                   pixel_count);
  } else if (filter_type == FilterType::kInvert) {
    int blocks = (total_bytes + threads_per_block - 1) / threads_per_block;
    InvertKernel<<<blocks, threads_per_block>>>(device_input,
                                                device_output,
                                                total_bytes);
  } else {
    int blocks = (total_bytes + threads_per_block - 1) / threads_per_block;
    BrightnessKernel<<<blocks, threads_per_block>>>(device_input,
                                                    device_output,
                                                    total_bytes,
                                                    brightness_value);
  }

  if (!CheckCuda(cudaGetLastError(), "launching CUDA kernel")) {
    cudaFree(device_input);
    cudaFree(device_output);
    return false;
  }

  if (!CheckCuda(cudaDeviceSynchronize(), "synchronizing CUDA device")) {
    cudaFree(device_input);
    cudaFree(device_output);
    return false;
  }

  output->pixels.resize(total_bytes);
  if (!CheckCuda(cudaMemcpy(output->pixels.data(),
                            device_output,
                            total_bytes,
                            cudaMemcpyDeviceToHost),
                 "copying output from GPU")) {
    cudaFree(device_input);
    cudaFree(device_output);
    return false;
  }

  cudaFree(device_input);
  cudaFree(device_output);
  return true;
}
