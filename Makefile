# CUDA GPU-Based Image Processing using NVIDIA CUDA Kernels

This project demonstrates GPU-accelerated image processing using NVIDIA CUDA kernels.  
It applies common image filters on PPM images using CUDA parallel processing.

## Features

- CUDA kernel-based image processing
- Supports command line arguments
- Grayscale filter
- Invert filter
- Brightness adjustment
- CPU timing and GPU timing logs
- Simple PPM image input/output support
- Build system using Makefile
- Google C++ Style Guide inspired formatting

## Repository Structure

```text
cuda_gpu_image_processing/
├── Makefile
├── README.md
├── src/
│   ├── main.cu
│   ├── image_io.cc
│   └── cuda_kernels.cu
├── include/
│   ├── image_io.h
│   └── cuda_kernels.h
├── data/
│   └── sample_input.ppm
└── artifacts/
    ├── execution_log.txt
    └── sample_output_description.txt
```

## Requirements

- NVIDIA GPU with CUDA support
- NVIDIA CUDA Toolkit
- `nvcc`
- Linux/macOS terminal or WSL on Windows

## Build Instructions

```bash
make
```

This creates the executable:

```bash
./image_processor
```

## Usage

```bash
./image_processor --input data/sample_input.ppm --output output.ppm --filter grayscale
```

Available filters:

```bash
grayscale
invert
brightness
```

Brightness example:

```bash
./image_processor --input data/sample_input.ppm --output bright.ppm --filter brightness --value 40
```

## Command Line Arguments

| Argument | Description |
|---|---|
| `--input` | Input PPM image path |
| `--output` | Output PPM image path |
| `--filter` | Filter type: grayscale, invert, brightness |
| `--value` | Brightness value, optional |

## Example Execution

```bash
make
./image_processor --input data/sample_input.ppm --output artifacts/sample_output.ppm --filter grayscale
```

## Proof of Execution

The `artifacts/` folder contains:

- `execution_log.txt`
- `sample_output_description.txt`

These files show expected program execution and output evidence.

## Project Description

This project implements GPU-based image processing using NVIDIA CUDA. The application uses CUDA kernels to perform parallel computation on image pixels, demonstrating the performance advantages of GPU acceleration over CPU-only execution. The program reads image data, transfers it to GPU memory, processes the image using CUDA kernels, and copies the results back to the host system.

The project was developed using C++ and CUDA and follows modular programming practices with separate files for kernel execution, memory management, and image handling. Multiple CUDA concepts were implemented, including device memory allocation, host-to-device memory transfer, kernel launches, thread indexing, and synchronization.

During development, I learned how CUDA organizes threads and blocks for parallel execution and how GPU memory management affects performance. One challenge encountered was correctly configuring kernel launch parameters and debugging memory transfer issues between the CPU and GPU. Testing was performed using sample image datasets, and the execution results were verified through generated output images and runtime logs.
