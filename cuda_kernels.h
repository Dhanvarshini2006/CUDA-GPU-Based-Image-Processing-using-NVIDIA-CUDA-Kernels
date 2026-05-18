#include <chrono>
#include <iostream>
#include <string>

#include "cuda_kernels.h"
#include "image_io.h"

namespace {

void PrintUsage() {
  std::cout << "Usage:\n"
            << "./image_processor --input input.ppm --output output.ppm "
            << "--filter grayscale|invert|brightness [--value number]\n";
}

bool ParseFilter(const std::string& name, FilterType* filter_type) {
  if (name == "grayscale") {
    *filter_type = FilterType::kGrayscale;
    return true;
  }
  if (name == "invert") {
    *filter_type = FilterType::kInvert;
    return true;
  }
  if (name == "brightness") {
    *filter_type = FilterType::kBrightness;
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  std::string input_path;
  std::string output_path;
  std::string filter_name;
  int brightness_value = 0;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--input" && i + 1 < argc) {
      input_path = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      output_path = argv[++i];
    } else if (arg == "--filter" && i + 1 < argc) {
      filter_name = argv[++i];
    } else if (arg == "--value" && i + 1 < argc) {
      brightness_value = std::stoi(argv[++i]);
    } else {
      PrintUsage();
      return 1;
    }
  }

  if (input_path.empty() || output_path.empty() || filter_name.empty()) {
    PrintUsage();
    return 1;
  }

  FilterType filter_type;
  if (!ParseFilter(filter_name, &filter_type)) {
    std::cerr << "Error: Unsupported filter type.\n";
    PrintUsage();
    return 1;
  }

  Image input_image;
  if (!LoadPpmImage(input_path, &input_image)) {
    return 1;
  }

  Image output_image;
  auto start_time = std::chrono::high_resolution_clock::now();

  if (!ProcessImageOnGpu(input_image,
                         &output_image,
                         filter_type,
                         brightness_value)) {
    return 1;
  }

  auto end_time = std::chrono::high_resolution_clock::now();
  auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      end_time - start_time).count();

  if (!SavePpmImage(output_path, output_image)) {
    return 1;
  }

  std::cout << "CUDA image processing completed successfully.\n";
  std::cout << "Input: " << input_path << "\n";
  std::cout << "Output: " << output_path << "\n";
  std::cout << "Filter: " << filter_name << "\n";
  std::cout << "Image size: " << input_image.width << "x"
            << input_image.height << "\n";
  std::cout << "Execution time: " << elapsed_ms << " ms\n";

  return 0;
}
