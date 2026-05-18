#include "image_io.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <string>

namespace {

void SkipComments(std::istream* input) {
  while (input->peek() == '#') {
    input->ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
}

}  // namespace

bool LoadPpmImage(const std::string& path, Image* image) {
  if (image == nullptr) {
    return false;
  }

  std::ifstream file(path, std::ios::binary);
  if (!file) {
    std::cerr << "Error: Could not open input image: " << path << "\n";
    return false;
  }

  std::string magic_number;
  file >> magic_number;
  if (magic_number != "P6") {
    std::cerr << "Error: Only binary PPM P6 format is supported.\n";
    return false;
  }

  SkipComments(&file);
  file >> image->width;
  SkipComments(&file);
  file >> image->height;
  SkipComments(&file);

  int max_value = 0;
  file >> max_value;
  file.ignore(1);

  if (max_value != 255 || image->width <= 0 || image->height <= 0) {
    std::cerr << "Error: Invalid PPM image metadata.\n";
    return false;
  }

  image->channels = 3;
  const int total_bytes = image->width * image->height * image->channels;
  image->pixels.resize(total_bytes);

  file.read(reinterpret_cast<char*>(image->pixels.data()), total_bytes);
  return file.good();
}

bool SavePpmImage(const std::string& path, const Image& image) {
  std::ofstream file(path, std::ios::binary);
  if (!file) {
    std::cerr << "Error: Could not open output image: " << path << "\n";
    return false;
  }

  file << "P6\n" << image.width << " " << image.height << "\n255\n";
  file.write(reinterpret_cast<const char*>(image.pixels.data()),
             image.pixels.size());
  return file.good();
}
