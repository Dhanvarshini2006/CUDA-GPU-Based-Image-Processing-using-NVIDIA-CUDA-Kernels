NVCC = nvcc
CXXFLAGS = -std=c++17 -O2 -Iinclude

TARGET = image_processor

SRC = src/main.cu src/image_io.cc src/cuda_kernels.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(CXXFLAGS) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET) *.o artifacts/*.ppm output.ppm bright.ppm
