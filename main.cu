#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <cuda_runtime.h>

// Structure to hold simple image data
struct RawImage {
    int width;
    int height;
    std::vector<int> pixels;
};

// Error checking helper for CUDA calls
void checkCuda(cudaError_t result, const char* msg) {
    if (result != cudaSuccess) {
        std::cerr << "CUDA Error: " << msg << " - " << cudaGetErrorString(result) << std::endl;
        exit(EXIT_FAILURE);
    }
}

// CUDA Kernel: Inverts the RGB color values (255 - value)
__global__ void invertColorsKernel(int* d_input, int* d_output, int total_pixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_pixels) {
        d_output[idx] = 255 - d_input[idx];
    }
}

// Function: Generates a synthetic PPM image for testing
RawImage generateImage(int width, int height, int seed) {
    RawImage img;
    img.width = width;
    img.height = height;
    img.pixels.resize(width * height * 3);
    srand(seed);
    for (size_t i = 0; i < img.pixels.size(); ++i) {
        img.pixels[i] = rand() % 256;
    }
    return img;
}

// Function: Saves image to PPM format (viewable in most viewers)
void savePPM(const RawImage& img, const std::string& filename) {
    std::ofstream ofs(filename);
    ofs << "P3\n" << img.width << " " << img.height << "\n255\n";
    for (size_t i = 0; i < img.pixels.size(); ++i) {
        ofs << img.pixels[i] << " ";
        if ((i + 1) % (img.width * 3) == 0) ofs << "\n";
    }
    ofs.close();
}

// Function: Handles GPU memory allocation and kernel execution
void processOnGPU(RawImage& img) {
    int* d_in;
    int* d_out;
    size_t bytes = img.pixels.size() * sizeof(int);

    checkCuda(cudaMalloc(&d_in, bytes), "Malloc Input");
    checkCuda(cudaMalloc(&d_out, bytes), "Malloc Output");

    checkCuda(cudaMemcpy(d_in, img.pixels.data(), bytes, cudaMemcpyHostToDevice), "Memcpy H2D");

    int threads = 256;
    int blocks = (img.pixels.size() + threads - 1) / threads;
    invertColorsKernel<<<blocks, threads>>>(d_in, d_out, img.pixels.size());
    
    checkCuda(cudaDeviceSynchronize(), "Kernel Sync");
    checkCuda(cudaMemcpy(img.pixels.data(), d_out, bytes, cudaMemcpyDeviceToHost), "Memcpy D2H");

    cudaFree(d_in);
    cudaFree(d_out);
}

// Function: Main logic to process a batch of images
void runBatchProcessing(int count, int w, int h) {
    std::cout << "Starting Batch Processing of " << count << " images..." << std::endl;
    
    for (int i = 0; i < count; ++i) {
        std::cout << "Processing Image " << i << " [" << w << "x" << h << "]... ";
        
        RawImage img = generateImage(w, h, i);
        processOnGPU(img);
        
        std::string fname = "output_image_" + std::to_string(i) + ".ppm";
        savePPM(img, fname);
        
        std::cout << "Done. Saved to " << fname << std::endl;
    }
    std::cout << "Batch Processing Complete." << std::endl;
}

int main(int argc, char** argv) {
    int img_count = 5;
    int img_width = 256;
    int img_height = 256;

    // Simple CLI argument parsing
    if (argc >= 2) img_count = std::stoi(argv[1]);
    if (argc >= 4) {
        img_width = std::stoi(argv[2]);
        img_height = std::stoi(argv[3]);
    }

    runBatchProcessing(img_count, img_width, img_height);
    return 0;
}
