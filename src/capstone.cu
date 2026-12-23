// capstone.cu - GPU Image Enhancement Pipeline.
// CUDA Advanced Libraries (Johns Hopkins University) capstone project.
// Combines cuFFT, cuBLAS, Thrust and NPP on a single image pipeline.
// Author: Zhiyong Wei (John Ngai). Licensed under the Apache License 2.0.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cufft.h>
#include <cublas_v2.h>
#include <npp.h>
#include <nppi.h>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/extrema.h>
#include <thrust/host_vector.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#define CHECK_CUDA(call) do { cudaError_t err = (call); if (err != cudaSuccess) { std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); return 1; } } while (0)
#define CHECK_CUFFT(call) do { cufftResult r = (call); if (r != CUFFT_SUCCESS) { std::fprintf(stderr, "cuFFT error at %s:%d: %d\n", __FILE__, __LINE__, (int)r); return 1; } } while (0)
#define CHECK_CUBLAS(call) do { cublasStatus_t s = (call); if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, (int)s); return 1; } } while (0)

struct Options { std::string input; std::string output_dir; float noise_sigma; float cutoff; float sharpen; Options() : input("data/Lena.png"), output_dir("results"), noise_sigma(15.0f), cutoff(0.15f), sharpen(1.0f) {} };

static bool ParseOptions(int argc, char** argv, Options* options) { for (int i = 1; i < argc; ++i) { std::string arg = argv[i]; if ((arg == "-i" || arg == "--input") && i + 1 < argc) { options->input = argv[++i]; } else if ((arg == "-o" || arg == "--output-dir") && i + 1 < argc) { options->output_dir = argv[++i]; } else if ((arg == "--noise-sigma") && i + 1 < argc) { options->noise_sigma = static_cast<float>(std::atof(argv[++i])); } else if ((arg == "--cutoff") && i + 1 < argc) { options->cutoff = static_cast<float>(std::atof(argv[++i])); } else if ((arg == "--sharpen") && i + 1 < argc) { options->sharpen = static_cast<float>(std::atof(argv[++i])); } else if (arg == "-h" || arg == "--help") { std::printf("Usage: %s [-i input.png] [-o output_dir] [--noise-sigma N] [--cutoff F] [--sharpen S]\n", argv[0]); return false; } else { std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str()); return false; } } return true; }

// Deterministic pseudo-random generator (xorshift) for reproducible noise.
__device__ unsigned int XorShift(unsigned int state) { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }

// Adds zero-mean Gaussian noise (Box-Muller) to a float image.
__global__ void AddGaussianNoiseKernel(const float* input, float* output, int num_pixels, float sigma, unsigned int seed) { int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= num_pixels) return; unsigned int state = seed + 2654435761u * static_cast<unsigned int>(idx); float u1 = (XorShift(state) + 0.5f) / 4294967296.0f; float u2 = (XorShift(XorShift(state)) + 0.5f) / 4294967296.0f; float gaussian = sqrtf(-2.0f * logf(fmaxf(u1, 1e-6f))) * cosf(2.0f * 3.14159265f * u2); output[idx] = input[idx] + sigma * gaussian; }

// Applies a Gaussian low-pass mask to a 2D FFT spectrum (DC at index (0,0)).
__global__ void ApplyFrequencyMaskKernel(cufftComplex* spectrum, int width, int height, float cutoff) { int x = blockIdx.x * blockDim.x + threadIdx.x; int y = blockIdx.y * blockDim.y + threadIdx.y; if (x >= width || y >= height) return; int fx = (x <= width / 2) ? x : x - width; int fy = (y <= height / 2) ? y : y - height; float radius = sqrtf(static_cast<float>(fx * fx + fy * fy)) / (0.5f * static_cast<float>(width < height ? width : height)); float mask = expf(-(radius * radius) / (2.0f * cutoff * cutoff)); int idx = y * width + x; spectrum[idx].x *= mask; spectrum[idx].y *= mask; }

// Scales the inverse FFT result by 1/(W*H) and clamps it to [0, 255].
__global__ void ScaleAndClampKernel(const cufftComplex* input, float* output, int num_pixels, float scale) { int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= num_pixels) return; float value = input[idx].x * scale; output[idx] = fminf(fmaxf(value, 0.0f), 255.0f); }

// Builds the im2col matrix (9 x num_pixels) for a 3x3 convolution, edge-replicated.
__global__ void Im2ColKernel(const float* image, float* im2col, int width, int height) { int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= width * height) return; int x = idx % width; int y = idx / width; for (int ky = -1; ky <= 1; ++ky) { for (int kx = -1; kx <= 1; ++kx) { int sx = min(max(x + kx, 0), width - 1); int sy = min(max(y + ky, 0), height - 1); int row = (ky + 1) * 3 + (kx + 1); im2col[idx * 9 + row] = image[sy * width + sx]; } } }

// Reshapes the 1 x num_pixels GEMM output into an image and clamps it.
__global__ void ReshapeAndClampKernel(const float* gemm_output, float* image, int num_pixels) { int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= num_pixels) return; image[idx] = fminf(fmaxf(gemm_output[idx], 0.0f), 255.0f); }

// Converts a float image to 8-bit unsigned for PNG output and NPP input.
__global__ void FloatToUcharKernel(const float* input, unsigned char* output, int num_pixels) { int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= num_pixels) return; output[idx] = static_cast<unsigned char>(fminf(fmaxf(input[idx], 0.0f), 255.0f) + 0.5f); }

struct SquaredDiff { float mean; __host__ __device__ explicit SquaredDiff(float value) : mean(value) {} __host__ __device__ float operator()(float value) const { float diff = value - mean; return diff * diff; } };

struct ImageStats { float min_value; float max_value; float mean; float stddev; float median; ImageStats() : min_value(0), max_value(0), mean(0), stddev(0), median(0) {} };

// Computes min, max, mean, standard deviation and median with Thrust.
static bool ComputeThrustStats(const float* device_image, int num_pixels, ImageStats* stats) { thrust::device_ptr<const float> begin(device_image); thrust::device_ptr<const float> end(device_image + num_pixels); thrust::pair<thrust::device_ptr<const float>, thrust::device_ptr<const float> > extremes = thrust::minmax_element(begin, end); stats->min_value = *extremes.first; stats->max_value = *extremes.second; float sum = thrust::reduce(begin, end, 0.0f, thrust::plus<float>()); stats->mean = sum / static_cast<float>(num_pixels); thrust::device_vector<float> squared(num_pixels); thrust::transform(begin, end, squared.begin(), SquaredDiff(stats->mean)); float variance = thrust::reduce(squared.begin(), squared.end(), 0.0f, thrust::plus<float>()) / static_cast<float>(num_pixels); stats->stddev = sqrtf(variance); thrust::device_vector<float> sorted(begin, end); thrust::sort(sorted.begin(), sorted.end()); stats->median = sorted[num_pixels / 2]; return true; }

// Peak signal-to-noise ratio of a processed image against the original (host data).
static float ComputePsnr(const std::vector<unsigned char>& reference, const std::vector<unsigned char>& processed) { double squared_error = 0.0; for (size_t i = 0; i < reference.size(); ++i) { double diff = static_cast<double>(reference[i]) - static_cast<double>(processed[i]); squared_error += diff * diff; } double mse = squared_error / static_cast<double>(reference.size()); if (mse <= 0.0) return 99.0f; return static_cast<float>(10.0 * std::log10(255.0 * 255.0 / mse)); }

// Copies a float device image to host, converts to 8-bit and saves it as a PNG.
static bool SaveFloatImageAsPng(const float* device_image, int width, int height, const std::string& path, std::vector<unsigned char>* host_pixels) { int num_pixels = width * height; unsigned char* device_uchar = nullptr; cudaError_t err = cudaMalloc(&device_uchar, static_cast<size_t>(num_pixels)); if (err != cudaSuccess) return false; int block_size = 256; int grid_size = (num_pixels + block_size - 1) / block_size; FloatToUcharKernel<<<grid_size, block_size>>>(device_image, device_uchar, num_pixels); err = cudaDeviceSynchronize(); if (err != cudaSuccess) { cudaFree(device_uchar); return false; } host_pixels->resize(static_cast<size_t>(num_pixels)); err = cudaMemcpy(host_pixels->data(), device_uchar, static_cast<size_t>(num_pixels), cudaMemcpyDeviceToHost); cudaFree(device_uchar); if (err != cudaSuccess) return false; cv::Mat image(height, width, CV_8UC1, host_pixels->data()); return cv::imwrite(path, image); }

// Measures one pipeline stage with CUDA events and prints its duration.
static float ElapsedMs(cudaEvent_t start, cudaEvent_t stop) { float ms = 0.0f; cudaEventElapsedTime(&ms, start, stop); return ms; }

// Converts a real float image to a complex spectrum (imaginary part zero).
__global__ void FloatToComplexKernel(const float* input, cufftComplex* output, int num_pixels) { int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= num_pixels) return; output[idx].x = input[idx]; output[idx].y = 0.0f; }

int main(int argc, char** argv) { Options options; if (!ParseOptions(argc, argv, &options)) return 1; std::printf("GPU Image Enhancement Pipeline\nInput: %s\nOutput directory: %s\nNoise sigma: %.1f, FFT cutoff: %.3f, sharpen: %.2f\n", options.input.c_str(), options.output_dir.c_str(), options.noise_sigma, options.cutoff, options.sharpen); cv::Mat gray = cv::imread(options.input, cv::IMREAD_GRAYSCALE); if (gray.empty()) { std::fprintf(stderr, "Failed to load image: %s\n", options.input.c_str()); return 1; } int width = gray.cols; int height = gray.rows; int num_pixels = width * height; std::printf("Image: %d x %d (%d pixels)\n", width, height, num_pixels); std::string mkdir_command = "mkdir -p " + options.output_dir; if (std::system(mkdir_command.c_str()) != 0) { std::fprintf(stderr, "Failed to create output directory.\n"); return 1; }

  float* d_original = nullptr; float* d_noisy = nullptr; float* d_denoised = nullptr; float* d_sharpened = nullptr; cufftComplex* d_spectrum = nullptr; float* d_im2col = nullptr; float* d_gemm = nullptr; unsigned char* d_noisy_uchar = nullptr; unsigned char* d_blurred_uchar = nullptr; std::vector<float> h_float(static_cast<size_t>(num_pixels)); for (int i = 0; i < num_pixels; ++i) h_float[static_cast<size_t>(i)] = static_cast<float>(gray.data[i]); CHECK_CUDA(cudaMalloc(&d_original, sizeof(float) * static_cast<size_t>(num_pixels))); CHECK_CUDA(cudaMalloc(&d_noisy, sizeof(float) * static_cast<size_t>(num_pixels))); CHECK_CUDA(cudaMalloc(&d_denoised, sizeof(float) * static_cast<size_t>(num_pixels))); CHECK_CUDA(cudaMalloc(&d_sharpened, sizeof(float) * static_cast<size_t>(num_pixels))); CHECK_CUDA(cudaMalloc(&d_spectrum, sizeof(cufftComplex) * static_cast<size_t>(num_pixels))); CHECK_CUDA(cudaMalloc(&d_im2col, sizeof(float) * 9 * static_cast<size_t>(num_pixels))); CHECK_CUDA(cudaMalloc(&d_gemm, sizeof(float) * static_cast<size_t>(num_pixels))); CHECK_CUDA(cudaMalloc(&d_noisy_uchar, static_cast<size_t>(num_pixels))); CHECK_CUDA(cudaMalloc(&d_blurred_uchar, static_cast<size_t>(num_pixels))); CHECK_CUDA(cudaMemcpy(d_original, h_float.data(), sizeof(float) * static_cast<size_t>(num_pixels), cudaMemcpyHostToDevice));

  cudaEvent_t start = nullptr; cudaEvent_t stop = nullptr; CHECK_CUDA(cudaEventCreate(&start)); CHECK_CUDA(cudaEventCreate(&stop)); int block_size = 256; int grid_size = (num_pixels + block_size - 1) / block_size; float noise_ms = 0.0f; float fft_ms = 0.0f; float cublas_ms = 0.0f; float npp_ms = 0.0f; float thrust_ms = 0.0f;

  // Stage 1: add synthetic Gaussian noise with a custom CUDA kernel.
  CHECK_CUDA(cudaEventRecord(start)); AddGaussianNoiseKernel<<<grid_size, block_size>>>(d_original, d_noisy, num_pixels, options.noise_sigma, 12345u); CHECK_CUDA(cudaEventRecord(stop)); CHECK_CUDA(cudaEventSynchronize(stop)); noise_ms = ElapsedMs(start, stop); std::vector<unsigned char> noisy_pixels; if (!SaveFloatImageAsPng(d_noisy, width, height, options.output_dir + "/noisy.png", &noisy_pixels)) { std::fprintf(stderr, "Failed to save noisy.png\n"); return 1; }

  // Stage 2: denoise with cuFFT - forward transform, Gaussian low-pass, inverse.
  cufftHandle plan; CHECK_CUFFT(cufftPlan2d(&plan, height, width, CUFFT_C2C)); CHECK_CUDA(cudaEventRecord(start)); FloatToComplexKernel<<<grid_size, block_size>>>(d_noisy, d_spectrum, num_pixels); CHECK_CUFFT(cufftExecC2C(plan, d_spectrum, d_spectrum, CUFFT_FORWARD)); dim3 mask_block(16, 16); dim3 mask_grid((width + 15) / 16, (height + 15) / 16); ApplyFrequencyMaskKernel<<<mask_grid, mask_block>>>(d_spectrum, width, height, options.cutoff); CHECK_CUFFT(cufftExecC2C(plan, d_spectrum, d_spectrum, CUFFT_INVERSE)); ScaleAndClampKernel<<<grid_size, block_size>>>(d_spectrum, d_denoised, num_pixels, 1.0f / static_cast<float>(num_pixels)); CHECK_CUDA(cudaEventRecord(stop)); CHECK_CUDA(cudaEventSynchronize(stop)); fft_ms = ElapsedMs(start, stop); std::vector<unsigned char> denoised_pixels; if (!SaveFloatImageAsPng(d_denoised, width, height, options.output_dir + "/denoised.png", &denoised_pixels)) { std::fprintf(stderr, "Failed to save denoised.png\n"); return 1; } CHECK_CUFFT(cufftDestroy(plan));

  // Stage 3: sharpen with cuBLAS - 3x3 convolution as im2col + SGEMM.
  cublasHandle_t cublas_handle; if (cublasCreate(&cublas_handle) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "Failed to create cuBLAS handle.\n"); return 1; } float h_kernel[9] = {0.0f, -options.sharpen, 0.0f, -options.sharpen, 1.0f + 4.0f * options.sharpen, -options.sharpen, 0.0f, -options.sharpen, 0.0f}; float* d_kernel = nullptr; CHECK_CUDA(cudaMalloc(&d_kernel, sizeof(float) * 9)); CHECK_CUDA(cudaMemcpy(d_kernel, h_kernel, sizeof(float) * 9, cudaMemcpyHostToDevice)); CHECK_CUDA(cudaEventRecord(start)); Im2ColKernel<<<grid_size, block_size>>>(d_denoised, d_im2col, width, height); float alpha = 1.0f; float beta = 0.0f; CHECK_CUBLAS(cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, num_pixels, 9, &alpha, d_kernel, 1, d_im2col, 9, &beta, d_gemm, 1)); ReshapeAndClampKernel<<<grid_size, block_size>>>(d_gemm, d_sharpened, num_pixels); CHECK_CUDA(cudaEventRecord(stop)); CHECK_CUDA(cudaEventSynchronize(stop)); cublas_ms = ElapsedMs(start, stop); std::vector<unsigned char> sharpened_pixels; if (!SaveFloatImageAsPng(d_sharpened, width, height, options.output_dir + "/sharpened.png", &sharpened_pixels)) { std::fprintf(stderr, "Failed to save sharpened.png\n"); return 1; } CHECK_CUDA(cudaFree(d_kernel)); if (cublasDestroy(cublas_handle) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "Failed to destroy cuBLAS handle.\n"); return 1; }

  // Stage 4: NPP box blur of the noisy image as a classical baseline.
  FloatToUcharKernel<<<grid_size, block_size>>>(d_noisy, d_noisy_uchar, num_pixels); CHECK_CUDA(cudaDeviceSynchronize()); NppiSize roi; roi.width = width; roi.height = height; NppiSize mask; mask.width = 3; mask.height = 3; NppiPoint anchor; anchor.x = 1; anchor.y = 1; NppStatus warmup = nppiFilterBox_8u_C1R(d_noisy_uchar, width, d_blurred_uchar, width, roi, mask, anchor); if (warmup != NPP_SUCCESS) { std::fprintf(stderr, "NPP warm-up failed: %d\n", (int)warmup); return 1; } CHECK_CUDA(cudaEventRecord(start)); NppStatus npp_status = nppiFilterBox_8u_C1R(d_noisy_uchar, width, d_blurred_uchar, width, roi, mask, anchor); if (npp_status != NPP_SUCCESS) { std::fprintf(stderr, "NPP box filter failed: %d\n", (int)npp_status); return 1; } CHECK_CUDA(cudaEventRecord(stop)); CHECK_CUDA(cudaEventSynchronize(stop)); npp_ms = ElapsedMs(start, stop); std::vector<unsigned char> blurred_pixels(static_cast<size_t>(num_pixels)); CHECK_CUDA(cudaMemcpy(blurred_pixels.data(), d_blurred_uchar, static_cast<size_t>(num_pixels), cudaMemcpyDeviceToHost)); cv::Mat blurred_image(height, width, CV_8UC1, blurred_pixels.data()); if (!cv::imwrite(options.output_dir + "/box_blurred.png", blurred_image)) { std::fprintf(stderr, "Failed to save box_blurred.png\n"); return 1; }

  // Stage 5: Thrust statistics, PSNR against the original, and a metrics CSV.
  std::vector<unsigned char> original_pixels(gray.data, gray.data + num_pixels); CHECK_CUDA(cudaEventRecord(start)); ImageStats original_stats; ImageStats noisy_stats; ImageStats denoised_stats; ImageStats sharpened_stats; if (!ComputeThrustStats(d_original, num_pixels, &original_stats)) return 1; if (!ComputeThrustStats(d_noisy, num_pixels, &noisy_stats)) return 1; if (!ComputeThrustStats(d_denoised, num_pixels, &denoised_stats)) return 1; if (!ComputeThrustStats(d_sharpened, num_pixels, &sharpened_stats)) return 1; CHECK_CUDA(cudaEventRecord(stop)); CHECK_CUDA(cudaEventSynchronize(stop)); thrust_ms = ElapsedMs(start, stop); ImageStats blurred_stats; blurred_stats.min_value = 255.0f; blurred_stats.max_value = 0.0f; double blurred_sum = 0.0; for (int i = 0; i < num_pixels; ++i) { float value = static_cast<float>(blurred_pixels[static_cast<size_t>(i)]); blurred_stats.min_value = std::min(blurred_stats.min_value, value); blurred_stats.max_value = std::max(blurred_stats.max_value, value); blurred_sum += value; } blurred_stats.mean = static_cast<float>(blurred_sum / num_pixels); double blurred_variance = 0.0; for (int i = 0; i < num_pixels; ++i) { double diff = static_cast<double>(blurred_pixels[static_cast<size_t>(i)]) - blurred_stats.mean; blurred_variance += diff * diff; } blurred_stats.stddev = static_cast<float>(std::sqrt(blurred_variance / num_pixels)); std::vector<unsigned char> blurred_sorted = blurred_pixels; std::sort(blurred_sorted.begin(), blurred_sorted.end()); blurred_stats.median = static_cast<float>(blurred_sorted[static_cast<size_t>(num_pixels / 2)]); float noisy_psnr = ComputePsnr(original_pixels, noisy_pixels); float denoised_psnr = ComputePsnr(original_pixels, denoised_pixels); float sharpened_psnr = ComputePsnr(original_pixels, sharpened_pixels); float blurred_psnr = ComputePsnr(original_pixels, blurred_pixels);

  FILE* csv = std::fopen((options.output_dir + "/metrics.csv").c_str(), "w"); if (csv == nullptr) { std::fprintf(stderr, "Failed to write metrics.csv\n"); return 1; } std::fprintf(csv, "stage,time_ms,psnr_db,mean,stddev,min,max,median\n"); std::fprintf(csv, "original,0.000,-,%.4f,%.4f,%.1f,%.1f,%.1f\n", original_stats.mean, original_stats.stddev, original_stats.min_value, original_stats.max_value, original_stats.median); std::fprintf(csv, "noisy,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f\n", noise_ms, noisy_psnr, noisy_stats.mean, noisy_stats.stddev, noisy_stats.min_value, noisy_stats.max_value, noisy_stats.median); std::fprintf(csv, "denoised_fft,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f\n", fft_ms, denoised_psnr, denoised_stats.mean, denoised_stats.stddev, denoised_stats.min_value, denoised_stats.max_value, denoised_stats.median); std::fprintf(csv, "sharpened_cublas,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f\n", cublas_ms, sharpened_psnr, sharpened_stats.mean, sharpened_stats.stddev, sharpened_stats.min_value, sharpened_stats.max_value, sharpened_stats.median); std::fprintf(csv, "box_blurred_npp,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f\n", npp_ms, blurred_psnr, blurred_stats.mean, blurred_stats.stddev, blurred_stats.min_value, blurred_stats.max_value, blurred_stats.median); std::fprintf(csv, "thrust_stats,%.4f,-,-,-,-,-,-\n", thrust_ms); std::fclose(csv);

  std::printf("Stage timings (ms): noise %.4f, cuFFT denoise %.4f, cuBLAS sharpen %.4f, NPP blur %.4f, Thrust stats %.4f\n", noise_ms, fft_ms, cublas_ms, npp_ms, thrust_ms); std::printf("PSNR vs original (dB): noisy %.2f, denoised %.2f, sharpened %.2f, box blurred %.2f\n", noisy_psnr, denoised_psnr, sharpened_psnr, blurred_psnr); std::printf("Denoised image: mean %.2f, stddev %.2f, min %.1f, max %.1f, median %.1f\n", denoised_stats.mean, denoised_stats.stddev, denoised_stats.min_value, denoised_stats.max_value, denoised_stats.median); std::printf("Outputs written to %s: noisy.png, denoised.png, sharpened.png, box_blurred.png, metrics.csv\n", options.output_dir.c_str());

  cudaFree(d_original); cudaFree(d_noisy); cudaFree(d_denoised); cudaFree(d_sharpened); cudaFree(d_spectrum); cudaFree(d_im2col); cudaFree(d_gemm); cudaFree(d_noisy_uchar); cudaFree(d_blurred_uchar); cudaEventDestroy(start); cudaEventDestroy(stop); std::printf("Done.\n"); return 0; }
