# GPU Image Enhancement Pipeline

Capstone project for **CUDA Advanced Libraries** (Johns Hopkins University, GPU Programming Specialization). A single CUDA C++ program that runs a grayscale image through four GPU libraries taught in the course, and measures each stage.

## What it does

The program takes a grayscale image (default `data/Lena.png`, 1666 x 1250), adds synthetic Gaussian noise, and then enhances it in three GPU stages:

| Stage | Library | Operation |
| --- | --- | --- |
| 1 | Custom CUDA kernel | Adds zero-mean Gaussian noise (Box-Muller, deterministic seed) |
| 2 | cuFFT | Frequency-domain denoising: forward 2D FFT, Gaussian low-pass mask, inverse FFT |
| 3 | cuBLAS | Sharpening: 3x3 convolution implemented as im2col + SGEMM |
| 4 | NPP | 3x3 box blur of the noisy image as a classical denoising baseline |
| 5 | Thrust | Per-stage statistics: min, max, mean, standard deviation, median |

Image input and output use OpenCV (`cv::imread` / `cv::imwrite`). Peak signal-to-noise ratio (PSNR) against the original is computed for every stage.

## Results (NVIDIA L4, CUDA 11.3, Lena 1666 x 1250)

| Stage | Time (ms) | PSNR vs original (dB) | Mean | Stddev |
| --- | --- | --- | --- | --- |
| original | - | - | 101.47 | 56.19 |
| noisy | 0.025 | 24.69 | 101.47 | 58.14 |
| denoised (cuFFT) | 0.531 | 27.05 | 101.47 | 54.08 |
| sharpened (cuBLAS) | 0.867 | 27.72 | 101.47 | 54.39 |
| box blurred (NPP) | 0.027 | 30.70 | 100.99 | 55.47 |

The cuFFT low-pass filter recovers 2.36 dB of PSNR from the noisy image, and the cuBLAS sharpening step adds a further 0.67 dB. The NPP box blur reaches the highest PSNR (30.70 dB) because a 3x3 average is a strong Gaussian-noise suppressor, at the cost of fine detail. All outputs are in `results/`: `noisy.png`, `denoised.png`, `sharpened.png`, `box_blurred.png`, `metrics.csv`, `run_log.txt`.

## Build and run

Prerequisites: CUDA toolkit 11.3 or later (nvcc), cuFFT, cuBLAS, NPP, Thrust (shipped with the CUDA toolkit) and OpenCV 4 (C++ headers and `pkg-config opencv4`). A CUDA-capable GPU is required.

```bash
./run.sh            # make clean build, then run with default arguments
```

Or build and run manually:

```bash
make build
./bin/capstone -i data/Lena.png -o results --noise-sigma 15 --cutoff 0.15 --sharpen 1.0
```

### Command-line arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `-i`, `--input` | `data/Lena.png` | Input grayscale image (any size, read with OpenCV) |
| `-o`, `--output-dir` | `results` | Directory for the output PNGs and `metrics.csv` |
| `--noise-sigma` | `15` | Standard deviation of the added Gaussian noise |
| `--cutoff` | `0.15` | Gaussian low-pass cut-off in the frequency domain (fraction of Nyquist) |
| `--sharpen` | `1.0` | Sharpening strength; the 3x3 kernel is `[0,-s,0;-s,1+4s,-s;0,-s,0]` |
| `-h`, `--help` | | Print usage |

## Project structure

```
.
├── src/capstone.cu        # the whole pipeline (main program)
├── Makefile               # nvcc build: links cuFFT, cuBLAS, NPP and OpenCV
├── run.sh                 # build + run with default arguments, logs to results/run_log.txt
├── data/                  # test image (Lena.png) ships with the Coursera lab template and is not committed; place any grayscale PNG here as Lena.png
├── results/               # generated outputs: 4 PNGs, metrics.csv, run_log.txt
├── docs/presentation.html # slide deck presenting the project (see below)
├── INSTALL                # installation notes
└── LICENSE                # Apache License 2.0
```

## Presentation

`docs/presentation.html` is a self-contained slide deck (7 slides) that presents the project: the problem, the pipeline, how each library is used, the measured results and how to reproduce them. It is the project demonstration for the capstone submission. A screen-recorded video was not available in the lab environment, so the presentation is a slide deck rather than a video.

## Notes

- The noise is deterministic (fixed seed), so repeated runs give identical PSNR values.
- The NPP stage is warmed up once before timing, because the first NPP call in a process includes library initialisation (about 400 ms) and would otherwise dominate the measurement.
- `thrust_stats` in `metrics.csv` is the time spent computing all Thrust statistics for the four float images.
- Code follows the Google C++ Style Guide (two-space indent, `CamelCase` types, `snake_case` functions and variables, comments on every non-trivial step).

## License

Apache License 2.0 (see `LICENSE`).
