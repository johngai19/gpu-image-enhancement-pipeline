#!/bin/bash
# Builds and runs the GPU Image Enhancement Pipeline capstone project.
# Usage: ./run.sh
set -e
cd "$(dirname "$0")"
make clean build
mkdir -p results
./bin/capstone -i data/Lena.png -o results --noise-sigma 15 --cutoff 0.15 --sharpen 1.0 2>&1 | tee results/run_log.txt
