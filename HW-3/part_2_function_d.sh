#!/bin/bash

# Array of values to sweep
#SIZES=(4 8 12 16 20 24 28 32 36 40 44 48 52 56 60 64)
SIZES=(1 2 4 8)

for cy in "${SIZES[@]}"; do
    for cx in "${SIZES[@]}"; do
        nvcc -std=c++11 \
	-DPART_2_FUNCTION_D=TRUE \
	-DOPT_COARSEN_X=$cx \
	-DOPT_COARSEN_Y=$cy \
	-DOPT_BLOCK_W=16 \
	-DOPT_BLOCK_H=16 \
	-Xptxas -O3 -O3 -arch=sm_75 convolution.cu -o convolution_hw

        # Only run if compilation succeeded
        if [ $? -eq 0 ]; then
            ./convolution_hw
        else
            echo "Compilation failed for cx=$cx, cy=$cy"
        fi
    done
done

# nvcc -std=c++11 -DPART_1_FUNCTION_D=TRUE -DOPT_COARSEN_X=1 -DOPT_COARSEN_Y=1 -DOPT_BLOCK_W=16 -DOPT_BLOCK_H=16 -Xptxas -O3 -O3 -arch=sm_75 convolution.cu -o convolution_hw

