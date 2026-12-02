#!/bin/bash

# Array of values to sweep
#SIZES=(4 8 12 16 20 24 28 32 36 40 44 48 52 56 60 64)
SIZES=(8 16 24 32 40 48 56 64)

for w in "${SIZES[@]}"; do
    for h in "${SIZES[@]}"; do
        nvcc -std=c++11 \
        -DPART_1_FUNCTION_D=TRUE \
        -DOPT_PAD=16 \
        -DOPT_COARSEN_X=1 \
        -DOPT_COARSEN_Y=1 \
        -DOPT_BLOCK_W=$w \
        -DOPT_BLOCK_H=$h \
        -Xptxas -O3 -O3 -arch=sm_75 convolution.cu -o convolution_hw

        # Only run if compilation succeeded
        if [ $? -eq 0 ]; then
            ./convolution_hw
        else
            echo "Compilation failed for W=$w, H=$h"
        fi
    done
done

# nvcc -std=c++11 -DPART_1_FUNCTION_D=TRUE -DOPT_COARSEN_X=1 -DOPT_COARSEN_Y=1 -DOPT_BLOCK_W=16 -DOPT_BLOCK_H=16 -Xptxas -O3 -O3 -arch=sm_75 convolution.cu -o convolution_hw

