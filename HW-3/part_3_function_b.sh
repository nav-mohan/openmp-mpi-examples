#!/bin/bash

# Array of values to sweep
#SIZES=(4 8 12 16 20 24 28 32 36 40 44 48 52 56 60 64)
SIZES=(24 32)

for w in "${SIZES[@]}"; do
    nvcc -std=c++11 \
    -DPART_3_FUNCTION_B=TRUE \
    -DIN_TILE_DIM=$w \
    -Xptxas -O3 -O3 -arch=sm_75 convolution.cu -o convolution_hw

    # Only run if compilation succeeded
    if [ $? -eq 0 ]; then
        ./convolution_hw
    else
        echo "Compilation failed for W=$w, H=$h"
    fi
done


