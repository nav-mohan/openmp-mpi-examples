nvcc -std=c++11 -DPART_1_FUNCTION_A=TRUE -DOPT_COARSEN_X=1 -DOPT_COARSEN_Y=1 -DOPT_BLOCK_W=64 -DOPT_BLOCK_H=64 -Xptxas -O3 -O3 -arch=sm_75 convolution.cu -o convolution_hw && ./convolution_hw
