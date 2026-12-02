#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(err__));           \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

#ifndef OPT_PAD
    #define OPT_PAD 0
#endif

#ifndef WARMUP_ITERS
    #define WARMUP_ITERS 10 
#endif

#ifndef TIMED_ITERS
    #define TIMED_ITERS 20 
#endif

#ifndef FILTER_RADIUS
    #define FILTER_RADIUS 8
#endif 

#ifndef FILTER_DIAM
    #define FILTER_DIAM   (2 * FILTER_RADIUS + 1)
#endif

#ifndef IN_TILE_DIM
    #define IN_TILE_DIM   32
#endif

#ifndef OUT_TILE_DIM
    #define OUT_TILE_DIM  (IN_TILE_DIM - 2 * FILTER_RADIUS)
#endif

#ifndef TILE_DIM
    #define TILE_DIM      32
#endif

#ifndef OPT_BLOCK_W
    #define OPT_BLOCK_W   16
#endif

#ifndef OPT_BLOCK_H
    #define OPT_BLOCK_H   16
#endif

#ifndef OPT_COARSEN_X
    #define OPT_COARSEN_X 4
#endif

#ifndef OPT_COARSEN_Y
    #define OPT_COARSEN_Y 4
#endif


// Tile size including halo
#ifndef OPT_TILE_W
    #define OPT_TILE_W (OPT_BLOCK_W * OPT_COARSEN_X + 2 * FILTER_RADIUS)
#endif

#ifndef OPT_TILE_H
    #define OPT_TILE_H (OPT_BLOCK_H * OPT_COARSEN_Y + 2 * FILTER_RADIUS)
#endif


// heavily cached __constant__ memory. read by all threads within a warp
__constant__ float d_F[FILTER_DIAM * FILTER_DIAM];


// each thread computes for one output P[row,col] with N[row,col] as the center
// each thread reads in teh same filter input d_F[fr,fc]
// each thread reads multiple values of N, centered around N[row,col]. 
// neighboring threads read many of the same values from N. 
//  nearest-neighboring threads read 2r*(2r + 1) of the same values from N where r is filter radius
__global__
void function_a(const float *N, float *P, int width, int height)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= height || col >= width) return;

    float sum = 0.0f;

    for (int fr = 0; fr < FILTER_DIAM; fr++) {
        for (int fc = 0; fc < FILTER_DIAM; fc++) {
            int r = row - FILTER_RADIUS + fr;
            int c = col - FILTER_RADIUS + fc;

            if (r >= 0 && r < height && c >= 0 && c < width)
                sum += d_F[fr * FILTER_DIAM + fc] * N[r * width + c];
        }
    }

    P[row * width + col] = sum;
}





// each block is split into IN_TILE_DIM^2 threads 
    // ecah thread writes to 1 number in P
    // 1024 - IN_TILE_DIM^2 threads are idle 
// each block writes to OUT_TILE_DIM^2 numbers in P
// to make that output, ecah blcok needs IN_TILE_DIM^2 numbers from N 
// neighboring entries of P share 2r*(2r+1) entries of N 
    // thats what this method is trying to capitalize on
    // each thread loads one number from N into a __shared__ tile
    // this avoids repeated loads from global memory of N 
    // and instead relies on block-local memory (__shared__) of tile 
__global__
void function_b(const float *N, float *P, int width, int height)
{
    // shared between all threads in a block
    __shared__ float tile[IN_TILE_DIM][IN_TILE_DIM];

    // this thread writes to P[global_row,global_col]
    int global_col = blockIdx.x * OUT_TILE_DIM + threadIdx.x - FILTER_RADIUS;
    int global_row = blockIdx.y * OUT_TILE_DIM + threadIdx.y - FILTER_RADIUS;

    // each thread is responsible for loading ONE number into the 
    // __shared__ tile and its the number that it needs right now 
    if (global_row >= 0 && global_row < height &&
        global_col >= 0 && global_col < width)
        tile[threadIdx.y][threadIdx.x] =
            N[global_row * width + global_col];
    else 
        tile[threadIdx.y][threadIdx.x] = 0.0f; // zero-padding if out-of-bounds

    __syncthreads(); 
    // ensure that all threads within a block synchronize here
    // they've all finished loading IN_TILE_DIM^2 numbers from N that they need 
    // each thread loads just one number but that number is required by atleast 1 
    // other threads and atmost (2r+1)^2 other threads. corner tiles are needed by 1. 
    // center tiles are needed by (2r+1)^2. tile[0][0] is used by only thread[r][r]. 
    // tile[r][r] is used by (2r+1)^2 other threads. REMEMBER: OUT_TILE_DIM is not a free 
    // choice and OUT_TILE_DIM < IN_TILE_DIM. the thread[0][0] does not do any 
    // computation. it only loads an element. each ACTIVE-THREAD reads (2r+1)^2 values. 
    // threads within a block can access __shared__ variable. 
    // all threads within this block handle this 32x32 INPUT --> 16x16 OUTPUT 

    // each thread starts from a different center N[i,j]
    // except now we read N[i,j] from the __shared__ tile object 
    // tile[tRow+r,tCol+r] is the center for this thread 
    // trow,tcol is the bottom left index of tile and we start looping from there
    int tCol = threadIdx.x - FILTER_RADIUS;
    int tRow = threadIdx.y - FILTER_RADIUS;

    // thread[0][0] fails this condition -- it does not compute. only loads tile[0][0]
    if (tCol >= 0 && tCol < OUT_TILE_DIM &&
        tRow >= 0 && tRow < OUT_TILE_DIM &&
        global_row >= 0 && global_row < height &&
        global_col >= 0 && global_col < width)
    {
        float sum = 0.0f;
        
        // standard aggregation, except now we fetch N[i,j] from the __shared__ tile object that we populated earlier above
        for (int fr = 0; fr < FILTER_DIAM; fr++)
            for (int fc = 0; fc < FILTER_DIAM; fc++)
                sum += d_F[fr*FILTER_DIAM + fc] *
                       tile[tRow + fr][tCol + fc];

        P[global_row * width + global_col] = sum;
    }
}

__global__
void function_c(const float *N, float *P, int width, int height)
{
    __shared__ float tile[TILE_DIM][TILE_DIM];

    // this thread is responsible for calculation P[row,col]
    int col = blockIdx.x * TILE_DIM + threadIdx.x;
    int row = blockIdx.y * TILE_DIM + threadIdx.y;

    if (row < height && col < width)
        tile[threadIdx.y][threadIdx.x] = N[row * width + col];
    else
        tile[threadIdx.y][threadIdx.x] = 0.0f;

    __syncthreads(); // the block has loaded TILE_DIM^2 numbers 

    if (row >= height || col >= width) return;

    float sum = 0.0f;

    // fr,fc iterates over the filter d_F 
    for (int fr = 0; fr < FILTER_DIAM; fr++) {
        for (int fc = 0; fc < FILTER_DIAM; fc++) {

            // N[r,c] is the global index of input N
            int c = col - FILTER_RADIUS + fc;
            int r = row - FILTER_RADIUS + fr;

            float val = 0.0f;

            // scol,srow is the __shared__ tile index. 
            // tile[srow,scol] = N[r,c] if srow < TILE_DIM,scol < TILE_DIM
            int sCol = threadIdx.x - FILTER_RADIUS + fc;
            int sRow = threadIdx.y - FILTER_RADIUS + fr;

            if (sRow >= 0 && sRow < TILE_DIM &&
                sCol >= 0 && sCol < TILE_DIM)
                val = tile[sRow][sCol]; // read from the shared tile 
            else if (r >= 0 && r < height && c >= 0 && c < width)
                val = N[r * width + c]; // read from the global N

            if (r >= 0 && r < height && c >= 0 && c < width)
                sum += d_F[fr * FILTER_DIAM + fc] * val;
        }
    }

    P[row * width + col] = sum;
}


__global__
void function_d(const float *N, float *P, int width, int height)
{
    // __shared__ float tile[OPT_TILE_H][OPT_TILE_W];
    __shared__ float tile[OPT_TILE_H][OPT_TILE_W + OPT_PAD];


    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int out_x_base = blockIdx.x * (OPT_BLOCK_W * OPT_COARSEN_X);
    int out_y_base = blockIdx.y * (OPT_BLOCK_H * OPT_COARSEN_Y);


    int tile_y;
    for (tile_y = ty; tile_y < OPT_TILE_H; tile_y += OPT_BLOCK_H) {

        int in_y = out_y_base + tile_y - FILTER_RADIUS;
        int y_in = (in_y >= 0 && in_y < height);

        int tile_x;
        for (tile_x = tx; tile_x < OPT_TILE_W; tile_x += OPT_BLOCK_W) {

            int in_x = out_x_base + tile_x - FILTER_RADIUS;

            float val = 0.0f;
            if (y_in && in_x >= 0 && in_x < width)
                val = N[in_y * width + in_x];

            tile[tile_y][tile_x] = val;
        }
    }

    __syncthreads();

    int out_local_y0 = ty * OPT_COARSEN_Y;
    int out_local_x0 = tx * OPT_COARSEN_X;

    int oy;
    for (oy = 0; oy < OPT_COARSEN_Y; oy++) {

        int out_y = out_y_base + out_local_y0 + oy;
        if (out_y >= height) continue;

        int tile_y0 = out_local_y0 + oy;

        int ox;
        for (ox = 0; ox < OPT_COARSEN_X; ox++) {

            int out_x = out_x_base + out_local_x0 + ox;
            if (out_x >= width) continue;

            int tile_x0 = out_local_x0 + ox;

            float sum = 0.0f;

            int ky;
            for (ky = 0; ky < FILTER_DIAM; ky++) {

                int ty_idx = tile_y0 + ky;

                int kx;
                for (kx = 0; kx < FILTER_DIAM; kx++) {
                    int tx_idx = tile_x0 + kx;

                    sum += d_F[ky * FILTER_DIAM + kx] *
                           tile[ty_idx][tx_idx];
                }
            }

            P[out_y * width + out_x] = sum;
        }
    }
}

typedef void (*kernel_ptr)(const float*, float*, int, int);

float benchmark_kernel(const char* label,
                       kernel_ptr kernel,
                       dim3 grid, dim3 block,
                       const float* d_N, float* d_P,
                       int width, int height,
                       int warmup_iters,
                       int timed_iters)
{
    cudaEvent_t start, stop;
    float total_ms = 0.0f;
    int i;

    if(block.x * block.y > 1024)
    {
        printf("%s %d x %d: %.3f ms\n", label, block.x, block.y, -1.0);
        return -1.0;
    }

    for (i = 0; i < warmup_iters; i++)
        kernel<<<grid, block>>>(d_N, d_P, width, height);

    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (i = 0; i < timed_iters; i++)
    {
        kernel<<<grid, block>>>(d_N, d_P, width, height);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            printf("%s %d x %d: %.3f ms\n", label, block.x, block.y, -1.0);
            return -1.0;    
        }
    }
    CUDA_CHECK(cudaEventRecord(stop));

    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    total_ms /= timed_iters;

    printf("%s %d x %d: %.3f ms\n", label, block.x, block.y, total_ms);
    return total_ms;
}

float max_abs_diff(const float* a, const float* b, size_t n)
{
    float max_err = 0.0f;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i]))
            return INFINITY;
        float d = fabsf(a[i] - b[i]);
        if (d > max_err)
            max_err = d;
    }
    return max_err;
}

void upload_filter_to_constant(const float *h_F)
{
    CUDA_CHECK(cudaMemcpyToSymbol(
        d_F, h_F, FILTER_DIAM * FILTER_DIAM * sizeof(float)));
}


int main(void)
{
    const int width  = 2048*2;
    const int height = 2048*2;
    const size_t Npix = (size_t)width * height;

    // printf("Image %dx%d  |  Filter %dx%d\n\n", width, height, FILTER_DIAM, FILTER_DIAM);

    float *h_N     = (float*)malloc(Npix * sizeof(float));
    float *h_ref   = (float*)malloc(Npix * sizeof(float));
    float *h_tmp   = (float*)malloc(Npix * sizeof(float));
    float *h_F     = (float*)malloc(FILTER_DIAM * FILTER_DIAM * sizeof(float));

    if (!h_N || !h_ref || !h_tmp || !h_F) {
        printf("Host allocation failed.\n");
        return 1;
    }

    for (size_t i = 0; i < Npix; i++)
        h_N[i] = (float)rand() / RAND_MAX;

    for (int i = 0; i < FILTER_DIAM * FILTER_DIAM; i++)
        h_F[i] = 1.0f / (FILTER_DIAM * FILTER_DIAM);

    upload_filter_to_constant(h_F);

    float *d_N, *d_P;
    CUDA_CHECK(cudaMalloc(&d_N, Npix * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_P, Npix * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_N, h_N, Npix * sizeof(float),
                          cudaMemcpyHostToDevice));

    // Keep the reference launch fixed while students vary the benchmark block.
    dim3 ref_block(32, 32);
    dim3 ref_grid((width + 31) / 32, (height + 31) / 32);
    CUDA_CHECK(cudaMemset(d_P, 0xff, Npix * sizeof(float)));
    function_a<<<ref_grid, ref_block>>>(d_N, d_P, width, height);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_ref, d_P, Npix * sizeof(float),
                          cudaMemcpyDeviceToHost));



// ############################ PART 1 functoin_a ########################################
#ifdef PART_1_FUNCTION_A
{
    // benchmark results for part 1, function_a
    for (int blockx = 4; blockx <=64; blockx += 4)
    {
        for (int blocky = 4; blocky <=64; blocky += 4)
        {
            CUDA_CHECK(cudaMemset(d_P, 0xff, Npix * sizeof(float)));

            dim3 block(blockx,blocky);
            dim3 grid((width + block.x - 1) / block.x,
                    (height + block.y - 1) / block.y);

            const float t = benchmark_kernel("function_a",
                            function_a,
                            grid, block,
                            d_N, d_P,
                            width, height,
                            WARMUP_ITERS, TIMED_ITERS);
            
            CUDA_CHECK(cudaMemcpy(h_tmp, d_P,
                              Npix * sizeof(float),
                              cudaMemcpyDeviceToHost));

            printf("   diff vs reference: %e\n\n",
            max_abs_diff(h_ref, h_tmp, Npix));
        }
    }
}
exit(0);
#endif

// ###################### PART 1 function_d ####################################

#ifdef PART_1_FUNCTION_D
{
    dim3 block(OPT_BLOCK_W, OPT_BLOCK_H);
    dim3 grid((width  + OPT_BLOCK_W * OPT_COARSEN_X - 1) /
            (OPT_BLOCK_W * OPT_COARSEN_X),
            (height + OPT_BLOCK_H * OPT_COARSEN_Y - 1) /
            (OPT_BLOCK_H * OPT_COARSEN_Y));

    CUDA_CHECK(cudaMemset(d_P, 0xff, Npix * sizeof(float)));
    
    benchmark_kernel("function_d",
                    function_d,
                    grid, block,
                    d_N, d_P,
                    width, height,
                    WARMUP_ITERS, TIMED_ITERS);

    CUDA_CHECK(cudaMemcpy(h_tmp, d_P,
                        Npix * sizeof(float),
                        cudaMemcpyDeviceToHost));

    printf("   diff vs reference: %e\n\n",
        max_abs_diff(h_ref, h_tmp, Npix));
}
exit(0);
#endif

// ###################### PART 2 function_d ####################################

#ifdef PART_2_FUNCTION_D
{
    dim3 block(OPT_BLOCK_W, OPT_BLOCK_H);
    dim3 grid((width  + OPT_BLOCK_W * OPT_COARSEN_X - 1) /
            (OPT_BLOCK_W * OPT_COARSEN_X),
            (height + OPT_BLOCK_H * OPT_COARSEN_Y - 1) /
            (OPT_BLOCK_H * OPT_COARSEN_Y));

    CUDA_CHECK(cudaMemset(d_P, 0xff, Npix * sizeof(float)));
    
    printf("OPT_COARSEN_X = %d | OPT_COARSEN_Y = %d\n", OPT_COARSEN_X, OPT_COARSEN_Y);
    benchmark_kernel("function_d",
                    function_d,
                    grid, block,
                    d_N, d_P,
                    width, height,
                    WARMUP_ITERS, TIMED_ITERS);

    CUDA_CHECK(cudaMemcpy(h_tmp, d_P,
                        Npix * sizeof(float),
                        cudaMemcpyDeviceToHost));

    printf("   diff vs reference: %e\n\n",
        max_abs_diff(h_ref, h_tmp, Npix));
}
exit(0);
#endif





// ###################### PART 3 function_b ####################################

#ifdef PART_3_FUNCTION_B
{
    printf("IN_TILE_DIM = %d\n", IN_TILE_DIM);
    dim3 block(IN_TILE_DIM, IN_TILE_DIM);
    dim3 grid((width + OUT_TILE_DIM - 1) / OUT_TILE_DIM,
                (height + OUT_TILE_DIM - 1) / OUT_TILE_DIM);

    CUDA_CHECK(cudaMemset(d_P, 0xff, Npix * sizeof(float)));

    benchmark_kernel("function_b",
                        function_b,
                        grid, block,
                        d_N, d_P,
                        width, height,
                        WARMUP_ITERS, TIMED_ITERS);

    CUDA_CHECK(cudaMemcpy(h_tmp, d_P,
                            Npix * sizeof(float),
                            cudaMemcpyDeviceToHost));

    printf("   diff vs reference: %e\n\n",
            max_abs_diff(h_ref, h_tmp, Npix));
}
exit(0);
#endif


// ###################### PART 3 function_c ####################################

#ifdef PART_3_FUNCTION_C
{
    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid((width + TILE_DIM - 1) / TILE_DIM,
                (height + TILE_DIM - 1) / TILE_DIM);

    benchmark_kernel("function_c",
                        function_c,
                        grid, block,
                        d_N, d_P,
                        width, height,
                        WARMUP_ITERS, TIMED_ITERS);

    CUDA_CHECK(cudaMemcpy(h_tmp, d_P,
                            Npix * sizeof(float),
                            cudaMemcpyDeviceToHost));

    printf("   diff vs reference: %e\n\n",
            max_abs_diff(h_ref, h_tmp, Npix));
}
exit(0);
#endif



    {
        // funciton_a maps one thread to one output 
        // so it splits a block into 32x32 threads i.e 1024
        // the input and output sizes are powers of 2 so its OK. 
        // each grid is made of ceil(input_size/block_size) blocks
        dim3 block(32, 32);
        dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);

        benchmark_kernel("function_a",
                         function_a,
                         grid, block,
                         d_N, d_P,
                         width, height,
                         WARMUP_ITERS, TIMED_ITERS);

        printf("Reference output stored.\n\n");
    }

    {
        // each thread reads 1 number and writes atmost one number 
        // each block is made of IN_TILE_DIM^2 threads. 
        // each block reads IN_TILE_DIM^2 numbers and writes OUT_TIME_DIM^2 numbers
        // OUT_TILE_DIM^2 < IN_TILE_DIM^2 
        // each grid is made of ceil(IN_TILE_DIM^2/OUT_TILE_DIM^2) blocks
        dim3 block(IN_TILE_DIM, IN_TILE_DIM);
        dim3 grid((width + OUT_TILE_DIM - 1) / OUT_TILE_DIM,
                  (height + OUT_TILE_DIM - 1) / OUT_TILE_DIM);

        benchmark_kernel("function_b",
                         function_b,
                         grid, block,
                         d_N, d_P,
                         width, height,
                         WARMUP_ITERS, TIMED_ITERS);

        CUDA_CHECK(cudaMemcpy(h_tmp, d_P,
                              Npix * sizeof(float),
                              cudaMemcpyDeviceToHost));

        printf("   diff vs reference: %e\n\n",
               max_abs_diff(h_ref, h_tmp, Npix));
    }

    {
        dim3 block(TILE_DIM, TILE_DIM);
        dim3 grid((width + TILE_DIM - 1) / TILE_DIM,
                  (height + TILE_DIM - 1) / TILE_DIM);

        benchmark_kernel("function_c",
                         function_c,
                         grid, block,
                         d_N, d_P,
                         width, height,
                         WARMUP_ITERS, TIMED_ITERS);

        CUDA_CHECK(cudaMemcpy(h_tmp, d_P,
                              Npix * sizeof(float),
                              cudaMemcpyDeviceToHost));

        printf("   diff vs reference: %e\n\n",
               max_abs_diff(h_ref, h_tmp, Npix));
    }

    {
        dim3 block(OPT_BLOCK_W, OPT_BLOCK_H);
        dim3 grid((width  + OPT_BLOCK_W * OPT_COARSEN_X - 1) /
                (OPT_BLOCK_W * OPT_COARSEN_X),
                (height + OPT_BLOCK_H * OPT_COARSEN_Y - 1) /
                (OPT_BLOCK_H * OPT_COARSEN_Y));

        benchmark_kernel("function_d",
                        function_d,
                        grid, block,
                        d_N, d_P,
                        width, height,
                        WARMUP_ITERS, TIMED_ITERS);

        CUDA_CHECK(cudaMemcpy(h_tmp, d_P,
                            Npix * sizeof(float),
                            cudaMemcpyDeviceToHost));

        printf("   diff vs reference: %e\n\n",
            max_abs_diff(h_ref, h_tmp, Npix));
    }


    CUDA_CHECK(cudaFree(d_N));
    CUDA_CHECK(cudaFree(d_P));
    free(h_N);
    free(h_ref);
    free(h_tmp);
    free(h_F);

    CUDA_CHECK(cudaDeviceReset());
    return 0;
}
