// Read forward() at the bottom first.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math.h>
#include <map>
#include <string>

namespace {
static const int Width = 768; // 256*3
static const int Heads = 12; 
static const int HeadWidth = Width / Heads;
static const int Hidden = 3072; // 256*12
static const int Threads = 256; 

// each block is made of 256 threads because each tile is 256 RGB pixels 
// so each threads handles 3 pixels RGB
int blocks(int count) { 
    return (count + Threads - 1) / Threads; 
}

#define TILE 16
#define COARSE 4
#define NORM_THREADS 256
#define SOFTMAX_THREADS 256


// 2D thread-coarsening with tilting
// each thread computes a COARSE x COARSE patch
// each TILE x TILE thread block computes (TILE*COARSE) x (TILE*COARSE) output
__global__ void linear_kernel(const float* x, const float* weight, const float* bias,
                              float* y, int rows, int in_features, int out_features) {
    
    __shared__ float Xs[TILE * COARSE][TILE]; // 64 tokens   x 16 k
    __shared__ float Ws[TILE * COARSE][TILE]; // 64 features x 16 k

    int tx = threadIdx.x; // block-local coordinate x (feature)
    int ty = threadIdx.y; // block-local coordinate y (token)
    int col0 = blockIdx.x * TILE * COARSE; // global x-coord (feature) of this block's tile
    int row0 = blockIdx.y * TILE * COARSE; // global y-coord (token) of this block's tile

    float sum[COARSE][COARSE];
    memset(sum, 0, sizeof(sum)); // zero the memory. just to be safe

    for (int ph = 0; ph < in_features; ph += TILE) 
    {
        // each thread loads COARSE elements of each tile 
        for (int c = 0; c < COARSE; c++) 
        {
            int r = ty + c*TILE; // inner-row of a tile
            Xs[r][tx] = 0.0f;
            Ws[r][tx] = 0.0f;
            if (row0 + r < rows) 
            {
                Xs[r][tx] = x[(row0 + r) * in_features + ph + tx];
            }
            if (col0 + r < out_features) 
            {
                Ws[r][tx] = weight[(col0 + r) * in_features + ph + tx];
            }
        }
        __syncthreads(); // finished loading shared memory

        // do the actual multiplication and summation
        for (int k = 0; k < TILE; k++) 
        {
            for (int i = 0; i < COARSE; i++) 
            {
                for (int j = 0; j < COARSE; j++) 
                {
                    sum[i][j] += Xs[ty + i*TILE][k]*Ws[tx + j*TILE][k];
                }
            }
        }
        __syncthreads();
    }

    for (int i = 0; i < COARSE; i++) {
        int row = row0 + ty + i*TILE;
        for (int j = 0; j < COARSE; j++) {
            int out = col0 + tx + j*TILE;
            if (row < rows && out < out_features) {
                y[row * out_features + out] = sum[i][j] + bias[out];
            }
        }
    }
}

// apparently, learned normalization is typical for transformers. 
// gamma and beta are vectors of length 768 (they're actually learnable parameters but that doesnt matter for this HW)
// y is the normalized output
// rows is just for bounds-checking
// one block normalizes one token (population variance)
// each thread holds Width / NORM_THREADS = 3 features of the token
// mean and variance are computed with a shared-memory parallel reduction
__global__ void norm_kernel(const float* x, const float* gamma, const float* beta, float* y, int rows) {

    __shared__ float buffer[NORM_THREADS]; // common shared memory for mean, variance, 

    int t = threadIdx.x;   // thread index within the block
    int row = blockIdx.x;  // token assigned to this block
    const float* token = x + row* Width;

    // each thread loads its features once. adjacent threads load adjacent addresses
    float v[Width/NORM_THREADS];
    float sum = 0.0f;
    for (int i = 0; i < Width/NORM_THREADS; i++) 
    {
        v[i] = token[t + i*NORM_THREADS];
        sum += v[i];
    }

    // compute mean by parallel reduction 
    buffer[t] = sum;
    __syncthreads();
    for (int stride = NORM_THREADS/2; stride > 0; stride/= 2) 
    {
        if (t < stride) 
        {
            buffer[t] += buffer[t + stride];
        }
        __syncthreads();
    }
    float mean = buffer[0]/Width;
    __syncthreads(); 

    // compute variance by parallel reduction
    float var = 0.0f;
    for (int i = 0; i < Width/NORM_THREADS; i++) 
    {
        float delta = v[i] - mean;
        var += delta * delta;
    }
    buffer[t] = var;
    __syncthreads();
    for (int stride = NORM_THREADS/2; stride > 0; stride/= 2) 
    {
        if (t < stride) 
        {
            buffer[t] += buffer[t + stride];
        }
        __syncthreads();
    }
    float inv_std = rsqrtf(buffer[0]/Width);

    // normalize, scale and shift each feature
    for (int i = 0; i < Width/NORM_THREADS; i++) 
    {
        int d = t + i*NORM_THREADS;
        y[row*Width + d] = (v[i] - mean) * inv_std*gamma[d] + beta[d];
    }
}



// QKV is [batch, token, 3, head, feature]. Scores are [batch, head, query, key].
// thread's global coordinate is (key,query) and it computes one entry of the score table i.e the attention 
// between one querytoken and one key-token. adjacent threads in a warp compute adjacent keys for the same query. 
// 2D thread-coarsening with tiling for the attention scores
// each thread computes a COARSE x COARSE patch of scores
// each TILE x TILE thread block computes (TILE*COARSE) x (TILE*COARSE) scores of one (batch, head)
__global__ void score_kernel(const float* qkv, float* scores, int tokens) {

    __shared__ float Qs[TILE * COARSE][TILE]; // 64 queries X 16 head features
    __shared__ float Ks[TILE * COARSE][TILE]; // 64 keys X 16 head features

    int tx = threadIdx.x; // block-local coordinate x (key)
    int ty = threadIdx.y; // block-local coordinate y (query)
    int col0 = blockIdx.x * TILE * COARSE; // global x-coord (key) of this block's tile
    int row0 = blockIdx.y * TILE * COARSE; // global y-coord (query) of this block's tile
    int batch = blockIdx.z / Heads;
    int head = blockIdx.z % Heads;

    float sum[COARSE][COARSE];
    memset(sum, 0, sizeof(sum)); // zero the memory. just to be safe

    for (int ph = 0; ph < HeadWidth; ph += TILE) 
    {
        // each thread loads COARSE elements of each tile
        for (int c = 0; c < COARSE; c++) 
        {
            int r = ty + c*TILE; // inner-row of a tile
            Qs[r][tx] = 0.0f;
            Ks[r][tx] = 0.0f;
            if (row0 + r < tokens) 
            {
                Qs[r][tx] = qkv[(batch * tokens + row0 + r) * 3 * Width + head * HeadWidth + ph + tx];
            }
            if (col0 + r < tokens) 
            {
                Ks[r][tx] = qkv[(batch * tokens + col0 + r) * 3 * Width + Width + head * HeadWidth + ph + tx];
            }
        }
        __syncthreads(); // finished loading shared memory

        // do the actual multiplication and summation
        for (int k = 0; k < TILE; k++) 
        {
            for (int i = 0; i < COARSE; i++) 
            {
                for (int j = 0; j < COARSE; j++) 
                {
                    sum[i][j] += Qs[ty + i*TILE][k]*Ks[tx + j*TILE][k];
                }
            }
        }
        __syncthreads();
    }

    for (int i = 0; i < COARSE; i++) {
        int query = row0 + ty + i*TILE;
        for (int j = 0; j < COARSE; j++) {
            int key = col0 + tx + j*TILE;
            if (query < tokens && key < tokens) {
                scores[(blockIdx.z * tokens + query) * tokens + key] = sum[i][j] / sqrtf((float)HeadWidth);
            }
        }
    }
}


// one block normalizes one row of scores (one query of one head of one image)
// each thread holds at most one score of the row (tokens <= 197 < SOFTMAX_THREADS)
// the row max and the row sum are computed with shared-memory reduction trees
__global__ void softmax_kernel(float* scores, int tokens, int rows) {

    __shared__ float buffer[SOFTMAX_THREADS]; // common shared-memory for mean,variance

    int t = threadIdx.x;   // key index within the row
    int row = blockIdx.x;  // score row assigned to this block
    float* weights = scores + row*tokens;

    // each thread loads its score once, adjacenet threads load adjacnet addresses
    float w = -INFINITY;
    if (t < tokens) 
    {
        w = weights[t];
    }

    // shared-memory reduction for max(row)
    buffer[t] = w;
    __syncthreads();
    for (int stride = SOFTMAX_THREADS / 2; stride > 0; stride /= 2) 
    {
        if (t < stride) 
        {
            buffer[t] = fmaxf(buffer[t], buffer[t + stride]);
        }
        __syncthreads();
    }
    float largest = buffer[0];
    __syncthreads(); // all threads have read buffer[0] before it is reused

    // shared-memory reduction for sum of exponentials in a row 
    float e = 0.0f;
    if (t < tokens) 
    {
        e = expf(w - largest);
    }
    buffer[t] = e;
    __syncthreads();
    for (int stride = SOFTMAX_THREADS/2; stride > 0; stride/= 2) 
    {
        if (t < stride) 
        {
            buffer[t] += buffer[t + stride];
        }
        __syncthreads();
    }
    float sum = buffer[0];

    // normalized weight
    if (t < tokens) 
    {
        weights[t] = e / sum;
    }
}

__global__ void value_kernel(const float* weights, const float* qkv, float* y, int tokens) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int query = blockIdx.y * blockDim.y + threadIdx.y;
    if (d >= HeadWidth || query >= tokens) {
        return;
    }
    int batch = blockIdx.z / Heads, head = blockIdx.z % Heads;
    const float* row = weights + (blockIdx.z * tokens + query) * tokens;
    float sum = 0.0f;
    for (int key = 0; key < tokens; ++key) {
        int v = (batch * tokens + key) * 3 * Width + 2 * Width + head * HeadWidth + d;
        sum += row[key] * qkv[v];
    }
    y[(batch * tokens + query) * Width + head * HeadWidth + d] = sum;
}

// activation function. 
// a thread applies the activation-function to one cell of the latent-matrix
// taht cell was originally a pixel in the feature-matrix but it has since 
// been multiplied by the weight-matrix so its a component of a latent-vector
// ofcourse, this has all been linearized into a 1D array long back even before encoding
__global__ void gelu_kernel(float* x, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        x[i] = 0.5f * x[i] * (1.0f + erff(x[i] / sqrtf(2.0f)));
    }
}

// used for skip connections. add the input to the output
// this has all been linearized into a 1D array long back even before encoding
// why is it called "branch"?
__global__ void add_kernel(const float* skip, float* branch, int size) {
    
    // thread-id of this thread 
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // threads within a block outside the image-boundary
    if (i < size) {
        branch[i] += skip[i];
    }
}

// PyTorch host code: look up tensors, allocate outputs, and launch the CUDA kernels above.
typedef at::Tensor Tensor;
typedef std::map<std::string, Tensor> Weights;

const Tensor& parameter(const Weights& w, const char* name, at::IntArrayRef shape,
                        const Tensor& x) {
    const Tensor& t = w.at(name);
    TORCH_CHECK(t.sizes() == shape && t.device() == x.device() && t.is_contiguous() &&
                t.scalar_type() == at::kFloat, "Invalid block parameter: ", name);
    return t;
}

// linear-layer multiplies each row by the weight matrix
// matrix-matrix multipliacation (likely room for optimization)
Tensor linear(const Tensor& x, const Weights& w, const char* weight_name,
              const char* bias_name, int out_features, cudaStream_t stream) {
    int in_features = x.size(2), rows = x.size(0) * x.size(1);
    const Tensor& weight = parameter(w, weight_name, {out_features, in_features}, x);
    const Tensor& bias = parameter(w, bias_name, {out_features}, x);

    Tensor y = at::empty({x.size(0), x.size(1), out_features}, x.options());

    TORCH_CHECK(in_features % TILE == 0, "in_features must be a multiple of TILE");
    dim3 threads(TILE, TILE);
    dim3 grid((out_features + TILE * COARSE - 1) / (TILE * COARSE),
            (rows + TILE * COARSE - 1) / (TILE * COARSE));
    linear_kernel<<<grid, threads, 0, stream>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), y.data_ptr<float>(),
        rows, in_features, out_features);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// layer-norm for normalizing the input feature-vector
// opertes on one row at a time 
// rescales each row to mean = 0, std = 1
// each row is the feature-vector of a tile. (second dimension of the feature-matrix)
// normalizes each row, hence called layer-norm
// normalizing on the zeroth axis (16) is batch-normalization 
// but why does this normalization have learned parameters (Weights)? apparently its typical for transformers to use learned nomralization
Tensor layer_norm(const Tensor& x, const Weights& w, const char* weight_name,
                  const char* bias_name, cudaStream_t stream) {
    int rows = x.size(0) * x.size(1);
    const Tensor& gamma = parameter(w, weight_name, {Width}, x);
    const Tensor& beta = parameter(w, bias_name, {Width}, x);
    Tensor y = at::empty_like(x);
    norm_kernel<<<rows, NORM_THREADS, 0, stream>>>(
        x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), y.data_ptr<float>(), rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor attend(const Tensor& qkv, cudaStream_t stream) {
    int batch = qkv.size(0), tokens = qkv.size(1), rows = batch * Heads * tokens;
    Tensor scores = at::empty({batch, Heads, tokens, tokens}, qkv.options());
    Tensor y = at::empty({batch, tokens, Width}, qkv.options());

    dim3 sthreads(TILE, TILE);
    dim3 sgrid((tokens + TILE * COARSE - 1) / (TILE * COARSE),
               (tokens + TILE * COARSE - 1) / (TILE * COARSE), batch * Heads);
    score_kernel<<<sgrid, sthreads, 0, stream>>>(qkv.data_ptr<float>(), scores.data_ptr<float>(), tokens);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    TORCH_CHECK(tokens <= SOFTMAX_THREADS, "softmax_kernel assumes tokens <= SOFTMAX_THREADS");
    softmax_kernel<<<rows, SOFTMAX_THREADS, 0, stream>>>(scores.data_ptr<float>(), tokens, rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    dim3 threads(32, 8);
    dim3 grid((HeadWidth + 31) / 32, (tokens + 7) / 8, batch * Heads);
    value_kernel<<<grid, threads, 0, stream>>>(scores.data_ptr<float>(), qkv.data_ptr<float>(),
                                               y.data_ptr<float>(), tokens);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}


}  // namespace

// image: 224 X 224 RGB pixels. decomposed into tiles of 256 RGB pixels
// 16 tiles across, 16 tiles down (196 tiles in total). 
// each tile is linearized into a 1D array, and has a classification token at zeroth index
// x is the batch of image patches, a 3D array of size [16,197,768] 
// 197 rows, 768 columns. each row is the feature-vector of dimension 768
// so x is the feature-matrix that gets passed into the encoder

at::Tensor forward(at::Tensor x, const std::map<std::string, at::Tensor>& weights) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous() && x.dim() == 3,
                "Expected contiguous CUDA FP32 [batch, token, feature]");
    TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 16 && x.size(1) >= 1 && x.size(1) <= 197 &&
                x.size(2) == Width, "Expected B=1..16, L=1..197, E=768");
    c10::cuda::CUDAGuard device(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();

// First branch: normalize, project Q/K/V, attend, project back, add the original input.
    
    // normalize the input feature-matrix (actually just one long array)
    // note" this normalization has learned parameters as well. 
    Tensor n1 = layer_norm(x, weights, "ln_1.weight", "ln_1.bias", stream); 

    Tensor qkv = linear(n1, weights, "self_attention.in_proj_weight", "self_attention.in_proj_bias", 3 * Width, stream);

    Tensor context = attend(qkv, stream);

    Tensor h = linear(context, weights, "self_attention.out_proj.weight", "self_attention.out_proj.bias", Width, stream);

    add_kernel<<<blocks(h.numel()), Threads, 0, stream>>>(x.data_ptr<float>(), h.data_ptr<float>(), h.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

// Second branch: normalize, expand, activate, project back, add the first branch's result.

    Tensor n2 = layer_norm(h, weights, "ln_2.weight", "ln_2.bias", stream);
    Tensor hidden = linear(n2, weights, "mlp.0.weight", "mlp.0.bias", Hidden, stream);
    gelu_kernel<<<blocks(hidden.numel()), Threads, 0, stream>>>(hidden.data_ptr<float>(), hidden.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    Tensor y = linear(hidden, weights, "mlp.3.weight", "mlp.3.bias", Width, stream);
    add_kernel<<<blocks(y.numel()), Threads, 0, stream>>>(h.data_ptr<float>(), y.data_ptr<float>(), y.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
