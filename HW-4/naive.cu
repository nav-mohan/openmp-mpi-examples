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
static const int Width = 768;
static const int Heads = 12;
static const int HeadWidth = Width / Heads;
static const int Hidden = 3072;
static const int Threads = 256;

int blocks(int count) { 
    return (count + Threads - 1) / Threads; 
}

// The supplied linear weights are [out_features, in_features].
// One thread computes one output feature for one token.
__global__ void linear_kernel(const float* x, const float* weight, const float* bias,
                              float* y, int rows, int in_features, int out_features) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * out_features) {
        return;
    }
    int row = index / out_features;
    int out = index % out_features;
    float sum = 0.0f;
    for (int k = 0; k < in_features; ++k) {
        sum += x[row * in_features + k] * weight[out * in_features + k];
    }
    y[index] = sum + bias[out];
}

// One thread normalizes all features of one token (population variance).
__global__ void norm_kernel(const float* x, const float* gamma, const float* beta, float* y, int rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const float* token = x + row * Width;
    float mean = 0.0f;
    for (int d = 0; d < Width; ++d) {
        mean += token[d];
    }
    mean /= Width;
    float variance = 0.0f;
    for (int d = 0; d < Width; ++d) {
        float delta = token[d] - mean;
        variance += delta * delta;
    }
    float inv_std = rsqrtf(variance / Width + 1e-6f);
    for (int d = 0; d < Width; ++d) {
        y[row * Width + d] = (token[d] - mean) * inv_std * gamma[d] + beta[d];
    }
}

// QKV is [batch, token, 3, head, feature]. Scores are [batch, head, query, key].
__global__ void score_kernel(const float* qkv, float* scores, int tokens) {
    int key = blockIdx.x * blockDim.x + threadIdx.x;
    int query = blockIdx.y * blockDim.y + threadIdx.y;
    if (key >= tokens || query >= tokens) {
        return;
    }
    int batch = blockIdx.z / Heads, head = blockIdx.z % Heads;
    const float* q = qkv + (batch * tokens + query) * 3 * Width + head * HeadWidth;
    const float* k = qkv + (batch * tokens + key) * 3 * Width + Width + head * HeadWidth;
    float sum = 0.0f;
    for (int d = 0; d < HeadWidth; ++d) {
        sum += q[d] * k[d];
    }
    scores[(blockIdx.z * tokens + query) * tokens + key] = sum / sqrtf((float)HeadWidth);
}

__global__ void softmax_kernel(float* scores, int tokens, int rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    float* weights = scores + row * tokens;
    float largest = -INFINITY;
    for (int j = 0; j < tokens; ++j) {
        largest = fmaxf(largest, weights[j]);
    }
    float sum = 0.0f;
    for (int j = 0; j < tokens; ++j) {
        weights[j] = expf(weights[j] - largest);
        sum += weights[j];
    }
    for (int j = 0; j < tokens; ++j) {
        weights[j] /= sum;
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

__global__ void gelu_kernel(float* x, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        x[i] = 0.5f * x[i] * (1.0f + erff(x[i] / sqrtf(2.0f)));
    }
}

__global__ void add_kernel(const float* skip, float* branch, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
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

Tensor linear(const Tensor& x, const Weights& w, const char* weight_name,
              const char* bias_name, int out_features, cudaStream_t stream) {
    int in_features = x.size(2), rows = x.size(0) * x.size(1);
    const Tensor& weight = parameter(w, weight_name, {out_features, in_features}, x);
    const Tensor& bias = parameter(w, bias_name, {out_features}, x);
    Tensor y = at::empty({x.size(0), x.size(1), out_features}, x.options());
    linear_kernel<<<blocks(y.numel()), Threads, 0, stream>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), y.data_ptr<float>(),
        rows, in_features, out_features);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor layer_norm(const Tensor& x, const Weights& w, const char* weight_name,
                  const char* bias_name, cudaStream_t stream) {
    int rows = x.size(0) * x.size(1);
    const Tensor& gamma = parameter(w, weight_name, {Width}, x);
    const Tensor& beta = parameter(w, bias_name, {Width}, x);
    Tensor y = at::empty_like(x);
    norm_kernel<<<blocks(rows), Threads, 0, stream>>>(
        x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), y.data_ptr<float>(), rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor attend(const Tensor& qkv, cudaStream_t stream) {
    int batch = qkv.size(0), tokens = qkv.size(1), rows = batch * Heads * tokens;
    Tensor scores = at::empty({batch, Heads, tokens, tokens}, qkv.options());
    Tensor y = at::empty({batch, tokens, Width}, qkv.options());
    dim3 threads(32, 8);
    dim3 grid((tokens + 31) / 32, (tokens + 7) / 8, batch * Heads);
    score_kernel<<<grid, threads, 0, stream>>>(qkv.data_ptr<float>(), scores.data_ptr<float>(), tokens);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    softmax_kernel<<<blocks(rows), Threads, 0, stream>>>(scores.data_ptr<float>(), tokens, rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    grid.x = (HeadWidth + 31) / 32;
    value_kernel<<<grid, threads, 0, stream>>>(scores.data_ptr<float>(), qkv.data_ptr<float>(),
                                               y.data_ptr<float>(), tokens);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
}  // namespace

at::Tensor forward(at::Tensor x, const std::map<std::string, at::Tensor>& weights) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous() && x.dim() == 3,
                "Expected contiguous CUDA FP32 [batch, token, feature]");
    TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 16 && x.size(1) >= 1 && x.size(1) <= 197 &&
                x.size(2) == Width, "Expected B=1..16, L=1..197, E=768");
    c10::cuda::CUDAGuard device(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();

    // First branch: normalize, project Q/K/V, attend, project back, add the original input.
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
