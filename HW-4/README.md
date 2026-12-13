# CSCI 5451 Assignment 4 - Accelerating a Vision Transformer Encoder with CUDA

*Introduction to Parallel Computing*

## Overview

This assignment is worth **30 points**, with 15 points for written design and analysis and 15 points for programming.

In this assignment, you will analyze, optimize, and evaluate a pretrained vision transformer (ViT-B/16) on a T4 GPU. You are given a working CUDA implementation of the encoder block. The classifier calls this block 12 times with different learned weights. Your goal is to increase the number of images classified per second.

The written questions are designed to help guide your optimization. You may focus on one expensive operation, change how several stages share data, or redesign the entire block. Submit your analysis and measured results in one PDF report together with your CUDA source file.

## Vision transformer and supplied code

We use TorchVision's image preprocessing and classifier head so you can focus on optimizing the encoder blocks. PyTorch divides each 224 x 224 image into 196 patches of 16 x 16 pixels and represents each patch by a row of 768 features. It prepends a learned classification token and adds position information. These 197 rows enter our encoder block. After the twelfth block, PyTorch applies a final layer normalization and passes the classification token to the classifier head, which produces 1,000 class scores.

For a visual walkthrough, watch **10:00-15:00** of CodeEmporium's *Vision Transformers - Explained!*. Each repetition of the yellow box marked **x12** corresponds to one call to `forward` in the starter code. [Watch from 10:00](https://www.youtube.com/watch?v=Hnsrm1ezI3g&t=600s)

## Design and analysis (15 points)

Use the supplied implementation for Questions 1-3.

### 1. Trace the kernel dependencies (3 points)

Starting at `forward` in the starter code, follow the helper functions to their CUDA launches. Draw a dataflow graph for one encoder block. Identify the seven distinct kernel names. Draw one node per launch and label it with the kernel name and its role at that point in the block. [Starter implementation](naive.cu)


### 2. Identify independent outputs and reductions (5 points)

**2.1** For each node in your graph, give the logical shapes of its inputs and output using $B$ for batch size and $L$ for tokens per input. The block has 12 attention heads of width 64, and the MLP has 3,072 hidden features. Group repeated calls when their shapes match.

**2.2** For each entry in **2.1**, identify the output indices that can be computed independently and any input dimension that must be combined to produce one output. For example, can two keys for the same query be scored independently? Once those scores are available, what does softmax need before it can write either normalized weight?

### 3. Estimate the arithmetic per block (3 points)

**3.1** Using your shapes from Question 2 for one image ($B=1, L=197$), estimate the total floating-point operations (FLOPs) performed by each of the seven kernels across one block. Count $2mkn$ FLOPs for an $m \times k$ by $k \times n$ matrix product, and use a simple per-element estimate for the non-matrix kernels (state your assumption for expf/erff).

**3.2** Based on your FLOP shares, which kernel would you optimize first? Which kernel looks most likely to take a larger share of runtime than its FLOP count suggests, and why?

### 4. Explain and evaluate your optimization (4 points)

Identify the part(s) of the code you changed. Explain how the starter performed that work, what your implementation does differently, and why you expected the change to help on the GPU.

## Implementation and evaluation (15 points)

Make your changes in `optimized_kernel.cu`. The grader builds `naive.cu` separately as the performance baseline. You may choose the kernel boundaries, thread mapping, and internal data layouts subject to the following requirements.

- Preserve the supplied C++ `forward(x, weights)` signature and parameter names. Treat the input and weights as read-only. Their values can change on every call.
- Accept a contiguous CUDA FP32 tensor of shape `[B, L, 768]` for $1 \le B \le 16$ and $1 \le L \le 197$. Return a new contiguous FP32 tensor of the same shape on the same device. Launch kernels on PyTorch's current CUDA stream.
- Implement all arithmetic in CUDA C++ kernels. Use PyTorch's C++ tensor API (at::Tensor, at::empty, etc.) only for memory allocation and tensor metadata-not for math operations (such as at::matmul, at::linear, at::layer_norm, or at::softmax). External math libraries (cuBLAS, cuDNN, CUTLASS, Triton) and tensor cores are also excluded.

The starting code obeys each of the above.

### Input, execution, and timing

On `csel-cuda-01` through `csel-cuda-05`, the HW4 environment is already installed. From your HW4 directory, run the commands below.

```bash
source /export/scratch/csci5451-hw4-runtime/bin/activate
cp -n naive.cu optimized_kernel.cu
python3 grade.py --validate-only
python3 grade.py
```

Timing starts with preprocessed images on the GPU and ends when the classifier scores are ready. The grader records median milliseconds per batch and images per second in `results/final.json`. You may explore batch sizes 1 through 16 with `--batch-size B`. Use the default batch size of **4** for your report.

### Correctness and performance

Let $S$ be your batch-size-4 full-classifier throughput divided by the naive throughput at the same batch size. The performance score is $10\log(S)/\log(19)$, bounded between 0 and 10. A speedup of $\sqrt{19}$ (about 4.36x) earns 5 performance points. A speedup of **19x or higher** earns all 10.

| Programming component | Points |
| --- | ---: |
| Correctness | 5 |
| Measured performance on the course T4 | 10 |
| **Total** | **15** |

### Classifier demo

Open `demo.ipynb` in Google Colab, select a T4 GPU runtime, upload `HW4.zip` to `/content/`, and run all cells. The notebook extracts the assignment to `/content/HW4/`. [Demo notebook](demo.ipynb) [Google Colab](https://colab.research.google.com/)

The demo uses `naive.cu` unless it finds `optimized_kernel.cu` in the assignment directory. To try your encoder, upload it to `/content/HW4/optimized_kernel.cu` and rerun all cells. To classify another photo, replace `/content/HW4/shared/example.jpg` and rerun the prediction cell.

## Report and submission

Submit both files.

1. **`optimized_kernel.cu`**, containing your CUDA implementation of the encoder block.
2. **`report.pdf`**, containing your answers to Questions 1-4, including the dataflow graph, kernel table, arithmetic estimates, optimization explanation, and batch-size-4 results.
