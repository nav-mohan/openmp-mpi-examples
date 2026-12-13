"""Wrap pretrained encoder layers with the course CUDA implementation."""

from torch import nn

from .build import build


class CudaBlock(nn.Module):
    def __init__(self, original, forward_cuda):
        super().__init__()
        self.weights = dict(original.named_parameters())
        self.forward_cuda = forward_cuda

    def forward(self, x):
        return self.forward_cuda(x, self.weights)


def cuda_encoder(layers, implementation):
    kernel = build(implementation)
    return nn.Sequential(*(CudaBlock(layer, kernel) for layer in layers)).eval()
