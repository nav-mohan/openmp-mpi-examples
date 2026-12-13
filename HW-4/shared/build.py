"""Build the baseline and student CUDA extensions in the user's cache."""

import hashlib
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]


def build(implementation):
    from torch.utils.cpp_extension import load_inline

    # Ninja lives beside Python in the shared course environment.
    bin_dir = str(Path(sys.executable).parent)
    if os.environ["PATH"].split(os.pathsep)[0] != bin_dir:
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]
    source = {
        "naive": ROOT / "naive.cu",
        "student": ROOT / "optimized_kernel.cu",
    }[implementation]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    os.environ.setdefault("MAX_JOBS", "2")
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    ext = load_inline(
        name=f"hw4_full_encoder_{implementation}_{digest}",
        cpp_sources="""#include <map>
#include <string>
at::Tensor forward(at::Tensor x, const std::map<std::string, at::Tensor>& weights);""",
        functions=["forward"],
        cuda_sources=f'#include "{source.name}"',
        extra_include_paths=[str(ROOT)],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=["-O3", "-lineinfo", "-std=c++20"],
    )
    return ext.forward
