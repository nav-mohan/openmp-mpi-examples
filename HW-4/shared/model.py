"""Pretrained course model and image preprocessing."""

import os
from pathlib import Path
import sys

import torch
from PIL import Image, ImageOps

COURSE_ASSETS = Path(os.environ.get("HW4_ASSETS", Path(sys.prefix) / "share/hw4"))
EXAMPLE_PHOTO = Path(__file__).with_name("example.jpg")


def load_model(use_course_cache=True):
    from torchvision.models import vit_b_16, ViT_B_16_Weights

    weights = ViT_B_16_Weights.IMAGENET1K_V1
    if use_course_cache:
        torch.hub.set_dir(str(COURSE_ASSETS / "torch/hub"))
    model = vit_b_16(weights=weights)
    return model.eval().requires_grad_(False).cuda(), weights


def load_example_image():
    with Image.open(EXAMPLE_PHOTO) as photo:
        return ImageOps.exif_transpose(photo).convert("RGB")


def grading_dataset(weights):
    from torchvision.datasets import CIFAR10

    return CIFAR10(COURSE_ASSETS / "datasets", train=False, transform=weights.transforms())


def image_batch(dataset, indices):
    return torch.stack([dataset[i][0] for i in indices]).cuda()
