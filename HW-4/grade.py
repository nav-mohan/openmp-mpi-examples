#!/usr/bin/env python3
"""Check your CUDA encoder and estimate its score on the course GPU."""

import argparse
import json
import math

import torch

from shared.cuda_encoder import cuda_encoder
from shared.benchmark import time_classifiers
from shared.build import ROOT
from shared.model import grading_dataset, image_batch, load_model

DEFAULT_BATCH_SIZE = 4
FULL_CREDIT_SPEEDUP = 19.0


def load_encoders(*, include_naive=True):
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    model, weights = load_model()
    reference = model.encoder.layers
    stacks = {"pytorch": reference}
    if include_naive:
        stacks["naive"] = cuda_encoder(reference, "naive")
    stacks["student"] = cuda_encoder(reference, "student")
    return model, weights, stacks


def validate_block(stacks, batch):
    tokens = torch.randn(batch, 17, 768, device="cuda", dtype=torch.float32)
    expected = stacks["pytorch"][0](tokens)
    actual = stacks["student"][0](tokens)
    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.003)
    print(f"Encoder block 1 matches TorchVision on 17 random tokens per input (batch {batch}).")
    return dict(layer=0, tokens_per_input=17, max_abs_error=(actual - expected).abs().max().item())


def grade_classifier(model, weights, stacks, batch):
    indices = list(range(batch))
    images = image_batch(grading_dataset(weights), indices)
    model.encoder.layers = stacks["pytorch"]
    expected = model(images)
    classes = expected.argmax(dim=1)
    for name in ("naive", "student"):
        model.encoder.layers = stacks[name]
        logits = model(images)
        torch.testing.assert_close(logits, expected, atol=0.003, rtol=0.003,
                                   msg=lambda detail: f"{name} classifier output mismatch\n{detail}")
        if not logits.argmax(dim=1).equal(classes):
            raise AssertionError(f"{name}: predicted class mismatch")

    predictions = [weights.meta["categories"][i] for i in classes.tolist()]
    print(f"Classifier outputs match TorchVision for the batch of {batch}.")
    result = dict(batch_size=batch, dataset="CIFAR-10 test", image_indices=indices, predictions=predictions)
    timings = time_classifiers(model, stacks, images)
    speedup = timings["student"]["images_per_second"] / timings["naive"]["images_per_second"]
    performance = 10 * min(1, max(0, math.log(speedup) / math.log(FULL_CREDIT_SPEEDUP)))
    print(f"\nBatch {batch}")
    print(f"{'Implementation':<16} {'ms/batch':>10} {'images/s':>10}")
    for name, timing in timings.items():
        print(f"{name:<16} {timing['median_ms']:>10.2f} {timing['images_per_second']:>10.2f}")
    print(f"\nSpeedup {speedup:.2f}x (target {FULL_CREDIT_SPEEDUP:g}x)")
    print(f"Correctness 5/5 + performance {performance:.2f}/10 = {5 + performance:.2f}/15")
    result.update(classifier=timings, classifier_speedup=speedup,
                  full_credit_speedup=FULL_CREDIT_SPEEDUP, points=5 + performance)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--batch-size", type=int, choices=range(1, 17), metavar="B",
                        default=DEFAULT_BATCH_SIZE, help="images per batch, 1–16 (default: 4)")
    parser.add_argument("--validate-only", action="store_true", help="check one encoder block on 17 random tokens and exit")
    args = parser.parse_args()
    if not (ROOT / "optimized_kernel.cu").is_file():
        parser.error("Create your working copy with: cp -n naive.cu optimized_kernel.cu")
    if not torch.cuda.is_available():
        parser.error("Run this grader on the course CUDA GPU.")

    torch.manual_seed(5451)
    model, weights, stacks = load_encoders(include_naive=not args.validate_only)
    result = dict(batch_size=args.batch_size, gpu=torch.cuda.get_device_name(),
                  block_check=validate_block(stacks, args.batch_size))
    filename = "check.json"
    if not args.validate_only:
        result.update(grade_classifier(model, weights, stacks, args.batch_size))
        filename = "final.json"
    path = ROOT / "results" / filename
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
