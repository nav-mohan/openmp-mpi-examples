"""Time the full classifier with preprocessed images already on the GPU."""
from statistics import median
from time import perf_counter

import torch


def time_classifiers(model, stacks, images):
    names = list(stacks)
    samples = {name: [] for name in names}
    for name in names:
        model.encoder.layers = stacks[name]
        for _ in range(3):
            model(images)
        torch.cuda.synchronize()

    # Each implementation gets two turns in each timing position over six rounds.
    for turn in range(6):
        first = turn % len(names)
        for name in names[first:] + names[:first]:
            model.encoder.layers = stacks[name]
            torch.cuda.synchronize()
            start = perf_counter()
            model(images)
            torch.cuda.synchronize()
            samples[name].append(1000 * (perf_counter() - start))

    timings = {}
    for name, times in samples.items():
        ms = median(times)
        timings[name] = dict(median_ms=ms, images_per_second=1000 * len(images) / ms, samples_ms=times)
    return timings
