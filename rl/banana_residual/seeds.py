"""Validation shared by fixed-scene base-noise training and evaluation."""
from collections.abc import Sequence
from numbers import Integral

import numpy as np


def validate_base_seed(value, name='base_seed'):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer (not bool)')
    return int(value)


def validate_seed_pool(values, name='base_seed_pool'):
    if isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, np.ndarray)):
        raise ValueError(f'{name} must be a nonempty ordered sequence of unique seeds')
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(f'{name} must be one-dimensional')
    seeds = tuple(validate_base_seed(value, name) for value in values)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError(f'{name} must contain unique seeds and cannot be empty')
    return seeds
