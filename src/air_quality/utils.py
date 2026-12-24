"""Small helpers shared by the command-line entry points."""

import json
import random
from pathlib import Path

import numpy as np


def set_seed(seed):
    """Seed Python, NumPy and, when it is installed, TensorFlow."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
    except ImportError:
        return
    tf.random.set_seed(seed)


def write_json(path, payload):
    """Write a JSON file with stable formatting."""
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_json(path, description="file"):
    """Read a JSON file, with an error that says which run artefact is missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {description}: {path}. Run `python -m air_quality.train` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
