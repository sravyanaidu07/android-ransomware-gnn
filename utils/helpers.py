"""
General Helper Utilities for Serialization, Formatting, and Logging.
"""

import json
import time
import logging
from typing import Any
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

def get_logger(name: str) -> logging.Logger:
    """Return a configured logger."""
    return logging.getLogger(name)

class NumpyJSONEncoder(json.JSONEncoder):
    """JSON Encoder supporting NumPy data types and Sets."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        elif isinstance(obj, set):
            return list(obj)
        return super().default(obj)

def save_json(data: Any, filepath: str) -> None:
    """Save python object to JSON file using custom numpy encoder."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, cls=NumpyJSONEncoder, indent=2)

def load_json(filepath: str) -> Any:
    """Load JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

class Timer:
    """Context manager for accurate inference and execution timing."""
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end = time.perf_counter()
        self.interval = (self.end - self.start) * 1000.0  # In milliseconds
