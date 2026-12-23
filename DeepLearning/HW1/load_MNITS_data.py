import gzip
import struct
from pathlib import Path

import numpy as np


def read_images(filename):
    opener = gzip.open if Path(filename).suffix == ".gz" else open
    with opener(filename, "rb") as stream:
        _, count, rows, columns = struct.unpack(">IIII", stream.read(16))
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(count, rows, columns)


def read_labels(filename):
    opener = gzip.open if Path(filename).suffix == ".gz" else open
    with opener(filename, "rb") as stream:
        _, count = struct.unpack(">II", stream.read(8))
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(count)


def load_mnist(data_dir=None):
    directory = Path(data_dir) if data_dir is not None else Path(__file__).parent / "Data"
    return (
        read_images(directory / "train-images-idx3-ubyte.gz"),
        read_labels(directory / "train-labels-idx1-ubyte.gz"),
        read_images(directory / "t10k-images-idx3-ubyte.gz"),
        read_labels(directory / "t10k-labels-idx1-ubyte.gz"),
    )


if __name__ == "__main__":
    for name, values in zip(("Train images", "Train labels", "Test images", "Test labels"), load_mnist()):
        print(f"{name}: {values.shape}")
