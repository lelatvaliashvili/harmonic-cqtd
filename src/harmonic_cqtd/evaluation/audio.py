"""Read mono WAV without changing its sample rate or gain."""
from scipy.io import wavfile


def read(path):
    rate, data = wavfile.read(path)
    if data.ndim != 1:
        raise ValueError(f"{path} must be mono")
    kind = data.dtype.kind
    if kind == "u":
        data = (data.astype(float)-128)/128
    elif kind == "i":
        data = data.astype(float) / 2**(8*data.itemsize-1)
    return rate, data.astype(float)


