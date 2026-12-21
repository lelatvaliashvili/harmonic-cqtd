from math import ceil
from pathlib import Path
import random

import numpy as np
import soxr
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader

from .manifest import DOMAINS


class MixedAudio(Dataset):
    def __init__(self, rows, root, split, samples, seed=1234):
        self.rows = [r for r in rows if r["split"] == split]
        self.pools = [[r for r in self.rows if r["domain"] == d] for d in DOMAINS]
        if not all(self.pools):
            raise ValueError(f"Both domains are required in {split}")
        self.root, self.split, self.samples, self.seed = Path(root), split, samples, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        # The sampler provides a global draw index, including on resume.
        rng = random.Random(self.seed + index)
        training = self.split == "train"
        row = rng.choice(self.pools[index % 2]) if training else self.rows[index]
        with sf.SoundFile(self.root / row["path"]) as f:
            sr = f.samplerate
            if (sr, f.channels) != (int(row["sample_rate"]), int(row["channels"])):
                raise ValueError(f"Audio metadata changed: {row['path']}")
            count = ceil(self.samples * sr / 24000)
            remaining = len(f) - count
            if remaining < 0:
                raise ValueError(f"Too short for requested crop: {row['path']}")
            start = rng.randint(0, remaining) if training else remaining // 2
            f.seek(start)
            audio = f.read(count, dtype="float32", always_2d=True).mean(axis=1)
        if sr != 24000:
            audio = soxr.resample(audio, sr, 24000, quality="HQ")[:self.samples]
            if len(audio) < self.samples:
                audio = np.pad(audio, (0, self.samples-len(audio)))
        if not np.isfinite(audio).all():
            raise ValueError(f"Nonfinite audio: {row['path']}")
        peak = float(np.abs(audio).max())
        if peak > 0:
            audio *= 0.95 / peak
        return {"audio": torch.from_numpy(audio).unsqueeze(0), "id": row["id"],
                "domain": row["domain"], "start_native": start}


def train_loader(dataset, batch_size, start_step, max_steps):
    draws = range(batch_size * start_step, batch_size * max_steps)
    return DataLoader(dataset, sampler=draws, batch_size=batch_size, num_workers=0)
