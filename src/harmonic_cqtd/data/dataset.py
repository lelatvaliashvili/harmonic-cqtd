from itertools import chain
from math import ceil
from pathlib import Path
import random

import numpy as np
import soxr
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader


def is_active(audio, min_rms_dbfs):
    """Measure mono signal level before any gain is applied."""
    rms = np.sqrt(np.mean(audio**2, dtype=np.float64))
    return rms >= 10 ** (min_rms_dbfs / 20)


class MixedAudio(Dataset):
    def __init__(
        self, rows, root, split, samples, seed=1234, sampling_rate=24000, min_rms_dbfs=None
    ):
        self.rows = [r for r in rows if r["split"] == split]
        if not self.rows:
            raise ValueError(f"No records in {split}")

        self.sampling_rate = sampling_rate
        self.min_rms_dbfs = min_rms_dbfs
        pools = {}
        for row in self.rows:
            pools.setdefault(row.get("category", row["domain"]), []).append(row)
        self.pools = list(pools.values())
        self.root, self.split, self.samples, self.seed = Path(root), split, samples, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        # The sampler provides a global draw index, including on resume.
        rng = random.Random(self.seed + index)
        training = self.split == "train"
        row = rng.choice(self.pools[index % len(self.pools)]) if training else self.rows[index]
        with sf.SoundFile(self.root / row["path"]) as f:
            sr = f.samplerate
            if (sr, f.channels) != (int(row["sample_rate"]), int(row["channels"])):
                raise ValueError(f"Audio metadata changed: {row['path']}")

            count = ceil(self.samples * sr / self.sampling_rate)
            remaining = len(f) - count
            if remaining < 0:
                raise ValueError(f"Too short for requested crop: {row['path']}")
            start = rng.randint(0, remaining) if training else remaining // 2
            # A stem can be silent at the midpoint. Search deterministically
            # after the proposed crop, without consuming RNG.
            starts = chain([start], range(0, remaining, count), [remaining])
            for start in starts:
                f.seek(start)
                audio = f.read(count, dtype="float32", always_2d=True).mean(axis=1)
                if self.min_rms_dbfs is not None:
                    if is_active(audio, self.min_rms_dbfs):
                        break
                elif "pcm_sha256" not in row or audio.any():
                    break
            else:
                raise ValueError(f"No active mono crop: {row['path']}")
        if sr != self.sampling_rate:
            audio = soxr.resample(audio, sr, self.sampling_rate, quality="HQ")[: self.samples]
            if len(audio) < self.samples:
                audio = np.pad(audio, (0, self.samples - len(audio)))
        if not np.isfinite(audio).all():
            raise ValueError(f"Nonfinite audio: {row['path']}")
        # Preserve relative levels across crops. Legacy pilots use crop peaks.
        peak = float(row.get("recording_peak", np.abs(audio).max()))
        if peak > 0:
            audio *= 0.95 / peak
        return {
            "audio": torch.from_numpy(audio).unsqueeze(0),
            "id": row["id"],
            "domain": row["domain"],
            "category": row.get("category", row["domain"]),
            "start_native": start,
        }


def train_loader(dataset, batch_size, start_step, max_steps):
    draws = range(batch_size * start_step, batch_size * max_steps)
    # Iterator creation consumes a seed. Keep it independent of model randomness on resume.
    generator = torch.Generator().manual_seed(dataset.seed)
    return DataLoader(
        dataset, sampler=draws, batch_size=batch_size, num_workers=0, generator=generator
    )
