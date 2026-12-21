"""Bounded range-only acquisition of mini30. No full-archive fallback."""
import argparse
from collections import defaultdict
import hashlib
import concurrent.futures
import time
import threading
import urllib.error
import io
import json
from pathlib import Path, PurePosixPath
import re
import ssl
import tarfile
import urllib.request
import zipfile

import certifi
import numpy as np
import soundfile as sf
import yaml

from harmonic_codec.data.manifest import rank

MIB = 1024**2
MUSIC = "https://zenodo.org/records/3338373/files/musdb18hq.zip?download=1"
CACHE = Path("data/.mini30-ranges")
SEED = 1234
LOCK = threading.Lock()


def fetch(url, first, last):
    for attempt in range(3):
        try:
            return request_range(url, first, last)
        except (TimeoutError, urllib.error.URLError, ConnectionError) as error:
            if attempt == 2:
                raise
            print("Retry", error, flush=True)
            time.sleep(5 * (attempt+1))


def request_range(url, first, last):
    """Charge the full requested amount before opening a connection, even on failure."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{url}:{first}-{last}".encode()).hexdigest()
    cached = CACHE/key
    if cached.exists():
        blob = cached.read_bytes()
        return blob[8:], int.from_bytes(blob[:8], "big")
    with LOCK:
        ledger = CACHE/"reserved.txt"
        used = int(ledger.read_text()) if ledger.exists() else 0
        size = last-first+1
        # Leave margin for headers, redirects and error responses.
        if size <= 0 or used + size > 230_000_000:
            raise ValueError("Transfer limit reached")
        ledger.write_text(str(used+size))
    print("Range", first, last, url, flush=True)
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}",
                                                 "Accept-Encoding": "identity"})
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=120, context=ctx) as response:
        cr = response.headers.get("Content-Range", "")
        if response.status != 206 or not cr.startswith(f"bytes {first}-{last}/"):
            raise ValueError(f"Partial download unavailable for {url}: {cr}")
        body = response.read(size)
        if len(body) != size:
            raise ValueError("Incomplete HTTP range")
        total = int(cr.split("/")[-1])
        cached.write_bytes(total.to_bytes(8, "big")+body)
        return body, total


def clip(raw, sr, channels):
    """Choose a contiguous 5–10 second excerpt with an audible central crop."""
    with sf.SoundFile(io.BytesIO(raw)) as f:
        if f.samplerate != sr or f.channels != channels or f.subtype != "PCM_16":
            raise ValueError(f"Unexpected WAV {f.samplerate} {f.channels} {f.subtype}")
        x = f.read(dtype="int16", always_2d=True)
    if len(x) < 5*sr:
        return None
    length = min(len(x), 10*sr)
    for start in range(0, len(x)-length+1, sr):
        excerpt = x[start:start+length]
        mono = excerpt.mean(axis=1)/32768
        center = len(mono)//2
        core = mono[center-3*sr//2:center+3*sr//2]
        if np.mean(core**2) < 1e-5:
            continue
        wav = io.BytesIO()
        sf.write(wav, excerpt, sr, format="WAV", subtype="PCM_16")
        return wav.getvalue(), start/sr, (start+length)/sr
    return None


def store(root, rel, result, url, member, release):
    raw, start, end = result
    dest = root/rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.read_bytes() != raw:
            raise FileExistsError(dest)
    else:
        with dest.open("xb") as f:
            f.write(raw)
    print(rel, start, end, flush=True)
    meta = dict(source=url, archive_member=member, path=str(rel), version=release,
                seed=SEED, start_seconds=start, end_seconds=end,
                sha256=hashlib.sha256(raw).hexdigest())
    dest.with_suffix(".source.json").write_text(json.dumps(meta, indent=2))


def speech(root, counts):
    for name, split in zip(("train-clean-100", "dev-clean", "test-clean"), ("train", "validation", "test")):
        needed = counts[split]
        url = f"https://www.openslr.org/resources/60/{name}.tar.gz"
        prefix = io.BytesIO()
        limit = 48 if split == "train" else 12
        for start in range(0, limit*MIB, 4*MIB):
            body, _ = fetch(url, start, start+4*MIB-1)
            prefix.seek(0, 2)
            prefix.write(body)
            prefix.seek(0)
            candidates = defaultdict(list)
            try:
                with tarfile.open(fileobj=prefix, mode="r|gz") as archive:
                    for m in archive:
                        rel = PurePosixPath(m.name)
                        if (not m.isfile() or rel.parts[:2] != ("LibriTTS", name)
                                or len(rel.parts) != 5 or ".." in rel.parts
                                or rel.suffix != ".wav" or m.size > 8*MIB):
                            continue
                        result = clip(archive.extractfile(m).read(), 24000, 1)
                        if result:
                            candidates[rel.parts[2]].append((rel, result))
            except (tarfile.ReadError, EOFError):
                pass  # A prefix normally ends mid-member.
            ordered = sorted((i, rank(str(rel), SEED), rel, result)
                             for group in candidates.values()
                             for i, (rel, result) in enumerate(group))
            if len(ordered) >= needed and (len(candidates) >= min(needed, 3) or start+4*MIB >= limit*MIB):
                selected = {str(rel) for _, _, rel, _ in ordered[:needed]}
                # Preserve superseded pilot excerpts outside the indexed raw tree.
                for sidecar in (root/"LibriTTS"/name).glob("*/*/*.source.json"):
                    old = json.loads(sidecar.read_text())
                    if old["source"] != url or old["path"] in selected:
                        continue
                    wav = sidecar.with_suffix("").with_suffix(".wav")
                    if hashlib.sha256(wav.read_bytes()).hexdigest() != old["sha256"]:
                        raise ValueError(f"Local changes to {wav}")
                    dest = CACHE/"prior"/wav.relative_to(root)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    wav.rename(dest)
                    sidecar.rename(dest.with_suffix(".source.json"))
                for _, _, rel, result in ordered[:needed]:
                    store(root, rel, result, url, str(rel), "OpenSLR 60")
                break
        else:
            raise ValueError(f"Insufficient eligible WAVs in prefix of {name}")


class RemoteZip(io.RawIOBase):
    """Cache the directory tail and a prefix of each selected ZIP member."""
    def __init__(self, url):
        self.url = url
        _, self.size = fetch(url, 0, 127)
        self.position = 0
        self.offset = self.size-262144
        self.block, _ = fetch(url, self.offset, self.size-1)

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, n=-1):
        left = self.size-self.position
        n = left if n < 0 else min(n, left)
        if n <= 0:
            return b""
        if not self.offset <= self.position <= self.offset+len(self.block)-n:
            self.offset = self.position
            self.block, _ = fetch(self.url, self.offset, self.offset+min(left, max(n, 3*MIB))-1)
        idx = self.position-self.offset
        self.position += n
        return self.block[idx:idx+n]


def music(root, url, counts):
    with zipfile.ZipFile(RemoteZip(url)) as archive:
        # Warm the range cache concurrently. ZIP extraction itself stays serial.
        needed = counts.copy()
        jobs = []
        for entry in sorted(archive.namelist(), key=lambda s: rank(s, SEED)):
            match = re.search(r"(?:^|/)(train|test)/([^/]+)/mixture.wav$", entry)
            if match:
                part, track = match.groups()
                split = "test" if part == "test" else (
                    "validation" if int(rank(track, SEED), 16)%100 < 15 else "train")
                if needed[split]:
                    offset = archive.getinfo(entry).header_offset
                    jobs.append((url, offset, offset+3*MIB-1))
                    needed[split] -= 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda job: fetch(*job), jobs))
        needed = counts.copy()
        for entry in sorted(archive.namelist(), key=lambda s: rank(s, SEED)):
            match = re.search(r"(?:^|/)(train|test)/([^/]+)/mixture.wav$", entry)
            if not match:
                continue
            part, track = match.groups()
            if track in (".", ".."):
                continue
            split = "test" if part == "test" else (
                "validation" if int(rank(track, SEED), 16)%100 < 15 else "train")
            if not needed[split]:
                continue
            with archive.open(entry) as src:
                result = clip(src.read(15*44100*4+4096), 44100, 2)
            if not result:
                continue
            store(root, Path("musdb18hq", part, track, "mixture.wav"), result, url,
                  entry, "Zenodo 3338373 v1.0.0")
            needed[split] -= 1
            if not any(needed.values()):
                break
        if any(needed.values()):
            raise ValueError(needed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=["speech", "music"])
    p.add_argument("--music-url", default=MUSIC)
    args = p.parse_args()
    cfg = yaml.safe_load(Path("configs/data/mixed_24k.yaml").read_text())
    root = Path(cfg["root"])
    counts = cfg["profiles"]["mini30"]
    if args.domain == "speech":
        speech(root, counts)
    else:
        music(root, args.music_url, counts)
