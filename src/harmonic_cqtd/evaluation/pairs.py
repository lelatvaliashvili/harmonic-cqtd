"""Waveform metrics for aligned mono pairs. Missing observations remain null."""

import librosa
import numpy as np
import torch

from .spectral import objective_metrics
from .perceptual import estoi


def log_mel(audio, sr, *, n_fft=1024, hop=256, bands=80, fmax=None):
    """Project STFT magnitude onto a mel bank, then take the natural logarithm."""
    spec = librosa.feature.melspectrogram(
        y=np.asarray(audio), sr=sr, n_fft=n_fft, hop_length=hop, n_mels=bands, fmax=fmax, power=1
    )
    return np.log(np.maximum(1e-5, spec))


def pitch_metrics(x, y, sr):
    """Use pYIN on monophonic clips only. Report voicing disagreement separately."""
    frame, hop = 2048, 256

    def track(z):
        return librosa.pyin(
            z,
            sr=sr,
            fmin=60,
            fmax=min(1200, sr / 3),
            frame_length=frame,
            hop_length=hop,
            center=False,
        )[0]

    a, b = track(x), track(y)
    voiced = np.isfinite(a)
    both = voiced & np.isfinite(b)
    # F0 RMSE measures pitch deviation in Hz over jointly voiced frames.
    result = dict(
        f0_rmse_hz=float(np.sqrt(np.mean((a[both] - b[both]) ** 2))) if both.any() else None,
        voiced_pairs=int(both.sum()),
        voicing_error=float(np.mean(voiced != np.isfinite(b))),
        # harmonic_energy_mae_db=None,
    )
    # Custom harmonic energy error disabled pending validation.
    # harmonics = 8
    # if not voiced.any():
    #     return result
    # # Compare power around each reference partial, including missed voiced frames.
    # power = [
    #     np.abs(librosa.stft(z, n_fft=frame, hop_length=hop, center=False)) ** 2 for z in (x, y)
    # ]
    # errors = []
    # for i in np.flatnonzero(voiced):
    #     for h in range(1, harmonics + 1):
    #         k = round(h * a[i] * frame / sr)
    #         if k + 1 >= len(power[0]):
    #             break
    #         ref, pred = [float(p[k - 1 : k + 2, i].sum()) for p in power]
    #         if ref > power[0][:, i].max() * 1e-6:
    #             errors.append(abs(10 * np.log10((pred + 1e-12) / (ref + 1e-12))))
    # if errors:
    #     result["harmonic_energy_mae_db"] = float(np.mean(errors))
    return result


def evaluate_pair(reference, estimate, sample_rate, category, *, monophonic=False, mel=None):
    def array(z):
        return torch.as_tensor(z).detach().cpu().double().numpy()

    x, y = map(array, (reference, estimate))
    scores = objective_metrics(x, y)
    # Mel L1 averages absolute differences across log-mel bands and frames.
    scores["mel_l1"] = float(
        np.abs(
            log_mel(x, sample_rate, **(mel or {})) - log_mel(y, sample_rate, **(mel or {}))
        ).mean()
    )
    scores["estoi"] = None
    if category == "speech":
        try:
            scores["estoi"] = estoi(x, y, sample_rate)
        except ValueError:
            pass  # Too little active speech to measure intelligibility.
    if monophonic:
        scores.update(pitch_metrics(x, y, sample_rate))
    return scores
