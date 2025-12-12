import math
from typing import List, Tuple
import numpy as np
from pydub import AudioSegment


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def _autocorr_fundamental(signal: np.ndarray, sr: int, fmin=50, fmax=500) -> float:
    """Estimate fundamental frequency using autocorrelation peak search.

    Returns 0.0 when no reliable pitch found.
    """
    if len(signal) < 2:
        return 0.0

    # normalize
    signal = signal.astype(np.float64)
    signal = signal - np.mean(signal)
    # window
    w = np.hanning(len(signal))
    signal = signal * w

    corr = np.correlate(signal, signal, mode='full')
    corr = corr[len(corr) // 2 :]
    if np.all(corr == 0):
        return 0.0

    # search for peak in allowed lag range
    lag_min = int(sr / fmax)
    lag_max = int(sr / fmin)
    if lag_max <= lag_min:
        return 0.0
    corr_segment = corr[lag_min:lag_max]
    peak = np.argmax(corr_segment) + lag_min
    peak_val = corr[peak]

    # crude voicing decision: peak should be significant compared to 0-lag
    if corr[0] <= 0:
        return 0.0
    if peak_val < 0.3 * corr[0]:
        return 0.0

    f0 = float(sr / peak)
    return f0


def detect_genders(audio_path: str, segments: List[Tuple[float, float]], min_duration: float = 0.1) -> List[str]:
    """Detect gender for each segment.

    Args:
      audio_path: path to mono or stereo wav file (any format pydub supports).
      segments: list of (start_sec, end_sec) tuples.
      min_duration: skip segments shorter than this (return 'unknown').

    Returns:
      list of labels: 'male', 'female', or 'unknown' same length as segments.
    """
    aud = AudioSegment.from_file(audio_path)
    sr = aud.frame_rate
    results: List[str] = []

    for start, end in segments:
        dur = end - start
        if dur < min_duration or start >= end:
            results.append('unknown')
            continue

        start_ms = int(max(0, start * 1000))
        end_ms = int(min(len(aud), end * 1000))
        seg = aud[start_ms:end_ms]

        # convert to numpy
        samples = np.array(seg.get_array_of_samples())
        if seg.channels > 1:
            samples = samples.reshape((-1, seg.channels))
            samples = samples.mean(axis=1).astype(samples.dtype)

        # quick energy check
        if _rms(samples) < 500:  # empirical threshold for silence/noise
            results.append('unknown')
            continue

        # window to 60-500 ms for pitch analysis if long
        if len(samples) > sr * 1:
            # take center 1 second
            center = len(samples) // 2
            half = sr // 2
            samples = samples[max(0, center - half) : min(len(samples), center + half)]

        f0 = _autocorr_fundamental(samples, sr, fmin=70, fmax=500)

        if f0 == 0.0:
            results.append('unknown')
        elif f0 < 175:
            results.append('male')
        else:
            results.append('female')

    return results
