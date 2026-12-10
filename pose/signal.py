"""Signal processing: smoothing filters, geometry, cadence and cycle segmentation."""
import math
from collections import deque

import numpy as np


def ema_alpha(dt, tau):
    """Weight of a new sample in an exponential moving average with time constant tau."""
    return 1.0 - math.exp(-dt / max(tau, 1e-6))


def angle_between(u, v):
    n = np.linalg.norm(u) * np.linalg.norm(v)
    if n < 1e-9:
        return float("nan")
    return math.degrees(math.acos(float(np.clip(np.dot(u, v) / n, -1.0, 1.0))))


def angle3(a, b, c):
    """Angle ABC in degrees."""
    return angle_between(a - b, c - b)


def pos(x):
    return max(0.0, x) if np.isfinite(x) else 0.0


def nanmedian(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return float(np.median(v)) if len(v) else float("nan")


def value_range(x):
    """max - min ignoring NaN; NaN if there is nothing to measure."""
    return float(np.nanmax(x) - np.nanmin(x)) if np.isfinite(x).any() else float("nan")


def gaussian_smooth(x, sigma_samples):
    if sigma_samples <= 0 or len(x) < 3:
        return x
    r = int(3 * sigma_samples)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_samples) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(x, r, mode="edge"), k, mode="valid")


def jerk_cost(t, x, fs=60.0):
    """Log dimensionless jerk of one cycle of signal x (higher = less smooth)."""
    if len(t) < 8 or t[-1] - t[0] <= 0:
        return float("nan")
    tt = np.arange(t[0], t[-1], 1.0 / fs)
    if len(tt) < 8:
        return float("nan")
    xx = gaussian_smooth(np.interp(tt, t, x), sigma_samples=0.03 * fs)
    dt = 1.0 / fs
    v = np.gradient(xx, dt)
    j = np.gradient(np.gradient(v, dt), dt)
    vpeak = np.max(np.abs(v))
    if vpeak < 1e-9:
        return float("nan")
    T = tt[-1] - tt[0]
    return float(math.log(max((T ** 3 / vpeak ** 2) * np.sum(j ** 2) * dt, 1e-12)))


class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al. 2012) for landmark arrays.
    (3, 5) keeps ~95 % of true knee range of motion at 30 fps with ~2 deg jitter."""

    def __init__(self, min_cutoff=3.0, beta=5.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.t_prev = self.x_prev = self.dx_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))

    def __call__(self, t, x):
        x = np.asarray(x, dtype=float)
        if self.t_prev is None or t - self.t_prev > 0.5:   # first frame or after a gap
            self.t_prev, self.x_prev, self.dx_prev = t, x, np.zeros_like(x)
            return x
        dt = max(t - self.t_prev, 1e-3)
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * (x - self.x_prev) / dt + (1 - a_d) * self.dx_prev
        a = self._alpha(self.min_cutoff + self.beta * np.abs(dx_hat), dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.t_prev, self.x_prev, self.dx_prev = t, x_hat, dx_hat
        return x_hat


class RateEstimator:
    """Cadence from the dominant spectral peak over a sliding window."""

    def __init__(self, band_hz, fs=30.0):
        self.band = band_hz
        self.window = max(8.0, 3.0 / band_hz[0])  # >= 3 cycles of the slowest rate
        self.fs = fs
        self.t, self.x = deque(), deque()

    def push(self, t, x):
        if not np.isfinite(x):
            return
        self.t.append(t)
        self.x.append(x)
        while t - self.t[0] > self.window:
            self.t.popleft()
            self.x.popleft()

    def estimate(self):
        """Returns (frequency Hz, confidence 0-1) or (nan, 0)."""
        if len(self.t) < 20 or self.t[-1] - self.t[0] < 2.0 / self.band[0]:
            return float("nan"), 0.0
        t = np.asarray(self.t)
        tt = np.arange(t[0], t[-1], 1.0 / self.fs)
        xx = np.interp(tt, t, np.asarray(self.x))
        xx = xx - np.polyval(np.polyfit(tt - tt[0], xx, 1), tt - tt[0])
        xx *= np.hanning(len(xx))
        n = 1 << int(math.ceil(math.log2(len(xx) * 8)))
        spec = np.abs(np.fft.rfft(xx, n)) ** 2
        freqs = np.fft.rfftfreq(n, 1.0 / self.fs)
        band = (freqs >= self.band[0]) & (freqs <= self.band[1])
        if not band.any():
            return float("nan"), 0.0
        idx = np.flatnonzero(band)
        k = idx[np.argmax(spec[idx])]
        shift = 0.0
        if 0 < k < len(spec) - 1:   # parabolic interpolation of the peak
            a, b, c = spec[k - 1], spec[k], spec[k + 1]
            denom = a - 2 * b + c
            shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
        f = freqs[k] + shift * (freqs[1] - freqs[0])
        near = np.abs(freqs - f) <= 0.08
        conf = float(spec[near & band].sum() / max(spec[band].sum(), 1e-12))
        return float(f), conf


class CycleDetector:
    """Segments movement cycles from hysteresis crossings of the de-meaned cycle signal."""

    def __init__(self, band_hz):
        self.min_period = 1.0 / band_hz[1]
        self.max_period = 1.0 / band_hz[0]
        self.mean = self.amp = None
        self.state = 0
        self.t_start = None   # last rising crossing (= cycle start)
        self.t_half = None    # falling crossing inside the current cycle
        self.t_prev = self.d_prev = None

    def update(self, t, x, expected_period=None):
        """Returns ('cycle', t_start, t_end) | ('reset', t) | None."""
        if not np.isfinite(x):
            return None
        if self.mean is None:
            self.mean, self.amp, self.t_prev = x, 0.0, t
            return None
        t_prev, self.t_prev = self.t_prev, t
        a = ema_alpha(max(t - t_prev, 1e-3), 2.0 * (expected_period or self.max_period))
        self.mean += a * (x - self.mean)
        d = x - self.mean
        self.amp += a * (abs(d) - self.amp)
        h = 0.3 * self.amp
        d_prev, self.d_prev = self.d_prev, d
        if self.amp < 1e-6:
            return None

        def crossing(level):
            # interpolate between frames: at 30 fps one frame is ~4 % of a revolution
            if d_prev is None or d == d_prev:
                return t
            frac = float(np.clip((level - d_prev) / (d - d_prev), 0.0, 1.0))
            return t_prev + frac * (t - t_prev)

        event = None
        if self.state <= 0 and d > h:
            if self.state == -1:
                event = self._rising(crossing(h), expected_period)
            self.state = 1
        elif self.state >= 0 and d < -h:
            self.state = -1
            self.t_half = crossing(-h)
        return event

    def _rising(self, t, expected):
        if self.t_start is None:
            self.t_start = t
            return ("reset", t)
        period = t - self.t_start
        lo, hi = self.min_period, self.max_period
        if expected:
            lo, hi = max(lo, 0.55 * expected), min(hi, 1.7 * expected)
        if period < lo:
            return None  # noise crossing; keep accumulating the current cycle
        start, half = self.t_start, self.t_half
        self.t_start = t
        if period > hi or half is None or not (start < half < t):
            return ("reset", t)  # pause / lost tracking: drop this cycle
        return ("cycle", start, t)
