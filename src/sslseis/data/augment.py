"""Augmentations for the contrastive branch, on arrays of shape (C, L)."""

from __future__ import annotations

import numpy as np

__all__ = [
    "Compose",
    "TimeShift",
    "AmplitudeScale",
    "AddNoiseSNR",
    "ChannelDropout",
    "PolarityFlip",
    "RotateHorizontal",
    "FrequencyMask",
    "build_augmentation",
]


class Augmentation:
    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def _check(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2:
            raise ValueError(f"expected shape (C, L), got {x.shape}")
        return x.astype(np.float32, copy=True)


class Compose(Augmentation):
    def __init__(self, transforms: list[Augmentation]) -> None:
        self.transforms = transforms

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        for transform in self.transforms:
            x = transform(x, rng)
        return x

    def __len__(self) -> int:
        return len(self.transforms)


class TimeShift(Augmentation):
    """Circular shift in time."""

    def __init__(self, max_shift_samples: int) -> None:
        self.max_shift_samples = int(max_shift_samples)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = self._check(x)
        if self.max_shift_samples <= 0:
            return x
        shift = int(rng.integers(-self.max_shift_samples, self.max_shift_samples + 1))
        return np.roll(x, shift, axis=-1)


class AmplitudeScale(Augmentation):
    """Same factor for all components: independent factors would change the polarisation."""

    def __init__(self, log_sigma: float = 0.2) -> None:
        self.log_sigma = float(log_sigma)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = self._check(x)
        return x * np.float32(np.exp(rng.normal(0.0, self.log_sigma)))


class AddNoiseSNR(Augmentation):
    """Gaussian noise at a random SNR."""

    def __init__(self, snr_db_range: tuple[float, float] = (5.0, 30.0)) -> None:
        self.snr_db_range = (float(snr_db_range[0]), float(snr_db_range[1]))

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = self._check(x)
        snr_db = rng.uniform(*self.snr_db_range)
        signal_power = float(np.mean(x**2))
        if signal_power <= 0:
            return x
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise = rng.normal(0.0, np.sqrt(noise_power), size=x.shape).astype(np.float32)
        return x + noise


class ChannelDropout(Augmentation):
    """Zeroes one component (missing channel)."""

    def __init__(self, p: float = 0.1) -> None:
        self.p = float(p)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = self._check(x)
        if x.shape[0] < 2 or rng.random() >= self.p:
            return x
        x[int(rng.integers(0, x.shape[0]))] = 0.0
        return x


class PolarityFlip(Augmentation):
    """Flips the sign of all components. Not valid for tasks that use first-motion polarity."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = float(p)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = self._check(x)
        return -x if rng.random() < self.p else x


class RotateHorizontal(Augmentation):
    """Random rotation of the horizontal components (ZNE order)."""

    def __init__(self, z_index: int = 0) -> None:
        self.z_index = int(z_index)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = self._check(x)
        if x.shape[0] != 3:
            return x
        horizontals = [i for i in range(3) if i != self.z_index]
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        n, e = x[horizontals[0]].copy(), x[horizontals[1]].copy()
        x[horizontals[0]] = cos_t * n - sin_t * e
        x[horizontals[1]] = sin_t * n + cos_t * e
        return x


class FrequencyMask(Augmentation):
    """Zeroes a random frequency band, the same for all components.

    Signal-domain analogue of the frequency masking in SpecAugment (Park et al., 2019).
    """

    def __init__(self, max_width_hz: float, sampling_rate: int, band_hz=(1.0, 45.0)) -> None:
        self.max_width_hz = float(max_width_hz)
        self.sampling_rate = int(sampling_rate)
        self.band_hz = (float(band_hz[0]), float(band_hz[1]))

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = self._check(x)
        width = float(rng.uniform(0.0, self.max_width_hz))
        lo = float(rng.uniform(self.band_hz[0], max(self.band_hz[0], self.band_hz[1] - width)))
        spectrum = np.fft.rfft(x, axis=-1)
        freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / self.sampling_rate)
        spectrum[..., (freqs >= lo) & (freqs < lo + width)] = 0.0
        return np.fft.irfft(spectrum, n=x.shape[-1], axis=-1).astype(np.float32)


def build_augmentation(aug_cfg, sampling_rate: int) -> Compose:
    transforms: list[Augmentation] = []

    if aug_cfg.time_shift.enabled:
        transforms.append(TimeShift(int(aug_cfg.time_shift.max_shift_s * sampling_rate)))
    if aug_cfg.amplitude_scale.enabled:
        transforms.append(AmplitudeScale(aug_cfg.amplitude_scale.log_sigma))
    if aug_cfg.add_noise_snr.enabled:
        transforms.append(AddNoiseSNR(tuple(aug_cfg.add_noise_snr.snr_db_range)))
    if aug_cfg.channel_dropout.enabled:
        transforms.append(ChannelDropout(aug_cfg.channel_dropout.p))
    if aug_cfg.polarity_flip.enabled:
        transforms.append(PolarityFlip(aug_cfg.polarity_flip.p))
    if aug_cfg.rotate_horizontal.enabled:
        transforms.append(RotateHorizontal())
    if "frequency_mask" in aug_cfg and aug_cfg.frequency_mask.enabled:
        transforms.append(FrequencyMask(aug_cfg.frequency_mask.max_width_hz, sampling_rate))
    if "time_warp" in aug_cfg and aug_cfg.time_warp.enabled:
        raise ValueError("time_warp is not supported: it changes the relative arrival times of P and S")

    if not transforms:
        raise ValueError("no augmentation enabled: the two views would be identical")
    return Compose(transforms)
