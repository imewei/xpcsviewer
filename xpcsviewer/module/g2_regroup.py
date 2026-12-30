"""Regroup unnormalized multi-tau G2 channels by ROI membership."""

import numpy as np

from xpcsviewer.module.g2_outliers import ERROR_MODELS, ErrorModel

PIXEL_TARGETS = ("G2", "IP", "IF", "g2-per-pixel")


def _grouped_mean(
    indices: np.ndarray, values: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    means = np.bincount(indices, weights=values) / counts
    overflow = ~np.isfinite(means)
    if np.any(overflow):
        # Scale by a power of two larger than the group count to keep sums finite.
        shifts = np.frexp(counts)[1]
        scaled = np.ldexp(values, -shifts[indices])
        scaled_means = np.bincount(indices, weights=scaled)[overflow] / counts[overflow]
        shifts = shifts[overflow]
        limit = np.ldexp(np.finfo(np.float64).max, -shifts)
        means[overflow] = np.ldexp(np.clip(scaled_means, -limit, limit), shifts)
    return means


def _scaled_standard_error(
    values: np.ndarray,
    group_index: np.ndarray,
    group_first: np.ndarray,
    group_counts: np.ndarray,
) -> np.ndarray:
    """Return sqrt(sum of squared deviations) / n per group, overflow-safe."""
    # Scale before squaring, and center each group to preserve small differences.
    max_magnitude = np.zeros(group_counts.size)
    np.maximum.at(max_magnitude, group_index, np.abs(values))
    shifts = np.frexp(max_magnitude)[1]
    scaled = np.ldexp(values, -shifts[group_index])
    scaled -= scaled[group_first][group_index]
    mean_offsets = np.bincount(group_index, weights=scaled) / group_counts
    squared_deviations = np.square(scaled - mean_offsets[group_index])
    return np.ldexp(
        np.sqrt(np.bincount(group_index, weights=squared_deviations)) / group_counts,
        shifts,
    )


class G2Regrouping:
    """Cache the ROI membership and counts shared by every delay."""

    def __init__(self, static_map: np.ndarray, dynamic_map: np.ndarray) -> None:
        static_map = np.asarray(static_map)
        dynamic_map = np.asarray(dynamic_map)
        if static_map.ndim != 2 or static_map.shape != dynamic_map.shape:
            raise ValueError(
                "Static and dynamic ROI maps must have matching 2-D shapes"
            )
        for roi_map in (static_map, dynamic_map):
            if roi_map.dtype.kind not in "iu" or np.any(roi_map < 0):
                raise ValueError("ROI maps must contain nonnegative integer labels")

        self.included_mask = static_map > 0
        if not np.array_equal(self.included_mask, dynamic_map > 0):
            raise ValueError("Static and dynamic ROI maps must include the same pixels")
        if not np.any(self.included_mask):
            raise ValueError("ROI maps must include at least one pixel")

        self.static_labels = static_map[self.included_mask]
        self.static_bin_ids, static_first, self._static_index = np.unique(
            self.static_labels, return_index=True, return_inverse=True
        )
        self.static_dense_ids = self._static_index + 1
        self.dynamic_bin_ids, self._dynamic_first, self._dynamic_index = np.unique(
            dynamic_map[self.included_mask], return_index=True, return_inverse=True
        )
        self._static_to_dynamic = self._dynamic_index[static_first]
        if not np.array_equal(
            self._static_to_dynamic[self._static_index], self._dynamic_index
        ):
            raise ValueError("Each static ROI bin must belong to one dynamic ROI bin")

        self._static_pixel_counts = np.bincount(self._static_index)
        self._dynamic_pixel_counts = np.bincount(self._dynamic_index)
        self._dynamic_static_counts = np.bincount(self._static_to_dynamic)
        self._dynamic_static_first = np.unique(
            self._static_to_dynamic, return_index=True
        )[1]

    def active_pixels(self, channels: np.ndarray) -> np.ndarray:
        """Return validated float64 ``(3, n_included)`` G2, IP, IF pixel values."""
        channels = np.asarray(channels)
        expected_shape = (3, *self.included_mask.shape)
        if channels.shape != expected_shape:
            raise ValueError(f"Delay channels must have shape {expected_shape}")
        if channels.dtype.kind not in "iuf":
            raise ValueError("Delay channels must contain real numbers")

        with np.errstate(all="ignore"):
            active = channels[:, self.included_mask].astype(np.float64, copy=False)
            if not np.isfinite(active).all():
                raise ValueError(
                    "Included pixels must have finite G2, IP and IF channels"
                )
            pixel_product = active[1] * active[2]
            if not np.isfinite(pixel_product).all() or np.any(pixel_product <= 0):
                raise ValueError("Included pixels must have finite, positive IP * IF")
        return active

    @staticmethod
    def _static_g2(
        active: np.ndarray, index: np.ndarray, counts: np.ndarray
    ) -> np.ndarray:
        static_means = np.array(
            [_grouped_mean(index, channel, counts) for channel in active]
        )
        static_product = static_means[1] * static_means[2]
        if not np.isfinite(static_product).all() or np.any(static_product <= 0):
            raise ValueError(
                "Static bins must have finite, positive mean(IP) * mean(IF)"
            )
        static_g2 = static_means[0] / static_product
        if not np.isfinite(static_g2).all():
            raise ValueError("Normalized static-bin and pixel G2 must be finite")
        return static_g2

    def compute_delay(
        self,
        channels: np.ndarray,
        reject: np.ndarray | None = None,
        error_model: ErrorModel = "per-pixel",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return dynamic-bin G2 and standard error for a single G2, IP, IF slice.

        ``reject`` is a bool ``(n_included,)`` mask of pixels left out of the
        static-bin means. ``error_model`` is ``"per-pixel"`` (all pixels, rejected
        ones included) or ``"sq-group"`` (spread of static-bin G2 values).
        """
        if error_model not in ERROR_MODELS:
            raise ValueError(f"error_model must be one of {ERROR_MODELS}")
        n_included = self.static_labels.size
        if reject is not None:
            reject = np.asarray(reject)
            if reject.dtype != np.bool_ or reject.shape != (n_included,):
                raise ValueError(
                    f"reject must be a bool array of shape ({n_included},)"
                )

        active = self.active_pixels(channels)
        with np.errstate(all="ignore"):
            # Always validate the unrejected data so rejection cannot rescue input.
            static_g2 = self._static_g2(
                active, self._static_index, self._static_pixel_counts
            )
            pixel_g2 = active[0] / (active[1] * active[2])
            if not np.isfinite(pixel_g2).all():
                raise ValueError("Normalized static-bin and pixel G2 must be finite")

            if reject is not None:
                keep = ~reject
                index = self._static_index[keep]
                counts = np.bincount(index, minlength=self.static_bin_ids.size)
                if np.any(counts == 0):
                    label = self.static_bin_ids[np.argmax(counts == 0)]
                    raise ValueError(
                        f"Static bin {label} has no pixels left after outlier rejection"
                    )
                static_g2 = self._static_g2(active[:, keep], index, counts)

            g2 = _grouped_mean(
                self._static_to_dynamic, static_g2, self._dynamic_static_counts
            )
            if error_model == "per-pixel":
                error = _scaled_standard_error(
                    pixel_g2,
                    self._dynamic_index,
                    self._dynamic_first,
                    self._dynamic_pixel_counts,
                )
            else:
                error = _scaled_standard_error(
                    static_g2,
                    self._static_to_dynamic,
                    self._dynamic_static_first,
                    self._dynamic_static_counts,
                )

        if not np.isfinite(g2).all() or not np.isfinite(error).all():
            raise ValueError("Regrouped G2 and standard error must be finite")
        return g2, error


def pixel_g2_image(channels: np.ndarray, target: str) -> tuple[np.ndarray, int]:
    """Return a float64 detector image of one delay and its invalid-pixel count."""
    if not (
        isinstance(channels, np.ndarray)
        and channels.dtype.kind in "iuf"
        and channels.ndim == 3
        and channels.shape[0] == 3
    ):
        raise ValueError("channels must be a real numeric (3, y, x) array")
    if target not in PIXEL_TARGETS:
        raise ValueError(f"target must be one of {PIXEL_TARGETS}")
    with np.errstate(all="ignore"):
        channels = channels.astype(np.float64)
        if target != "g2-per-pixel":
            return channels[PIXEL_TARGETS.index(target)], 0
        g2, ip, i_future = channels
        product = ip * i_future
        ratio = g2 / product
    # A negative product gives a finite ratio, so test its sign too.
    valid = np.isfinite(product) & (product > 0) & np.isfinite(ratio)
    return np.where(valid, ratio, np.nan), int((~valid).sum())


def pixel_image_levels(img: np.ndarray) -> tuple[float, float]:
    """Return colour levels: the 1-99 percentile of the finite pixels."""
    finite = np.asarray(img, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return (0.0, 1.0)  # nothing finite to scale by
    low, high = (float(q) for q in np.percentile(finite, (1, 99)))
    if low == high:  # constant image: widen so the colour scale has a range
        half = 0.5 * abs(low) if low != 0.0 else 0.5
        return (low - half, high + half)
    return (low, high)
