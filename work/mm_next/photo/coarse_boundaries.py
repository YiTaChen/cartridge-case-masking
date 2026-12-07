"""Grayscale-only estimates of Dundee's two coarse photo regions; weights fit on distinct firearms."""

from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.special import expit

SIZE = (192, 144)


def thumbnail(grey):
    pixels = np.asarray(grey)
    if pixels.dtype != np.uint8:
        if np.issubdtype(pixels.dtype, np.unsignedinteger):
            pixels = pixels.astype(np.float32) / np.iinfo(pixels.dtype).max
        pixels = np.clip(np.rint(pixels * 255), 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(pixels).resize(SIZE, Image.Resampling.BILINEAR))


@lru_cache(maxsize=1)
def weights():
    with np.load(
        Path(__file__).with_name("coarse-boundaries.npz"), allow_pickle=False
    ) as params:
        return {k: np.ascontiguousarray(params[k]) for k in params.files}


def convolution(image, w, b, stride):
    h, k, c = image.shape
    padded = np.pad(image, ((1, 1), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))[
        ::stride, ::stride
    ]
    hw = windows.shape[:2]
    return (windows.reshape(-1, c * 9) @ w.T + b).reshape(*hw, -1)


def stage(image, name, stride):
    parameters = weights()
    for j, s in enumerate((stride, 1)):
        field = convolution(
            image, parameters[name + str(j) + "w"], parameters[name + str(j) + "b"], s
        )
        image = field * expit(field)
    return image


def upsample(image):
    # Bilinear interpolation with pixel centers preserved, matching align_corners=False.
    output = image
    for axis in (0, 1):
        pos = (np.arange(output.shape[axis] * 2, dtype="f") + 0.5) * 0.5 - 0.5
        left = np.floor(pos).astype(int)
        alpha = pos - left
        shape = [1, 1, 1]
        shape[axis] = -1
        alpha = alpha.astype("f").reshape(shape)
        output = (
            np.take(output, left, axis=axis, mode="clip") * (1.0 - alpha)
            + np.take(output, left + 1, axis=axis, mode="clip") * alpha
        )
    return output


def probability_fields(image):
    h, w = image.shape
    y, x = np.mgrid[:h, :w]
    lo, hi = np.percentile(image, (1, 99))
    value = np.clip((image.astype("f") - lo) / max(20.0, hi - lo), 0.0, 1.0) * 2 - 1
    a = stage(
        np.ascontiguousarray(
            np.stack((value, 2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1), -1), dtype="f"
        ),
        "first",
        2,
    )
    b = stage(a, "second", 2)
    c = stage(b, "third", 2)
    d = stage(c, "context", 2)
    for name, skip in [("decode3", c), ("decode2", b), ("decode1", a)]:
        d = stage(np.concatenate([upsample(d), skip], axis=-1), name, 1)
    params = weights()
    return expit(d @ params["outw"].T + params["outb"])


def boundaries(raw):
    """Return the two fitted coarse circles and mask agreement with their probability fields."""
    if np.ptp(np.percentile(raw, (1, 99))) < 16:
        return None, []
    # The recovered camera rectangle supplies scale and axes, but neither its
    # starting corner nor its upright direction should change these coarse ROIs.
    orientations = (np.s_[:, :], np.s_[:, ::-1], np.s_[::-1, :], np.s_[::-1, ::-1])
    fields = sum(probability_fields(raw[axes])[axes] for axes in orientations) * .25
    h, w = fields.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    circles = []
    confidence = []
    for image in fields.transpose(2, 0, 1):
        selected = image >= 0.5
        y, x = np.where(selected)
        if len(y) < 12:
            return None, []
        cx, cy = float(x.mean()), float(y.mean())
        # These manual coarse regions are circles in original optical space. The foreground
        # area remains stable under a small local interruption or side-light shadow.
        rad = float(np.sqrt(len(y) / np.pi))
        circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad
        confidence.append(
            float(
                2
                * np.count_nonzero(circle & selected)
                / (np.count_nonzero(circle) + len(y))
            )
        )
        circles.append(
            np.array(
                [
                    (cx + 0.5) * SIZE[0] / w - 0.5,
                    (cy + 0.5) * SIZE[1] / h - 0.5,
                    rad * SIZE[0] / w,
                    rad * SIZE[1] / h,
                ]
            )
        )
    return np.stack(circles), confidence


def circle_from_mask(mask):
    if mask is None:
        return None
    rows = np.flatnonzero(np.any(mask, axis=1))
    cols = np.flatnonzero(np.any(mask, axis=0))
    if not len(rows) or not len(cols):
        return None
    w, h = mask.shape[1], mask.shape[0]
    x1, x2 = cols[0], cols[-1] + 1
    y1, y2 = rows[0], rows[-1] + 1
    return np.array(
        [
            (x1 + x2) * 0.5 / w * SIZE[0] - 0.5,
            (y1 + y2) * 0.5 / h * SIZE[1] - 0.5,
            (x2 - x1) * 0.5 / w * SIZE[0],
            (y2 - y1) * 0.5 / h * SIZE[1],
        ]
    )


def paint(shape, ellipse):
    h, w = shape
    cx, cy, rx, ry = ellipse
    x = ((np.arange(w) + 0.5) * SIZE[0] / w - 0.5 - cx) / rx
    y = ((np.arange(h) + 0.5) * SIZE[1] / h - 0.5 - cy) / ry
    return y[:, None] ** 2 + x[None, :] ** 2 <= 1.0


def select_geometry(raw, prior, protected_inner, shape):
    """Validate the proposed pair before replacing either production ROI."""
    height, width = shape
    if abs((width / height) / (SIZE[0] / SIZE[1]) - 1) > 0.10:
        return None, {"accepted": False, "reason": "不同長寬比，沿用原尺寸邊緣定位"}
    proposed, fit = boundaries(raw)
    audit = {"accepted": False, "fieldCircleAgreement": fit}
    if proposed is None or min(fit) < 0.86:
        return None, dict(audit, reason="灰階對比或整圈輪廓支持不足，沿用邊緣定位")
    outer, pin = proposed.copy()
    if (
        not 0.17 * SIZE[1] < outer[2] < 0.51 * SIZE[1]
        or not 0.16 < pin[2] / outer[2] < 0.78
    ):
        return None, dict(audit, reason="粗區半徑關係不符合開發影像涵蓋範圍")
    if np.linalg.norm(outer[:2] - pin[:2]) + pin[2] >= 0.96 * outer[2]:
        return None, dict(audit, reason="兩個粗區的包含關係不足")
    wr, wp = weights()["blend"]
    old_outer, old_inner = prior
    if old_outer is not None:
        outer = outer * (1 - wr) + np.asarray(old_outer) * wr
    if old_inner is not None:
        pin = (
            np.asarray(old_inner)
            if protected_inner
            else pin * (1 - wp) + np.asarray(old_inner) * wp
        )
    if np.linalg.norm(outer[:2] - pin[:2]) + max(pin[2:]) >= min(outer[2:]):
        return None, dict(audit, reason="融合後擊針區未完整落在端面外緣")
    return np.stack([outer, pin]), dict(
        audit,
        accepted=True,
        protectedInner=bool(protected_inner),
        reason="依全圖亮暗、紋理及兩個粗區的相對位置定位，核對外圍輪廓支持",
        geometry=[outer.tolist(), pin.tolist()],
    )
