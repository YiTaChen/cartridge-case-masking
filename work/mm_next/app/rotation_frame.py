"""Find editor-added raster borders and map working predictions to the input grid."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import affine_transform
from scipy.spatial import ConvexHull, QhullError


@dataclass(frozen=True)
class RotationFrame:
    shape: tuple[int, int]
    source_shape: tuple[int, int]
    matrix: np.ndarray
    offset: np.ndarray
    angle: float = 0.

    def working(self, image):
        """Resample the enclosed rectangle with the source's pixel spacing."""
        source = np.asarray(image)
        if source.ndim == 3:
            return np.stack([self.working(plane) for plane in np.moveaxis(source, -1, 0)], axis=-1)
        return affine_transform(source, self.matrix, self.offset, output_shape=self.shape,
                                order=1, mode='nearest', prefilter=False)

    def restore(self, mask):
        if mask is None:
            return None
        inverse = np.linalg.inv(self.matrix)
        return affine_transform(np.asarray(mask, bool), inverse, -inverse @ self.offset,
                                output_shape=self.source_shape, order=0, prefilter=False)


def round_frame(hull, shape, scale):
    """Recover the occupied scale when the scan has a complete circular silhouette."""
    h, w = shape
    center = (hull.max(axis=0)+hull.min(axis=0))/2
    span = np.ptp(hull, axis=0) + 1
    if min(span) < .57*min(shape) or max(span) > .88*min(shape) or min(span) < .91*max(span):
        return None
    if np.any(np.abs(center-np.array((w-1,h-1))/2) > .085*np.array((w,h))):
        return None
    radius = np.linalg.norm(hull-center,axis=1)
    if np.quantile(radius,.90) > 1.08*np.quantile(radius,.10):
        return None
    size = round(max(span)*1.035*min(scale))
    sy, sx = scale
    full = (round(h*sy),round(w*sx))
    offset = (center[::-1]+.5)*scale-.5 - (size-1)/2
    return RotationFrame((size,size),full,np.eye(2),offset)


def find_frame(image, *, tight_round=False):
    """Fit a rectangle only when all four corners share an outer matte."""
    source = ImageOps.exif_transpose(image).convert('RGB')
    reduced = source.copy()
    reduced.thumbnail((240, 240), Image.Resampling.LANCZOS)
    data = np.asarray(reduced, dtype=np.int16)
    h, w = data.shape[:2]
    corners = data[[0, 0, -1, -1], [0, -1, 0, -1]]
    if np.max(np.ptp(corners, axis=0)) > 2:
        return None
    sy, sx = source.height/h, source.width/w
    content = np.max(np.abs(data - corners[0]), axis=2) > 9
    if not (.30 if tight_round else .37) < content.mean() < .91:
        return None
    y, x = np.nonzero(content)
    points = np.column_stack((x, y))
    try:
        footprint = ConvexHull(points)
    except QhullError:
        return None
    hull = points[footprint.vertices]
    edge = np.roll(hull, -1, axis=0) - hull
    phases = np.unique(np.round(np.arctan2(edge[:, 1], edge[:, 0]) % (np.pi / 2), 4))
    cs, sn = np.cos(phases), np.sin(phases)
    abscissa = hull[:, 0, None] * cs + hull[:, 1, None] * sn
    ordinate = -hull[:, 0, None] * sn + hull[:, 1, None] * cs
    widths, heights = np.ptp(abscissa, axis=0) + 1, np.ptp(ordinate, axis=0) + 1
    k = int(np.argmin(widths * heights))
    width, height = widths[k], heights[k]
    area = width * height
    tilted = min(phases[k], np.pi / 2 - phases[k]) >= np.deg2rad(5)
    if not tilted or not .38 < area / (w * h) < .86 or footprint.volume / area < .95:
        return round_frame(hull, (h,w), np.array((sy,sx))) if tight_round else None
    x0, y0 = abscissa[:, k].min(), ordinate[:, k].min()
    c, s = cs[k], sn[k]
    midpoint = np.array((x0 + width / 2, y0 + height / 2))
    axes = np.array(((c, -s), (s, c)))
    if np.any(np.abs(axes @ midpoint - np.array((w,h)) / 2) > .08 * np.array((w,h))):
        return None
    px, py = (points @ axes).T
    # Real rotated corners have content near all four vertices of the same quadrilateral.
    for qx in (x0, x0 + width):
        for qy in (y0, y0 + height):
            if not ((abs(px-qx) < .13*width) & (abs(py-qy) < .13*height)).any():
                return None
    spacing = (sx + sy)/2
    forward = np.diag((sx, sy)) @ axes
    crop = np.array((x0+1, y0+1))
    offset = forward @ crop + np.array(((sx-1)/2, (sy-1)/2))
    shape = (round((height-2)*spacing), round((width-2)*spacing))
    if min(shape) < 64:
        return None
    return RotationFrame(shape, (source.height,source.width), forward[::-1, ::-1] / spacing,
                         offset[::-1], float(np.degrees(phases[k])))


def without_rotation_frame(image):
    """Return a small rectified preview for input-family detection."""
    thumbnail = ImageOps.exif_transpose(image).convert('RGB')
    thumbnail.thumbnail((240, 240), Image.Resampling.LANCZOS)
    frame = find_frame(thumbnail, tight_round=True)
    return None if frame is None else Image.fromarray(frame.working(thumbnail))
