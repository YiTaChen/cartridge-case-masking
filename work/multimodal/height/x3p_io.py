"""Read the scalar surface grid and data-validity bits of the known X3P archives."""
from __future__ import annotations
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np


def read_x3p(path):
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read('main.xml'))
        for element in root.iter():
            element.tag = element.tag.rsplit('}', 1)[-1]
        grid = root.find('.//MatrixDimension')
        nx, ny, nz = (int(grid.findtext('Size' + axis, '1')) for axis in 'XYZ')
        if nz != 1 or min(nx, ny) < 2:
            raise ValueError(f'{path}: expected a scalar topography grid; got {nx} × {ny} × {nz}')
        data_path = root.findtext('.//PointDataLink') or 'bindata/data.bin'
        raw = archive.read(data_path)
        axis = root.find('.//Axes/CZ')
        kind = axis.findtext('DataType', 'F').upper()
        byte_width, trailing = divmod(len(raw), nx * ny)
        if trailing or byte_width not in (2, 4, 8) or (kind in ('D', 'F') and byte_width not in (4, 8)):
            raise ValueError(f'{path}: unusual point data type {kind} and byte width {byte_width}')
        dtype = f'<{"f" if kind in ("D", "F") else "i"}{byte_width}'
        image = np.frombuffer(raw, dtype).reshape(ny, nx).astype(np.float32)
        increment = float(axis.findtext('Increment', '1'))
        offset = float(axis.findtext('Offset', '0'))
        image = image * increment + offset
        valid = np.isfinite(image)
        validity_name = root.findtext('.//ValidPointsLink')
        if not validity_name:
            validity_name = next((name for name in archive.namelist() if name.rsplit('/', 1)[-1].lower() == 'validpoints.bin'), None)
        if validity_name:
            bits = np.frombuffer(archive.read(validity_name), dtype=np.uint8)
            if len(bits) != (valid.size + 7) // 8:
                raise ValueError(f'{path}: unexpected validity mask size')
            valid &= np.unpackbits(bits, bitorder='little')[:valid.size].reshape(valid.shape).astype(bool)
        image[~valid] = np.nan
        dx = float(root.findtext('.//Axes/CX/Increment', '1'))
        dy = float(root.findtext('.//Axes/CY/Increment', '1'))
        return image, valid, {'native_size_xy':[nx, ny], 'xy_spacing_metadata':[dx, dy], 'z_increment':increment,
                              'z_offset':offset, 'validity_bits':validity_name or '', 'native_dtype':dtype}


def height_gray(image, valid):
    """Preserve native raster aspect and map valid p01–p99 to the byte range."""
    result = np.full(image.shape, 127, dtype=np.uint8)
    if not valid.any():
        return result, (None, None)
    lo, hi = map(float, np.percentile(image[valid], (1, 99)))
    if hi > lo:
        result[valid] = np.rint(np.clip((image[valid] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    return result, (lo, hi)
