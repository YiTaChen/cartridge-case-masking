"""Bounded, in-memory validation for uploaded images and archives."""
from __future__ import annotations

from io import BytesIO
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import stat
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

MAX_UPLOAD = 35 * 1024 * 1024
IMAGE_PIXELS = 16_000_000
MULTI_VIEW_PIXELS = 3_000_000
IMAGE_FORMATS = {'PNG', 'JPEG', 'TIFF', 'WEBP', 'BMP'}
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp', '.bmp'}


def verify_size(path):
    if not 0 < path.stat().st_size <= MAX_UPLOAD:
        raise ValueError('單檔必須小於 35 MB。')


def raster(source, maximum=IMAGE_PIXELS):
    with Image.open(source) as opened:
        if opened.format not in IMAGE_FORMATS or getattr(opened, 'n_frames', 1) != 1:
            raise ValueError('需上傳單張 PNG、JPEG、TIFF、WebP 或 BMP。')
        width, height = opened.size
        if min(width, height) < 64 or width * height > maximum:
            raise ValueError(f'影像需至少 64 × 64，且不超過 {maximum:,} 像素。')
        display = ImageOps.exif_transpose(opened)
        if 'A' in display.getbands() or 'transparency' in display.info:
            background = Image.new('RGBA', display.size, (255, 255, 255, 255))
            background.alpha_composite(display.convert('RGBA'))
            return background.convert('RGB')
        return display.convert('RGB')


def safe_name(name):
    if not isinstance(name, str) or '\\' in name or ':' in name or '\x00' in name:
        raise ValueError('壓縮檔包含無效檔名。')
    path = PurePosixPath(name)
    segments = name.rstrip('/').split('/')
    if path.is_absolute() or any(part in ('', '.', '..') for part in segments):
        raise ValueError('壓縮檔包含無效路徑。')
    return path


def checked_members(archive, maximum, max_entries):
    entries = archive.infolist()
    if len(entries) > max_entries or sum(info.file_size for info in entries) > maximum:
        raise ValueError('壓縮檔內容超過本機處理上限。')
    members = {}
    seen = set()
    for info in entries:
        name = safe_name(info.filename).as_posix()
        mode = info.external_attr >> 16
        if (name.casefold() in seen or stat.S_ISLNK(mode) or info.flag_bits & 1
                or stat.S_IFMT(mode) not in (0, stat.S_IFDIR, stat.S_IFREG)):
            raise ValueError('壓縮檔含重複、加密或特殊項目。')
        seen.add(name.casefold())
        if not info.is_dir():
            members[name] = info
    return members


def inspect_x3p(path):
    with ZipFile(path) as archive:
        members = checked_members(archive, 145 * 1024 * 1024, 80)
        xml = members.get('main.xml')
        if xml is None or xml.file_size > 512 * 1024:
            raise ValueError('找不到有效的 X3P 高度描述。')
        data = archive.read(xml)
        upper = data.upper()
        if b'<!DOCTYPE' in upper or b'<!ENTITY' in upper or b'\x00' in data:
            raise ValueError('X3P 描述檔只支援 UTF-8 XML 且不可含 DTD。')
        root = ElementTree.fromstring(data)
        for element in root.iter():
            element.tag = element.tag.rsplit('}', 1)[-1]
        sizes = root.find('.//MatrixDimension')
        if sizes is None:
            raise ValueError('X3P 缺少有效網格大小。')
        w, h, depth = (int(sizes.findtext('Size' + axis,'1')) for axis in 'XYZ')
        if min(w, h) < 2 or depth != 1 or w * h > IMAGE_PIXELS:
            raise ValueError('X3P 必須是單一高程格網，最大 1,600 萬格。')
        z_axis = root.find('.//Axes/CZ')
        if z_axis is None:
            raise ValueError('X3P 缺少 Z 軸高度資料設定。')
        scales = (
            z_axis.findtext('Increment', '1'), z_axis.findtext('Offset', '0'),
            root.findtext('.//Axes/CX/Increment', '1'), root.findtext('.//Axes/CY/Increment', '1'),
        )
        try:
            finite_scales = all(isfinite(float(value)) for value in scales)
        except ValueError:
            finite_scales = False
        if not finite_scales:
            raise ValueError('X3P 軸向間距與高度偏移必須是有限數值。')
        field = root.findtext('.//PointDataLink') or 'bindata/data.bin'
        info = members.get(safe_name(field).as_posix())
        points = w * h
        data_type = z_axis.findtext('DataType', 'F').upper()
        point_widths = (4, 8) if data_type in ('D', 'F') else (2, 4, 8)
        if info is None or info.file_size not in (points * width for width in point_widths):
            raise ValueError('X3P 高度內容與網格大小不符。')
        validity = root.findtext('.//ValidPointsLink')
        if not validity:
            validity = next((name for name in members if PurePosixPath(name).name.lower() == 'validpoints.bin'), None)
        if validity:
            bits = members.get(safe_name(validity).as_posix())
            if bits is None or bits.file_size != (points + 7) // 8:
                raise ValueError('X3P 有效格點表與網格大小不符。')
        return dict(width=w, height=h, manufacturer=root.findtext('.//Instrument/Manufacturer',''),
                    model=root.findtext('.//Instrument/Model',''))


def six_views(path):
    with ZipFile(path) as archive:
        members = checked_members(archive, 55 * 1024 * 1024, 20)
        records = [name for name in members if PurePosixPath(name).name == 'lighting.json']
        if len(records) != 1 or members[records[0]].file_size > 16 * 1024:
            raise ValueError('六光 ZIP 需有一個 lighting.json。')
        metadata_name = records[0]
        origin = PurePosixPath(metadata_name).parent
        raw = json.loads(archive.read(members[metadata_name]))
        if not isinstance(raw, dict):
            raise ValueError('lighting.json 必須是 JSON 物件。')
        views = raw.get('views')
        if not isinstance(views, list) or len(views) != 6:
            raise ValueError('lighting.json 必須列出 6 張影像。')
        names = []
        for view in views:
            name = origin / safe_name(view)
            if name.suffix.lower() not in IMAGE_SUFFIXES or name.as_posix() not in members:
                raise ValueError('找不到 lighting.json 指定的影像。')
            names.append(name.as_posix())
        if len(set(names)) != 6:
            raise ValueError('六個光照影像必須是不同檔案。')
        if set(members) - {metadata_name, *names}:
            raise ValueError('六光 ZIP 只接受標定檔與指定的六張影像。')
        try:
            lighting = np.array(raw.get('light_directions'), dtype=float)
            ambient = float(raw['ambient']) if 'ambient' in raw else .28
        except (ValueError, TypeError):
            raise ValueError('照明方向與環境光必須是數值。') from None
        if lighting.shape != (6, 3) or not np.isfinite(lighting).all() or not 0 <= ambient < 1:
            raise ValueError('請提供六個有限的三維方向，以及 0 到 1 之間的 ambient。')
        norms = np.linalg.norm(lighting, axis=1, keepdims=True)
        if np.any(norms < 1e-6) or np.linalg.cond(lighting / norms) > 10:
            raise ValueError('這六個照明向量不足以辨別表面。')
        display_index = raw.get('display_index', 0)
        if type(display_index) is not int or not 0 <= display_index < 6:
            raise ValueError('display_index 需是 0–5 的整數。')
        photos = [raster(BytesIO(archive.read(members[name])), MULTI_VIEW_PIXELS) for name in names]
        if len({photo.size for photo in photos}) != 1:
            raise ValueError('六張經校準且配準的影像必須共用同一尺寸。')
        # A bundle explicitly declares alignment; dimensions alone cannot prove that declaration.
        metadata = {'light_directions':lighting.tolist(), 'ambient':ambient, 'display_index':display_index,
                    'views':names}
        return photos, metadata
