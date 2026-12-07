"""Save a test's originals, native masks, and inspection overlay in the project."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from fcntl import LOCK_EX, flock
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from unicodedata import normalize
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image

from mm_next.app.drag_direction import infer_direction, paint_direction
from mm_next.app.mask_store import (
    DATASET_ROOT, SPLITS, EditConflict, binary_image, coco_manifest, image_name, mask_path, png,
)


LAYERS = ('red', 'green', 'cyan', 'drag', 'purple')
_INFER_DIRECTION = object()
METADATA = 'test.json'
DISPLAY = 'display.png'
COMBINED = 'all-masks.png'
INVALID_FILENAME = re.compile(r'[/\\<>:"|?*\x00-\x1f\x7f]')
RESERVED_FILENAME = re.compile(r'(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', re.IGNORECASE)
MAX_FILENAME_BYTES = 240


class TestNameConflict(ValueError):
    """The requested test folder already belongs to a different run."""


@dataclass
class TestDraft:
    archive: bytes
    method: str
    originals: tuple[tuple[str, bytes], ...]
    route: str
    illumination: str
    editor_id: str
    draft_id: str = ''
    direction_anchor: str = 'cyan'
    direction_reference: dict | None = None


def test_name(value):
    if not isinstance(value, str):
        raise ValueError('請輸入檢體名稱。')
    value = normalize('NFC', value.strip())
    if not value:
        raise ValueError('請輸入檢體名稱。')
    if len(value) > 100 or len(value.encode('utf-8')) > MAX_FILENAME_BYTES:
        raise ValueError('檢體名稱太長，請縮短名稱。')
    if value.startswith('.') or value.endswith('.') or INVALID_FILENAME.search(value) or RESERVED_FILENAME.match(value):
        raise ValueError('檢體名稱不可使用路徑符號或系統保留字。')
    return value


def original_name(value, fallback):
    value = normalize('NFC', re.split(r'[/\\]', value)[-1]).strip().strip('.')
    value = INVALID_FILENAME.sub('_', value)
    # Leave room for a suffix if both inputs have the same name.
    if not value or RESERVED_FILENAME.match(value) or len(value.encode('utf-8')) > MAX_FILENAME_BYTES - 8:
        # Keep a short, conventional suffix even when the supplied name is unsuitable.
        suffix = Path(value).suffix
        value = fallback + (suffix if re.fullmatch(r'\.[A-Za-z0-9]{1,8}', suffix) else '')
    return value


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def inspect_display(data):
    with Image.open(BytesIO(data)) as image:
        if image.format != 'PNG':
            raise ValueError('分析輸出缺少可用的原圖 PNG。')
        return image.size


def render_overlay(display, masks, colors, *, direction=_INFER_DIRECTION, direction_anchor='cyan',
                   direction_reference=None):
    """Compose the layer colors, overlap stripes, and drag annotation."""
    if isinstance(display, Image.Image):
        output = np.array(display.convert('RGB'))
    else:
        with Image.open(BytesIO(display)) as image:
            output = np.array(image.convert('RGB'))
    direction_masks = {}
    if masks:
        height, width, _ = output.shape
        membership = np.zeros((height, width), dtype=np.uint8)
        for index, key in enumerate(LAYERS):
            mask = masks.get(key)
            if mask is None:
                continue
            if isinstance(mask, np.ndarray):
                if mask.shape != (height, width):
                    raise ValueError('遮罩像素尺寸與原圖不同。')
                pixels = mask.astype(bool, copy=False)
            else:
                pixels = np.asarray(binary_image(mask, (width, height))) > 0
            # The assignment's light-blue region supplies the fill along the arrow.
            if direction_anchor!='purple' or key!='drag':
                membership[pixels] |= 1 << index
            if direction is _INFER_DIRECTION and key in (direction_anchor,'drag'):
                direction_masks[key] = pixels
        palettes = {
            int(bits): tuple(np.asarray(colors[key]) for i, key in enumerate(LAYERS) if bits & (1 << i))
            for bits in np.unique(membership) if bits
        }
        stripe_width = max(2, (max(width, height) + 60) // 120)
        columns = np.arange(width)
        # Process horizontal bands so very large native inputs do not need another RGB-sized buffer per layer.
        for start in range(0, height, 160):
            stop = min(start + 160, height)
            pixels = output[start:stop]
            region = membership[start:stop]
            stripes = (np.arange(start, stop)[:, None] + columns) // stripe_width
            for bits, palette in palettes.items():
                selected = region == bits
                for index, color in enumerate(palette):
                    active = selected if len(palette) == 1 else selected & (stripes % len(palette) == index)
                    pixels[active] = np.floor(.42 * pixels[active] + .58 * color + .5).astype(np.uint8)
    if direction is _INFER_DIRECTION:
        direction = infer_direction(direction_masks,anchor_layer=direction_anchor,reference=direction_reference)
    return paint_direction(Image.fromarray(output, 'RGB'), direction)

def write_overlay(display, mask_files, colors, output_path, *, direction_anchor='cyan', direction_reference=None):
    masks = {key: path.read_bytes() for key, path in mask_files.items()}
    overlay = render_overlay(display.read_bytes(),masks,colors,direction_anchor=direction_anchor,
                             direction_reference=direction_reference)
    overlay.save(output_path, format='PNG')


class TestResultStore:
    def __init__(self, root, colors):
        self.root = Path(root)
        self.colors = colors

    @contextmanager
    def _lock(self, create=False):
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
        if not self.root.is_dir():
            raise FileNotFoundError
        with (self.root / '.write-lock').open('a') as lock:
            flock(lock, LOCK_EX)
            yield

    @staticmethod
    def _read_meta(folder):
        metadata = folder / METADATA
        if folder.is_symlink() or metadata.is_symlink() or not metadata.is_file():
            raise FileNotFoundError
        return json.loads(metadata.read_text(encoding='utf-8'))

    @staticmethod
    def _write_meta(folder, record):
        temp = folder / '.test-json.tmp'
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(temp, folder / METADATA)

    def _project(self, name):
        folder = self.root / test_name(name)
        if not folder.is_dir() or folder.is_symlink():
            raise FileNotFoundError
        return folder

    def get(self, name):
        with self._lock():
            return self._read_meta(self._project(name))

    def list(self):
        if not self.root.is_dir():
            return []
        with self._lock():
            records = []
            for folder in self.root.iterdir():
                if folder.name.startswith('.') or not folder.is_dir():
                    continue
                try:
                    records.append(self._read_meta(folder))
                except (FileNotFoundError, json.JSONDecodeError):
                    continue
            return sorted(records, key=lambda row: (row['updatedAt'], row['name']), reverse=True)

    def save(self, name, draft):
        name = test_name(name)
        if not draft.originals:
            raise ValueError('此筆測試缺少上傳原檔。')
        if draft.method not in ('specialized', 'gray', 'fusion'):
            raise ValueError('無法辨識測試遮罩來源。')
        with self._lock(create=True):
            destination = self.root / name
            duplicate = next(
                (path for path in self.root.iterdir() if normalize('NFC', path.name).casefold() == name.casefold()),
                None,
            )
            if duplicate is not None:
                try:
                    current = self._read_meta(duplicate)
                except (FileNotFoundError, json.JSONDecodeError):
                    current = {}
                if draft.draft_id and draft.draft_id == current.get('draftId'):
                    return current
                raise TestNameConflict('這個檢體名稱已存在，請使用另一個名稱。')

            with TemporaryDirectory(prefix='.test-result-', dir=self.root) as temp:
                stage = Path(temp) / 'case'
                stage.mkdir()
                (stage / 'originals').mkdir()
                originals = []
                used = set()
                for index, (filename, data) in enumerate(draft.originals, 1):
                    base = original_name(filename, f'original-{index}')
                    final = base
                    sequence = 2
                    while final.casefold() in used:
                        path = Path(base)
                        final = f'{path.stem}-{sequence}{path.suffix}'
                        sequence += 1
                    used.add(final.casefold())
                    relative = f'originals/{final}'
                    (stage / relative).write_bytes(data)
                    originals.append({'file': relative, 'filename': filename, 'sha256': sha256(data).hexdigest()})

                predicted = {}
                layer_status = {}
                with ZipFile(BytesIO(draft.archive)) as archive:
                    display = archive.read(DISPLAY)
                    (stage / DISPLAY).write_bytes(display)
                    width, height = inspect_display(display)
                    members = set(archive.namelist())
                    for key in LAYERS:
                        mask = f'{draft.method}/{key}.png'
                        if mask not in members:
                            continue
                        relative = f'masks/{key}.png'
                        raster = png(binary_image(archive.read(mask), (width, height)))
                        (stage / relative).parent.mkdir(parents=True, exist_ok=True)
                        (stage / relative).write_bytes(raster)
                        predicted[key] = relative
                    if 'evaluation.json' in members:
                        layer_status = {
                            row['layer']: row['status']
                            for row in json.loads(archive.read('evaluation.json'))
                            if row.get('method') == draft.method and row.get('layer') in LAYERS and isinstance(row.get('status'), str)
                        }

                layers = {key: stage / relative for key, relative in predicted.items()}
                write_overlay(stage / DISPLAY, layers, self.colors, stage / COMBINED,
                              direction_anchor=draft.direction_anchor,direction_reference=draft.direction_reference)
                now = timestamp()
                record = dict(
                    name=name, createdAt=now, updatedAt=now, revision=0, width=width, height=height,
                    route=draft.route, illumination=draft.illumination, method=draft.method,
                    editorId=draft.editor_id, draftId=draft.draft_id,
                    display=DISPLAY, combined=COMBINED, predictedCombined=COMBINED,
                    directionOverlays=[COMBINED], directionAnchor=draft.direction_anchor,
                    directionReference=draft.direction_reference,
                    originals=[entry['file'] for entry in originals], originalFiles=originals,
                    masks=predicted.copy(), edited={}, predicted=predicted, layerStatus=layer_status,
                )
                self._write_meta(stage, record)
                os.rename(stage, destination)
            return record

    def update_edited(self, name, masks, revision):
        if not isinstance(masks, dict) or set(masks).difference(LAYERS):
            raise ValueError('請提供有效的遮罩圖層。')
        with self._lock():
            folder = self._project(name)
            record = self._read_meta(folder)
            if type(revision) is not int or revision != record['revision']:
                raise EditConflict('這筆測試已在另一個視窗更新。重新開啟後再套用修改。')
            size = (record['width'], record['height'])
            existing = {key: (folder / relative).read_bytes() for key, relative in record['edited'].items()}
            overrides = existing.copy()
            for key, data in masks.items():
                if data is None:
                    overrides.pop(key, None)
                elif isinstance(data, bytes):
                    current = png(binary_image(data, size))
                    original = record['predicted'].get(key)
                    if original and current == (folder / original).read_bytes():
                        overrides.pop(key, None)
                    else:
                        overrides[key] = current
                else:
                    raise ValueError('遮罩必須是 PNG 資料。')

            if overrides == existing:
                return record
            old_folder = Path(record['combined']).parent
            record['revision'] += 1
            record['updatedAt'] = timestamp()
            record['masks'] = record['predicted'].copy()
            record['edited'] = {}
            record['combined'] = record['predictedCombined']
            record['directionOverlays'] = [
                member for member in record.get('directionOverlays', ())
                if member == record['predictedCombined']
            ]
            if overrides:
                next_dir = f'edited-{record["revision"]}-{uuid4().hex[:8]}'
                with TemporaryDirectory(prefix='.test-edit-', dir=self.root) as temp:
                    stage = Path(temp) / next_dir
                    stage.mkdir()
                    mask_files = {key: folder / rel for key, rel in record['predicted'].items()}
                    for key, data in overrides.items():
                        local = stage / f'{key}.png'
                        local.write_bytes(data)
                        mask_files[key] = local
                        record['edited'][key] = f'{next_dir}/{key}.png'
                    write_overlay(folder / DISPLAY, mask_files, self.colors, stage / COMBINED,
                                  direction_anchor=record.get('directionAnchor','cyan'),
                                  direction_reference=record.get('directionReference'))
                    record['masks'].update(record['edited'])
                    record['combined'] = f'{next_dir}/{COMBINED}'
                    record['directionOverlays'].append(record['combined'])
                    os.rename(stage, folder / next_dir)
            self._write_meta(folder, record)
            if old_folder.name.startswith('edited-') and len(old_folder.parts) == 1:
                shutil.rmtree(folder / old_folder, ignore_errors=True)
            return record

    @staticmethod
    def _files(record):
        return {
            METADATA, record['display'], record['combined'], record['predictedCombined'],
            *record['originals'], *record['masks'].values(), *record['predicted'].values(),
        }

    @staticmethod
    def _asset(folder, member):
        path = folder / member
        if not path.is_file() or not path.resolve().is_relative_to(folder.resolve()):
            raise FileNotFoundError
        return path

    def _overlay_asset(self, folder, record, member):
        content = self._asset(folder, member).read_bytes()
        if member in record.get('directionOverlays', ()):
            return content
        # Older saved results have a completed composite. Add the graphical
        # annotation at read time using the masks for that saved revision.
        files = record['masks'] if member == record['combined'] else record['predicted']
        if 'drag' not in files:
            return content
        size = (record['width'], record['height'])
        anchor = record.get('directionAnchor','cyan')
        layers = {
            key: np.asarray(binary_image(self._asset(folder, files[key]).read_bytes(), size)) > 0
            for key in (anchor,'drag') if key in files
        }
        direction = infer_direction(layers,anchor_layer=anchor,reference=record.get('directionReference'))
        if direction is None:
            return content
        with Image.open(BytesIO(content)) as image:
            return png(paint_direction(image, direction))

    def read(self, name, member):
        with self._lock():
            folder = self._project(name)
            record = self._read_meta(folder)
            if member not in self._files(record):
                raise FileNotFoundError
            if member == METADATA:
                mime = 'application/json; charset=utf-8'
            elif member in record['originals']:
                # Raw uploads are for download only. Display the generated PNG in the browser.
                mime = 'application/octet-stream'
            else:
                mime = 'image/png'
            if member in (record['combined'], record['predictedCombined']):
                return self._overlay_asset(folder, record, member), mime
            return self._asset(folder, member).read_bytes(), mime

    def read_overlay(self, name, version):
        with self._lock():
            folder = self._project(name)
            state = self._read_meta(folder)
            path = state['combined' if version=='current' else 'predictedCombined']
            return self._overlay_asset(folder, state, path)

    def snapshot(self, name, keys, image=False):
        with self._lock():
            folder = self._project(name)
            record = self._read_meta(folder)
            versions = {
                name: {key: self._asset(folder, paths[key]).read_bytes() for key in keys if key in paths}
                for name, paths in (('predicted', record['predicted']), ('edited', record['edited']))
            }
            display = self._asset(folder, record['display']).read_bytes() if image else None
            return record, versions['predicted'], versions['edited'], display

    def export(self, name, version, split):
        if version not in ('predicted', 'edited') or split not in SPLITS:
            raise ValueError('請選擇有效的版本與資料夾。')
        record, predicted, edited, display = self.snapshot(name, LAYERS, image=True)
        masks = predicted
        if version == 'edited':
            if not edited:
                raise FileNotFoundError
            masks = {**predicted, **edited}
        manifest = coco_manifest({
            'name': record['name'],
            'safeName': image_name(record['name']),
            'size': (record['width'], record['height']),
            'updatedAt': record['updatedAt'],
            'scope': record['route'],
            'edited': list(edited),
        }, version, masks)
        dataset = DATASET_ROOT / split
        output = BytesIO()
        with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
            archive.writestr((dataset / manifest['images'][0]['file_name']).as_posix(), display)
            archive.writestr((dataset / '_annotations.coco.json').as_posix(),
                             json.dumps(manifest, ensure_ascii=False, separators=(',', ':')))
            for key, data in masks.items():
                archive.writestr((dataset / mask_path(key)).as_posix(), data)
        return output.getvalue()

    def download(self, name):
        with self._lock():
            folder = self._project(name)
            record = self._read_meta(folder)
            output = BytesIO()
            with ZipFile(output, 'w', ZIP_STORED) as archive:
                for member in sorted(self._files(record)):
                    archive_name = f'{record["name"]}/{member}'
                    if member in (record['combined'], record['predictedCombined']):
                        archive.writestr(archive_name, self._overlay_asset(folder, record, member))
                    else:
                        archive.write(self._asset(folder, member), archive_name)
            return output.getvalue()
