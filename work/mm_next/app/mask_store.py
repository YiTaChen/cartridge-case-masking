"""Persist native editable masks independently of the model and its temporary results."""
from base64 import b64decode
from binascii import Error as Base64Error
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
from threading import RLock
from typing import Callable
from urllib.parse import urlencode
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageChops

KEYS = ('red', 'cyan', 'green', 'drag', 'purple')
PUBLIC_ARCHIVE = 'https://github.com/jinoAlgon/Cartridge-Case-Image-Analysis-Project/blob/main/masking_catridge-2.zip'
DATASET_ROOT = Path('content/masking_catridge-2')
LOCAL_SPLIT = 'unassigned'
SPLITS = ('train','valid','test',LOCAL_SPLIT)
PARENT = 'The-breech-face-impression'
CATEGORIES = {
    'green': (1, 'The aperture shear'),
    'red': (2, 'The breech-face impression'),
    'drag': (3, 'The firing pin drag'),
    'cyan': (4, 'The firing pin impression'),
    'purple': (5, 'The firing pin shear'),
}


class EditConflict(ValueError):
    """Another editor has committed a newer revision."""


@dataclass
class Source:
    id: str
    name: str
    size: tuple[int, int]
    scope: str
    read: Callable[[str], bytes | None]
    archive_bytes: int = 0
    direction_anchor: str = 'cyan'
    direction_reference: dict | None = None

    @classmethod
    def analysis(cls, identifier, name, size, archive, method, scope, *, direction_anchor='cyan',
                 direction_reference=None):
        def read(part):
            with ZipFile(BytesIO(archive)) as z:
                member = 'display.png' if part == 'image' else f'{method}/{part}.png'
                try:
                    return z.read(member)
                except KeyError:
                    if part == 'image':
                        raise
                    return None
        return cls(identifier,name,tuple(size),scope,read,len(archive),direction_anchor,direction_reference)


def source_id(*parts):
    return sha256('\0'.join(parts).encode()).hexdigest()


def image_name(name):
    stem = Path(re.split(r'[/\\]', name)[-1]).stem
    return re.sub(r'[^\w.-]+', '-', stem, flags=re.UNICODE).strip('.-_')[:75] or 'input'


def mask_plane(im):
    """Decode a stored PNG as the browser viewer and editor do, returning 0/255."""
    if im.mode == '1' and 'transparency' not in im.info:
        return im.convert('L')
    if im.mode == 'L' and 'transparency' not in im.info:
        level = im
    else:
        rgba = im.convert('RGBA')
        level = ImageChops.lighter(rgba.getchannel('R'), rgba.getchannel('G'))
        level = ImageChops.lighter(level, rgba.getchannel('B'))
        alpha = rgba.getchannel('A')
        if alpha.getextrema()[0] == 0:
            # Hidden RGB values cannot determine the encoding of visible pixels.
            visible = alpha.point([0] + [255] * 255)
            level = ImageChops.darker(level, visible)
            if level.getbbox() is None:
                return visible
    # Binary indexed data may store foreground as 1 instead of 255.
    cutoff = 1 if level.getextrema()[1] <= 1 else 128
    return level.point([0] * cutoff + [255] * (256 - cutoff))


def binary_image(blob, size, check_png=True):
    if not blob:
        raise ValueError('遮罩資料為空。')
    with Image.open(BytesIO(blob)) as im:
        if (check_png and im.format != 'PNG') or im.size != tuple(size):
            raise ValueError('遮罩須為 PNG，且像素尺寸與原圖相同。')
        return mask_plane(im)


def png(image):
    out = BytesIO()
    image.save(out, 'PNG')
    return out.getvalue()


def mask_path(key):
    return Path('_binary_masks') / f'{key}.png'


def coco_annotation(key, data, size):
    im = binary_image(data, size)
    box = im.getbbox()
    if not box:
        return None
    yx = np.asarray(im) > 0
    pixels = yx.ravel(order='F')
    changes = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs = np.diff(np.r_[0, changes, pixels.size]).tolist()
    if pixels[0]:
        runs.insert(0, 0)
    x1, y1, x2, y2 = box
    return dict(category_id=CATEGORIES[key][0], image_id=1, bbox=[x1,y1,x2-x1,y2-y1],
                area=int(np.count_nonzero(pixels)), iscrowd=0,
                segmentation={'size': [size[1],size[0]], 'counts': runs})


def coco_manifest(record, version, masks):
    size = record['size']
    categories=[dict(id=0,name=PARENT,supercategory='none')]
    categories.extend(dict(id=code,name=name,supercategory=PARENT) for code,name in CATEGORIES.values())
    annotations = []
    for key,data in masks.items():
        row = coco_annotation(key,data,size)
        if row:
            annotations.append(dict(id=len(annotations)+1,**row))
    return dict(info=dict(description='Cartridge case masks', url=PUBLIC_ARCHIVE, version='1.0',
                          date_created=record['updatedAt'], maskVersion=version,
                          source=record['name'], scope=record['scope'],
                          adjustedLayers=record['edited'] if version=='edited' else [],
                          projectCategoryExtensions=[5], maskEncoding='RLE'),
                licenses=[], categories=categories,
                images=[dict(id=1,file_name=record['safeName']+'.png',width=size[0],height=size[1])],
                annotations=annotations)


def atomic_json(path, record):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


class MaskStore:
    def __init__(self, root):
        self.root = root
        self.lock = RLock()
        self._process_locked = False

    @contextmanager
    def transaction(self):
        with self.lock:
            if self._process_locked:
                yield
                return
            self.root.mkdir(parents=True, exist_ok=True)
            with (self.root/'.write-lock').open('a') as lockfile:
                flock(lockfile, LOCK_EX)
                self._process_locked = True
                try:
                    yield
                finally:
                    self._process_locked = False

    def _path(self, case_id):
        return self.root / case_id

    def _meta(self, case_id):
        path = self._path(case_id) / '編輯紀錄.json'
        return json.loads(path.read_text()) if path.is_file() else None

    def list(self):
        with self.transaction():
            if not self.root.is_dir():
                return []
            entries = []
            for folder in self.root.iterdir():
                if re.fullmatch(r'[a-f0-9]{64}', folder.name):
                    record = self._meta(folder.name)
                    if record:
                        entries.append({key: record[key] for key in ('id','name','updatedAt','size','scope','edited','revision')})
            return sorted(entries, key=lambda r: r['updatedAt'], reverse=True)

    def _draft(self, source):
        return dict(id=source.id, name=source.name, size=list(source.size), scope=source.scope,
                    directionAnchor=source.direction_anchor,directionReference=source.direction_reference,
                    safeName=image_name(source.name), revision=0, predicted=[], edited=[],
                    editFolder=None, updatedAt=None)

    def state(self, case_id, source=None, token=None):
        with self.transaction():
            record = self._meta(case_id)
            saved = record is not None
            if not saved:
                if source is None:
                    raise FileNotFoundError
                record = self._draft(source)
                record['predicted'] = [key for key in KEYS if source.read(key) is not None]
            base = f'/mask-edits/{case_id}'
            query = '?' + urlencode(dict(token=token)) if token and not saved else ''
            return dict(id=case_id,name=record['name'],width=record['size'][0],height=record['size'][1],
                        scope=record['scope'],revision=record['revision'],updatedAt=record['updatedAt'],
                        directionAnchor=record.get('directionAnchor','cyan'),
                        directionReference=record.get('directionReference'),
                        imageUrl=f'{base}/image{query}',
                        predicted={k:f'{base}/predicted/{k}{query}' for k in record['predicted']},
                        edited={k:f'{base}/edited/{k}' for k in record['edited']},saved=saved)

    def content(self, case_id, version, part, source=None):
        with self.transaction():
            record = self._meta(case_id)
            if not record:
                if source is None or version == 'edited':
                    raise FileNotFoundError
                data = source.read(part)
                if data is None:
                    raise FileNotFoundError
                return png(binary_image(data, source.size)) if part != 'image' else data
            path = self._path(case_id)
            if part == 'image':
                return (path/'預測'/DATASET_ROOT/LOCAL_SPLIT/(record['safeName']+'.png')).read_bytes()
            if part not in record[version]:
                raise FileNotFoundError
            folder = '預測' if version == 'predicted' else record['editFolder']
            return (path/folder/DATASET_ROOT/LOCAL_SPLIT/mask_path(part)).read_bytes()

    def mutate(self, case_id, request, source=None, reset=False, token=None):
        with self.transaction():
            current = self._meta(case_id)
            if not current and not source:
                raise FileNotFoundError
            record = current or self._draft(source)
            revision = request.get('revision')
            if type(revision) is not int or revision != record['revision']:
                raise EditConflict('這組遮罩已在另一個視窗更新。重新開啟後可檢視最新版本。')
            if reset and not record['edited']:
                return self.state(case_id, source, token)
            requested = {} if reset else request.get('masks')
            if not isinstance(requested, dict) or set(requested).difference(KEYS):
                raise ValueError('請提供有效的遮罩圖層。')
            blobs = {}
            for key, data in requested.items():
                if data is None:
                    blobs[key] = None
                elif isinstance(data, str):
                    try:
                        blobs[key] = png(binary_image(b64decode(data, validate=True), record['size']))
                    except (Base64Error, OSError) as exc:
                        raise ValueError('遮罩 PNG 資料無法讀取。') from exc
                else:
                    raise ValueError('遮罩必須是 PNG 資料。')
            old_folder = record['editFolder']
            active = set() if reset else set(record['edited'])
            for key, data in blobs.items():
                if data is None:
                    active.discard(key)
                else:
                    active.add(key)
            project = self._path(case_id)
            record['revision'] += 1
            record['updatedAt'] = datetime.now(timezone.utc).isoformat(timespec='milliseconds')
            record['edited'] = [key for key in KEYS if key in active]
            record['editFolder'] = f'調整-{record["revision"]}-{uuid4().hex[:8]}' if active else None
            self.root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix='.mask-', dir=self.root) as tmp:
                stage = Path(tmp)/'project'
                stage.mkdir()
                original_name = record['safeName']+'.png'
                if current:
                    original = project/'預測'/DATASET_ROOT/LOCAL_SPLIT/original_name
                    predicted = {key:self.content(case_id,'predicted',key) for key in record['predicted']}
                else:
                    original = Path(tmp)/'image.png'
                    with Image.open(BytesIO(source.read('image'))) as im:
                        if im.size != tuple(record['size']):
                            raise ValueError('原圖尺寸與遮罩不一致。')
                        im.convert('RGB').save(original,'PNG')
                    predicted = {}
                    for key in KEYS:
                        data = source.read(key)
                        if data is not None:
                            predicted[key] = png(binary_image(data, record['size']))
                    record['predicted'] = list(predicted)
                    self._write_dataset(stage/'預測', record, 'predicted', original, predicted)
                if active:
                    edited = predicted.copy()
                    for key in record['edited']:
                        edited[key] = blobs[key] if key in blobs else self.content(case_id,'edited',key)
                    self._write_dataset(stage/record['editFolder'], record, 'edited', original, edited)
                if current:
                    if record['editFolder']:
                        os.replace(stage/record['editFolder'], project/record['editFolder'])
                    atomic_json(project/'編輯紀錄.json', record)
                else:
                    atomic_json(stage/'編輯紀錄.json', record)
                    os.replace(stage, project)
            if old_folder:
                shutil.rmtree(project/old_folder, ignore_errors=True)
            return self.state(case_id)

    @staticmethod
    def _write_dataset(folder, record, version, original, masks):
        dataset = folder/DATASET_ROOT/LOCAL_SPLIT
        dataset.mkdir(parents=True)
        os.link(original,dataset/(record['safeName']+'.png'))
        (dataset/'_annotations.coco.json').write_text(
            json.dumps(coco_manifest(record,version,masks),ensure_ascii=False,separators=(',',':')),encoding='utf-8')
        if masks:
            (dataset/'_binary_masks').mkdir()
            for key,data in masks.items():
                (dataset/mask_path(key)).write_bytes(data)

    def export(self, case_id, version, split):
        with self.transaction():
            record = self._meta(case_id)
            if record is None or version=='edited' and not record['edited']:
                raise FileNotFoundError
            source = self._path(case_id)/('預測' if version=='predicted' else record['editFolder'])
            dataset = source/DATASET_ROOT/LOCAL_SPLIT
            data = BytesIO()
            with ZipFile(data, 'w', ZIP_DEFLATED) as z:
                for path in sorted(dataset.rglob('*')):
                    if path.is_file():
                        z.write(path,(DATASET_ROOT/split/path.relative_to(dataset)).as_posix())
            return data.getvalue()
