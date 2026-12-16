"""Read-only library queries. Only the overlap query decodes masks."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from mm_next.app.inputs import IMAGE_PIXELS, MAX_UPLOAD
from mm_next.app.mask_geometry import compare
from mm_next.app.mask_store import mask_plane


LIBRARY = Path(__file__).parent / 'library'
PACKS = ('gray', 'cross')
VIEW_FIELDS = ('group', 'case', 'view', 'input')


def reference_source(row):
    """Classify direct references only. Provenance does not imply approval."""
    if not row.get('reference'):
        return 'unlisted'
    label = row.get('referenceLabel') or ''
    if label.startswith('仿真'):
        return 'synthetic'
    if label.startswith('AI agent'):
        return 'agent'
    if re.search(r'2D\s*人(?:工|標).*重投影', label):
        return 'projected'
    if label.startswith(('公開人工', 'Dundee 人工', 'Ames 人工', 'Ames 官方端面環帶 ROI', '官方端面分析環帶')):
        return 'manual'
    return 'other'


def current_state(row, files):
    name = row.get('current')
    if not name:
        return 'unlisted'
    if name not in files:
        return 'missingFile'
    pixels = row.get('currentPixels')
    if type(pixels) is not int or pixels < 0:
        return 'unknownPixels'
    return 'nonempty' if pixels else 'empty'


def status(row):
    if row.get('currentStatus'):
        return row['currentStatus']
    label = row.get('currentLabel') or ''
    if not row.get('current') and '未評估' in label:
        return 'unassessed'
    if '待複核' in label:
        return 'review'
    return 'unspecified'


def _by_view(pack, rows):
    by_view = defaultdict(dict)
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k]
                                            for k in (*VIEW_FIELDS, 'layer')):
            raise ValueError(f'{pack} 圖庫缺少視圖或圖層識別欄位。')
        for key in ('current', 'reference', 'currentStatus', 'currentLabel', 'referenceLabel'):
            if row.get(key) is not None and not isinstance(row[key], str):
                raise ValueError(f'{pack} 圖庫的 {key} 欄位格式錯誤。')
        layers = by_view[tuple(row[k] for k in VIEW_FIELDS)]
        if row['layer'] in layers:
            raise ValueError(f'{pack} 圖庫同一視圖有重複圖層。')
        layers[row['layer']] = row
    return by_view


def summarize(pack, rows, files):
    for key, layers in _by_view(pack, rows).items():
        identity = dict(zip(VIEW_FIELDS, key))
        entries = layers.values()
        labels = [r.get('referenceLabel') or '' for r in entries if r.get('reference')]
        yield dict(identity, pack=pack, layers=len(layers),
                   inputMissing=identity['input'] not in files,
                   current=Counter(current_state(r, files) for r in entries),
                   statuses=Counter(status(r) for r in entries),
                   references=Counter(reference_source(r) for r in entries),
                   missingReferences=sum(1 for r in entries if r.get('reference') and r['reference'] not in files),
                   declaredEmptyReferences=sum('已確認此層為空' in label for label in labels),
                   flaggedReferences=sum('疑似誤標' in label for label in labels),
                   pendingReferences=sum('待複核' in label for label in labels))


def _read_index(folder):
    try:
        data = json.loads((folder / 'index.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'無法讀取 {folder.name} 圖庫索引。') from exc
    if not isinstance(data, dict) or not isinstance(data.get('entries'), list):
        raise ValueError(f'{folder.name} 圖庫索引缺少 entries 陣列。')
    return data['entries']


def inventory(pack=None):
    if pack is not None and pack not in PACKS:
        raise ValueError('pack 需為 gray 或 cross。')
    views = []
    for name in PACKS if pack is None else (pack,):
        folder = LIBRARY / name
        rows = _read_index(folder)
        try:
            files = {p.name for p in folder.iterdir() if not p.is_symlink() and p.is_file()}
        except OSError as exc:
            raise ValueError(f'無法讀取 {name} 圖庫索引。') from exc
        views.extend(summarize(name, rows, files))
    return {'views': views}


def _check_filename(name):
    if (not name.strip() or name in ('.', '..') or Path(name).name != name
            or '\\' in name or '\x00' in name):
        raise ValueError('圖庫檔名只能包含單一檔名。')


def _read_mask(folder, name):
    """Read a single direct asset and preserve the distinction between blank and absent."""
    if not name:
        return 'unlisted', None, None
    _check_filename(name)
    path = folder / name
    if path.is_symlink():
        raise ValueError('圖庫遮罩不可使用符號連結。')
    if not path.is_file():
        return 'missingFile', None, None
    try:
        if path.stat().st_size > MAX_UPLOAD:
            return 'invalidFile', None, None
        with Image.open(path, formats=['PNG']) as image:
            if image.width * image.height > IMAGE_PIXELS or image.n_frames != 1:
                return 'invalidFile', None, None
            grid = {'width': image.width, 'height': image.height}
            return 'ready', grid, np.asarray(mask_plane(image)) > 0
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return 'invalidFile', None, None


def _layer_overlap(folder, row):
    current_file, current_grid, pred = _read_mask(folder, row.get('current'))
    reference_file, reference_grid, ref = _read_mask(folder, row.get('reference'))
    reported = row.get('dice')
    if type(reported) not in (float, int) or not 0 <= reported <= 1:
        reported = None
    return dict(compare(pred, ref), layer=row['layer'], currentStatus=status(row),
                referenceSource=reference_source(row), currentFile=current_file,
                referenceFile=reference_file, currentGrid=current_grid,
                referenceGrid=reference_grid, reportedDice=reported)


def overlap(pack, **identity):
    """Read only direct, same-row PNG pairs from one exact library view."""
    if pack not in PACKS:
        raise ValueError('pack 需為 gray 或 cross。')
    _check_filename(identity['input'])
    folder = LIBRARY / pack
    if LIBRARY.is_symlink() or folder.is_symlink() or (folder / 'index.json').is_symlink():
        raise ValueError('圖庫目錄與索引不可使用符號連結。')
    layers = _by_view(pack, _read_index(folder)).get(tuple(identity[k] for k in VIEW_FIELDS))
    if not layers:
        raise FileNotFoundError
    return dict(identity, pack=pack, layers=[_layer_overlap(folder, row) for row in layers.values()])
