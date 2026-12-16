"""Read-only inventory of library metadata. Never opens uploads or mask pixels."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re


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


def summarize(pack, rows, files):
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

    for key, layers in by_view.items():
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


def inventory(pack=None):
    if pack is not None and pack not in PACKS:
        raise ValueError('pack 需為 gray 或 cross。')
    views = []
    for name in PACKS if pack is None else (pack,):
        folder = LIBRARY / name
        try:
            data = json.loads((folder / 'index.json').read_text(encoding='utf-8'))
            files = {p.name for p in folder.iterdir() if not p.is_symlink() and p.is_file()}
        except (OSError, ValueError) as exc:
            raise ValueError(f'無法讀取 {name} 圖庫索引。') from exc
        if not isinstance(data, dict) or not isinstance(data.get('entries'), list):
            raise ValueError(f'{name} 圖庫索引缺少 entries 陣列。')
        views.extend(summarize(name, data['entries'], files))
    return {'views': views}
