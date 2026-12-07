"""Validate and index exact, read-only source grids for cross-domain replay."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
COLORS = ('red', 'cyan', 'green', 'drag', 'purple')
DOMAINS = ('height', 'relief', 'photo', 'synthetic')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def clean_key(value):
    if not isinstance(value, str) or re.fullmatch(r'[A-Za-z0-9_-]+', value) is None:
        raise ValueError(f'Invalid source ID {value!r}')
    return value


def load_case(label, case, basedir, stage):
    def path_for(value):
        candidate = (basedir / value).resolve()
        if not candidate.is_file():
            raise FileNotFoundError(candidate)
        return candidate

    id = clean_key(case['id'])
    if case['domain'] not in DOMAINS or case['split'] not in ('dev','test','diagnostic'):
        raise ValueError(id + ' invalid domain or split')
    if not case['specimen'] or not case['source'] or not case['group']:
        raise ValueError(id + ' requires specimen/source/group')
    display = path_for(case['display'])
    original = path_for(case.get('original') or case['display'])
    grayscale_from = path_for(case.get('baseline_input') or case['display'])
    with Image.open(display) as image:
        width, height = image.size
    gray = stage / f'{id}.png'
    with Image.open(grayscale_from) as image:
        if image.size != (width, height):
            raise ValueError(id + ' baseline is off-grid')
        if image.getexif().get(274, 1) != 1:
            raise ValueError(id + ' input has unapplied camera orientation')
        if image.mode in ('P', 'RGBA', 'LA') or 'transparency' in image.info:
            neutral = Image.new('RGBA', image.size, (255, 255, 255, 255))
            neutral.alpha_composite(image.convert('RGBA'))
            gray_view = neutral.convert('L')
        else:
            gray_view = image.convert('L')
        gray_view.save(gray, optimize=False)
    validity = None
    if case.get('validity_mask'):
        validity = path_for(case['validity_mask'])
        with Image.open(validity) as plane:
            if plane.size != (width,height):
                raise ValueError(id+' validity mask is off-grid')
    predictions = {}
    references = {}
    for key, value in case['masks'].items():
        if key not in COLORS or not value:
            continue
        candidate = path_for(value)
        with Image.open(candidate) as mask:
            if mask.size != (width, height):
                raise ValueError(f'{id} {key} mask is off-grid')
        predictions[key] = str(candidate)
    for key, record in case.get('refs',{}).items():
        if key not in COLORS:
            continue
        ref = path_for(record['path'])
        presence = record.get('presence', 'positive')
        if presence not in ('positive', 'negative'):
            raise ValueError(f'{id} {key} unknown cannot be scored as a reference')
        with Image.open(ref) as mask:
            if mask.size != (width, height):
                raise ValueError(f'{id} {key} reference is off-grid')
        references[key] = {'path':str(ref), 'kind':record['kind'], 'presence':presence, 'sha256':sha(ref)}
    defaults = {key: 'candidate' if key in predictions else 'unassessed' for key in COLORS}
    statuses = defaults | (case.get('statuses') or {})
    return dict(case, producer=label, width=width,height=height,
                display=str(display),display_sha256=sha(display), original=str(original),original_sha256=sha(original),
                baseline_input=str(grayscale_from), baseline_conversion=case.get('baseline_conversion')
                or 'Pillow Rec.601 8-bit luminance', gray_png=str(gray),gray_sha256=sha(gray),
                masks=predictions, refs=references, statuses=statuses, validity_mask=str(validity) if validity else None)


def prepare(providers, root):
    root.mkdir(parents=True, exist_ok=True)
    stage = root / 'gray'
    stage.mkdir(exist_ok=True)
    indexed = []
    seen = set()
    for manifest in providers:
        manifest = Path(manifest).resolve()
        for row in json.loads(manifest.read_text()):
            if row['id'] in seen:
                raise ValueError('Duplicate ID: ' + row['id'])
            seen.add(row['id'])
            indexed.append(load_case(manifest.parent.name,row,manifest.parent,stage))
    splits = {}
    optical = {}
    for row in indexed:
        if row['split'] == 'diagnostic':
            continue
        key = row['group']
        # Keep specimen groups intact across all variations in a producer.
        scope = row['producer'], row['specimen']
        optical.setdefault(scope, set()).add(row['split'])
        common = row['domain'], key
        splits.setdefault(common, set()).add(row['split'])
    counts = sorted((key, v) for key, v in {**splits, **optical}.items() if len(v) > 1)
    if counts:
        raise ValueError(f'Sources occur in both development and test: {counts}')
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps(indexed, ensure_ascii=False, indent=2))
    print('Rows', len(indexed), manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifests', type=Path, nargs='+')
    parser.add_argument('--root', type=Path, default=HERE/'replay')
    options = parser.parse_args()
    prepare(options.manifests,options.root.resolve())
