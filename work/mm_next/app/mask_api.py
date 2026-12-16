"""Versioned, local HTTP interface for editing prediction masks without a browser."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import base64
import re
from urllib.parse import quote, unquote, urlencode

from PIL import Image

from mm_next.app.library_inventory import VIEW_FIELDS, inventory, overlap
from mm_next.app.mask_operations import MAX_OPERATIONS, apply_operations
from mm_next.app.mask_store import EditConflict, KEYS, SPLITS, png
from mm_next.app.test_results import TestNameConflict, render_overlay


PREFIX = '/api/v1'
CASE_PATH = re.compile(r'/api/v1/cases/(test|mask)/([^/]+)(?:/(image|masks|overlay|operations|download)(?:/(red|cyan|green|drag|purple))?)?')
TEST_ASSET_PATH = re.compile(r'/api/v1/cases/test/([^/]+)/(export|originals/([0-9]{1,9}))')
DOCUMENTS = {
    'guide': ('mask-api-guide.md', 'text/plain; charset=utf-8'),
    'openapi.json': ('mask-api-openapi.json', 'application/json; charset=utf-8'),
}


@dataclass
class Response:
    body: object
    status: int = 200
    mime: str | None = None
    filename: str | None = None


@dataclass
class Snapshot:
    state: dict
    predicted: dict
    edited: dict
    image: bytes | None

    @property
    def current(self):
        return {**self.predicted, **self.edited}


class APIFailure(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code

    def response(self):
        return Response({'error': self.code, 'message': str(self)}, self.status)


def link(path, **params):
    query = urlencode({key: value for key, value in params.items() if value is not None})
    return path + ('?' + query if query else '')


def case_path(collection, identifier):
    return f'{PREFIX}/cases/{collection}/' + quote(identifier, safe='')


def state_links(state, token=None):
    path = case_path(state['collection'], state['id'])
    draft = token if not state['saved'] else None
    endpoints = {'self': link(path, draft=draft)}
    for key, suffix in [('image', 'image'), ('overlay', 'overlay'), ('operations', 'operations')]:
        endpoints[key] = link(f'{path}/{suffix}', draft=draft)
    endpoints['masks'] = {layer: link(f'{path}/masks/{layer}', draft=draft) for layer in KEYS}
    if state['saved']:
        endpoints['download'] = f'{path}/download'
        if state['collection'] == 'test':
            endpoints['export'] = f'{path}/export'
    return dict(state, links=endpoints)


def crop(image, box):
    if box is None:
        return image
    if not re.fullmatch(r'\d{1,7},\d{1,7},\d{1,7},\d{1,7}', box):
        raise ValueError('box 需為 left,top,right,bottom 四個整數。')
    left, top, right, bottom = map(int, box.split(','))
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError('box 必須位於原圖格網內，右下邊界不含在裁切內。')
    return image.crop((left, top, right, bottom))


def render_png(blob, box=None):
    with Image.open(BytesIO(blob)) as image:
        if image.format == 'PNG' and box is None:
            return blob
        return png(crop(image, box))


def summary(collection, row):
    size = row['size'] if collection == 'mask' else (row['width'],row['height'])
    return dict(collection=collection,id=row['id'] if collection == 'mask' else row['name'],
                name=row['name'],scope=row['scope'] if collection == 'mask' else row['route'],
                width=size[0],height=size[1],revision=row.get('revision'),updatedAt=row['updatedAt'],saved=True)


def describe(collection, record):
    identifier = record['id'] if collection == 'mask' else record['name']
    layers = {
        key: {'predicted': key in record['predicted'], 'edited': key in record['edited'],
              'current': key in record['predicted'] or key in record['edited']}
        for key in KEYS
    }
    result = dict(collection=collection,id=identifier,name=record['name'],
                scope=record['scope'] if collection == 'mask' else record['route'],
                width=record['width'],height=record['height'],revision=record['revision'],
                saved=record['saved'] if collection == 'mask' else True,
                updatedAt=record['updatedAt'],layers=layers,directionAnchor=record.get('directionAnchor','cyan'),
                directionReference=record.get('directionReference'),
                coordinateSpace='native-display-pixels',origin='top-left')
    if collection == 'test':
        statuses = record.get('layerStatus', {})
        for key, layer in layers.items():
            layer['status'] = statuses.get(key)
        files = {entry['file']: entry for entry in record.get('originalFiles', [])}
        path = case_path(collection, identifier)
        originals = [dict(name=Path(member).name, sha256=files.get(member, {}).get('sha256'),
                          url=f'{path}/originals/{index}')
                     for index, member in enumerate(record['originals'])]
        result.update(originals=originals, method=record['method'], illumination=record['illumination'])
    return result


def operation_layers(ops):
    if not isinstance(ops, list) or not 0 < len(ops) <= MAX_OPERATIONS:
        raise ValueError(f'operations 需提供 1 至 {MAX_OPERATIONS} 筆操作。')
    if any(not isinstance(item, dict) for item in ops):
        raise ValueError('每筆操作都必須是 JSON 物件。')
    expanded = []
    for item in ops:
        key = item.get('layer')
        if key == 'all' and item == {'layer': 'all', 'op': 'reset'}:
            expanded.extend({'layer': layer, 'op': 'reset'} for layer in KEYS)
        elif key in KEYS:
            expanded.append(item)
        else:
            raise ValueError('圖層無效，all 只適用於 reset。')
    if len(expanded) > MAX_OPERATIONS:
        raise ValueError(f'整批最多 {MAX_OPERATIONS} 筆圖層操作。')
    return expanded, tuple(dict.fromkeys(item['layer'] for item in expanded))


class MaskAPI:
    def __init__(self, mask_store, test_store, colors, find_source, import_source, remember_source, find_test):
        self.mask_store = mask_store
        self.test_store = test_store
        self.colors = colors
        self.find_source = find_source
        self.import_source = import_source
        self.remember_source = remember_source
        self.find_test = find_test

    def case(self, collection, identifier, source=None):
        if collection == 'test':
            return describe(collection, self.test_store.get(identifier))
        return describe(collection, self.mask_store.state(identifier, source))

    def snapshot(self, collection, identifier, source, keys, image=False):
        if collection == 'test':
            record, predicted, edited, display = self.test_store.snapshot(identifier, keys, image)
            return Snapshot(describe(collection,record),predicted,edited,display)
        with self.mask_store.transaction():
            record = self.mask_store.state(identifier, source)
            if not record['saved']:
                predicted = {key: data for key in keys if (data := source.read(key)) is not None}
                display = source.read('image') if image else None
                return Snapshot(describe(collection,record),predicted,{},display)
            predicted, edited = [
                {key:self.mask_store.content(identifier, version, key) for key in keys if key in record[version]}
                for version in ('predicted','edited')
            ]
            display = self.mask_store.content(identifier,'predicted','image') if image else None
            return Snapshot(describe(collection,record),predicted,edited,display)

    def asset(self, collection, identifier, action, layer, source, query):
        version = query.get('version',['current'])[0]
        box = query.get('box',[None])[0]
        if action == 'image':
            snapshot = self.snapshot(collection,identifier,source,(),True)
            return Response(render_png(snapshot.image, box), mime='image/png')
        if action == 'masks' and layer:
            if version not in ('current','predicted','edited'):
                raise ValueError('version 需為 current、predicted 或 edited。')
            snapshot = self.snapshot(collection,identifier,source,(layer,))
            variants = {'current': snapshot.current, 'predicted': snapshot.predicted, 'edited': snapshot.edited}
            mask = variants[version].get(layer)
            if mask is None:
                raise APIFailure(404,'mask_missing','這個版本沒有該圖層。')
            return Response(render_png(mask, box), mime='image/png')
        if action == 'overlay':
            if version not in ('current','predicted'):
                raise ValueError('疊圖的 version 需為 current 或 predicted。')
            if collection == 'test':
                return Response(render_png(self.test_store.read_overlay(identifier,version),box),mime='image/png')
            snapshot = self.snapshot(collection,identifier,source,KEYS,True)
            masks = snapshot.current if version == 'current' else snapshot.predicted
            image = render_overlay(snapshot.image,masks,self.colors,
                                   direction_anchor=snapshot.state['directionAnchor'],
                                   direction_reference=snapshot.state['directionReference'])
            return Response(png(crop(image,box)),mime='image/png')
        raise APIFailure(404,'not_found','找不到這項資源。')

    def operations(self, collection, identifier, source, token, request, query):
        if type(request.get('revision')) is not int or request['revision'] < 0:
            raise ValueError('revision 需為檢體目前的非負整數版本。')
        dry_run = request.get('dryRun',False)
        if type(dry_run) is not bool:
            raise ValueError('dryRun 需為布林值。')
        if set(request) - {'revision','operations','dryRun','preview'}:
            raise ValueError('操作請求含未支援的欄位。')
        preview = request.get('preview')
        if preview is not None and (not dry_run or preview not in (*KEYS,'overlay')):
            raise ValueError('preview 只可用於 dryRun，值為圖層名稱或 overlay。')
        ops, keys = operation_layers(request.get('operations'))
        if preview == 'overlay':
            keys = KEYS
        elif preview and preview not in keys:
            keys = (*keys,preview)
        snapshot = self.snapshot(collection,identifier,source,keys,preview == 'overlay')
        state = snapshot.state
        revision = state['revision']
        if request['revision'] != revision:
            raise EditConflict('版本已更新。請重新讀取檢體後再套用。')
        size = (state['width'],state['height'])
        changes, stats = apply_operations(size,snapshot.current,snapshot.predicted,ops)
        if preview:
            final = snapshot.current
            for key, mask in changes.items():
                final[key] = mask if mask is not None else snapshot.predicted.get(key)
            box = query.get('box',[None])[0]
            if preview == 'overlay':
                image = render_overlay(snapshot.image,final,self.colors,direction_anchor=state['directionAnchor'],
                                       direction_reference=state['directionReference'])
                return Response(png(crop(image,box)),mime='image/png')
            mask = final.get(preview)
            if mask is None:
                mask = png(Image.new('L',size))
            return Response(render_png(mask,box),mime='image/png')
        committed = bool(changes) and not dry_run
        if committed:
            if collection == 'test':
                revision = self.test_store.update_edited(identifier,changes,revision)['revision']
            else:
                payload = {key: base64.b64encode(data).decode('ascii') if data is not None else None
                           for key, data in changes.items()}
                revision = self.mask_store.mutate(identifier,dict(revision=revision,masks=payload),source,token=token)['revision']
        return Response(dict(collection=collection,id=state['id'],baseRevision=state['revision'],revision=revision,
                             dryRun=dry_run,committed=committed,stats=stats))

    def analyzed(self, packet, name):
        editor = packet['editor']
        token = editor['token']
        source = self.find_source(editor['id'],token)
        state = self.case('mask',editor['id'],source)
        layers = {key: {k: layer.get(k) for k in ('status','pixels')}
                  for key, bundle in packet['layers'].items()
                  if (layer := bundle.get('gray' if packet.get('primaryMethod') == 'gray' else 'specialized'))}
        return dict(name=name,route=packet['route'],kind=packet['kind'],detection=packet.get('detection'),
                    width=state['width'],height=state['height'],layers=layers,
                    maskCase=state_links(state,token),testDraft=packet['testDraft'],
                    links={'saveTest':f'{PREFIX}/cases/test','analysisZip':packet['download']})

    def test_asset(self, identifier, action, index, query):
        if action == 'export':
            version = query.get('version', ['predicted'])[0]
            split = query.get('split', ['unassigned'])[0]
            data = self.test_store.export(identifier, version, split)
            return Response(data, mime='application/zip', filename=f'{identifier}-{version}-{split}.zip')

        originals = self.test_store.get(identifier)['originals']
        if index >= len(originals):
            raise APIFailure(404, 'original_missing', '找不到指定的上傳原檔。')
        member = originals[index]
        data, mime = self.test_store.read(identifier, member)
        return Response(data, mime=mime, filename=Path(member).name)

    def request(self, method, path, query, body=None):
        try:
            return self._request(method,path,query,body)
        except APIFailure as exc:
            return exc.response()
        except EditConflict as exc:
            return APIFailure(409,'revision_conflict',str(exc)).response()
        except TestNameConflict as exc:
            return APIFailure(409,'name_conflict',str(exc)).response()
        except FileNotFoundError:
            return APIFailure(404,'not_found','找不到檢體、檔案或未儲存的預測。').response()
        except (ValueError, OSError) as exc:
            return APIFailure(422,'invalid_request',str(exc)).response()

    def _request(self, method, path, query, body):
        if method == 'GET':
            if path in (PREFIX,PREFIX+'/'):
                return Response(dict(apiVersion='1',collections=['test','mask'],layers=list(KEYS),
                                     operations=['add','remove','replace','reset'],
                                     shapes=['rectangle','circle','polygon','stroke'],
                                     coordinateSpace='native-display-pixels',origin='top-left',
                                     links={'cases':PREFIX+'/cases','guide':PREFIX+'/guide',
                                            'openapi':PREFIX+'/openapi.json','analyze':PREFIX+'/analyze',
                                            'import':PREFIX+'/cases/import','detect':PREFIX+'/detect',
                                            'health':PREFIX+'/health','inputs':PREFIX+'/inputs',
                                            'visibleFeatures':PREFIX+'/visible-features',
                                            'libraryOverlap':PREFIX+'/library/overlap',
                                            'libraryInventory':PREFIX+'/library/inventory'}))
            if path == PREFIX+'/library/inventory':
                if set(query) - {'pack'} or len(query.get('pack', [])) > 1:
                    raise ValueError('只接受單一 pack 參數。')
                return Response(inventory(query.get('pack', [None])[0]))
            if path == PREFIX+'/library/overlap':
                if set(query) != {'pack', *VIEW_FIELDS} or any(
                        not isinstance(values, list) or len(values) != 1
                        or not isinstance(values[0], str) or not values[0].strip()
                        for values in query.values()):
                    raise ValueError('請各提供一次 pack、group、case、view 和 input。')
                return Response(overlap(**{k: v[0] for k, v in query.items()}))
            if path.removeprefix(PREFIX+'/') in DOCUMENTS:
                file,mime = DOCUMENTS[path.removeprefix(PREFIX+'/')]
                return Response((Path(__file__).parent/file).read_bytes(),mime=mime)
            if path == PREFIX+'/cases':
                name = query.get('collection',[None])[0]
                if name is not None and name not in ('test','mask'):
                    raise ValueError('collection 需為 test 或 mask。')
                rows = []
                if name in (None,'test'):
                    rows.extend(state_links(summary('test',row)) for row in self.test_store.list())
                if name in (None,'mask'):
                    rows.extend(state_links(summary('mask',row)) for row in self.mask_store.list())
                rows.sort(key=lambda r:r['updatedAt'],reverse=True)
                return Response({'cases':rows})
            match = TEST_ASSET_PATH.fullmatch(path)
            if match:
                encoded, action, index = match.groups()
                return self.test_asset(unquote(encoded), action, int(index) if index is not None else None, query)
        elif method == 'POST':
            if not isinstance(body,dict):
                raise ValueError('請提供 JSON 物件。')
            if path == PREFIX+'/cases/test':
                row = self.test_store.save(body.get('name'),self.find_test(body.get('token')))
                return Response(state_links(describe('test',row)))
            if path == PREFIX+'/cases/import':
                source = self.import_source(body.get('source'),body.get('viewId'))
                token = self.remember_source(source)
                return Response(state_links(self.case('mask',source.id,source),token))
        match = CASE_PATH.fullmatch(path)
        if match:
            collection, encoded, action, layer = match.groups()
            identifier = unquote(encoded)
            if collection == 'mask' and not re.fullmatch(r'[a-f0-9]{64}',identifier):
                raise ValueError('遮罩檢體 ID 無效。')
            token = query.get('draft',[None])[0] if collection == 'mask' else None
            source = self.find_source(identifier,token) if token else None
            if method == 'GET':
                if action is None:
                    return Response(state_links(self.case(collection,identifier,source),token))
                if not layer and action == 'download':
                    if collection == 'test':
                        data = self.test_store.download(identifier)
                        filename = self.test_store.get(identifier)['name']+'.zip'
                    else:
                        version = query.get('version',['predicted'])[0]
                        split = query.get('split',['unassigned'])[0]
                        if version not in ('predicted','edited') or split not in SPLITS:
                            raise ValueError('下載版本或資料夾無效。')
                        data = self.mask_store.export(identifier,version,split)
                        filename = f'mask-{identifier[:12]}-{version}.zip'
                    return Response(data,mime='application/zip',filename=filename)
                if (action == 'masks' and layer is not None) or (action in ('image','overlay') and layer is None):
                    return self.asset(collection,identifier,action,layer,source,query)
            elif method == 'POST' and action == 'operations' and not layer:
                return self.operations(collection,identifier,source,token,body,query)
        raise APIFailure(404,'not_found','找不到這項 API。')
