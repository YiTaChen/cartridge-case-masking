"""Local browser interface for version 2. Receives and processes only local uploads."""
from __future__ import annotations

import argparse
import base64
from binascii import Error as Base64Error
from hashlib import file_digest
from hmac import compare_digest
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import mimetypes
import os
from pathlib import Path
import re
from struct import unpack
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Event, Lock, Thread
from urllib.parse import parse_qs,quote,unquote,urlencode,urlsplit
from uuid import uuid4
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT.parent))
from mm_next.analyze_v2 import ROUTES
from mm_next.app.drag_direction import infer_direction, paint_direction
from mm_next.app.inputs import IMAGE_FORMATS, IMAGE_PIXELS, MAX_UPLOAD
from mm_next.app.input_type import describe_detection
from mm_next.app.mask_api import MaskAPI, PREFIX as API_PREFIX
from mm_next.app.mask_store import EditConflict, MaskStore, Source, SPLITS, binary_image, mask_plane, source_id
from mm_next.app.test_results import TestDraft, TestNameConflict, TestResultStore, render_overlay
from mm_next.app.visible_features import analyze_bytes
from multimodal.contract.evaluate import regrid, read_binary, KEYS

COLORS={'red':[244,87,100],'cyan':[52,186,219],'green':[52,197,140],'drag':[101,131,249],'purple':[184,103,234]}
RESULT_LIMIT=96*1024*1024
ROUTES_FOR_EXAMPLES=HERE/'examples'/'catalog.json'
EXTERNAL_REVIEW=HERE.parents[2]/'outputs'/'9mm_外部資料驗證'
EXTERNAL_TABLES={
    '既有與新增輸入清冊.csv','下載與遮罩檔案清冊.csv','所有逐層分數.csv','低於90逐層.csv','缺可比人工標記.csv',
    '獨立盲標抽樣.csv','CSAFE_135份原始量測清冊.csv','Dundee_1703個來源名稱配對清冊.csv',
    '實拍紅青邊界一致性診斷.csv','細痕跨視圖穩定性.csv','分層統計.csv','新檢體按研究與光源.csv','原生及浮雕通用分支對照.csv',
    '同張照片的兩份人工標註.csv','Dundee_缺青層的次級重建.csv',
    '逐案複核與修正.csv','修正前後分層比較.csv','雙光源人工輪廓一致性.csv','逐枚檢體複核索引.csv',
}
results=OrderedDict()
results_lock=Lock()
slots=BoundedSemaphore(2)
detect_slots=BoundedSemaphore(2)
feature_slots=BoundedSemaphore(1)
drafts=OrderedDict()
mask_store=MaskStore(EXTERNAL_REVIEW.parent/'已儲存遮罩')
test_store=TestResultStore(HERE.parents[2]/'result', COLORS)
test_drafts=OrderedDict()
test_path=re.compile(r'/test-results/([^/]+)(?:/(asset|edit|download|export))?')
editor_path = re.compile(r'/mask-edits/([a-f0-9]{64})(?:/(image|predicted|edited|export)(?:/(red|cyan|green|drag|purple))?)?')
MAX_EDIT_BODY = 64*1024*1024
ILLUMINATIONS = ('unknown','ring','side')
AMES_RED_PROFILES = ('official','local')
CONTROL_PATH = API_PREFIX+'/app/'
CONTROL_SECRET = re.compile(r'[A-Za-z0-9_-]{32,128}')


def remember_draft(token, source):
    with results_lock:
        drafts[token]=source
        while len(drafts)>36 or sum(draft.archive_bytes for draft in drafts.values())>RESULT_LIMIT:
            drafts.popitem(last=False)


def editor_draft(case_id, token):
    with results_lock:
        source=drafts.get(token)
        if source and source.id==case_id:
            drafts.move_to_end(token)
            return source
    return None


def remember_test(token, draft):
    with results_lock:
        test_drafts[token]=draft
        while len(test_drafts)>12 or sum(len(d.archive)+sum(len(b) for _,b in d.originals)
                                          for d in test_drafts.values())>2*RESULT_LIMIT:
            test_drafts.popitem(last=False)


def test_draft(token):
    if not isinstance(token,str):
        raise ValueError('找不到本次測試。')
    with results_lock:
        draft=test_drafts.get(token)
        if draft:
            test_drafts.move_to_end(token)
    if draft is None:
        raise FileNotFoundError
    return draft


def test_asset(base, member):
    return base+'/asset?'+urlencode({'member':member})


def test_row(row):
    name=row['name']
    base='/test-results/'+quote(name,safe='')
    originals=row['originals']
    names=[Path(path).name for path in originals]
    own_labels=names if len(names)==len(set(names)) else originals
    original={label:test_asset(base,path) for label,path in zip(own_labels,originals)}
    masks={key:test_asset(base,path) for key,path in row['masks'].items()}
    public={key:value for key,value in row.items() if key!='draftId'}
    return dict(public,urls=dict(display=test_asset(base,row['display']),
                             combined=test_asset(base,row['combined']),masks=masks,originals=original,
                             download=base+'/download',editor='/?'+urlencode({'editTest':name})))


def test_editor_state(row):
    name=row['name']
    base='/test-results/'+quote(name,safe='')
    return dict(id=source_id('test',name),name=name,scope=row['route'],test=True,saved=True,
                width=row['width'],height=row['height'],revision=row['revision'],updatedAt=row['updatedAt'],
                imageUrl=test_asset(base,row['display']),
                predicted={key:test_asset(base,path) for key,path in row['predicted'].items()},
                edited={key:test_asset(base,path) for key,path in row['edited'].items()})


def register_editor_source(source):
    token=uuid4().hex
    remember_draft(token,source)
    return token


def mask_api():
    return MaskAPI(mask_store,test_store,COLORS,editor_draft,import_editor,register_editor_source,test_draft)


def bundled_examples():
    return json.loads(ROUTES_FOR_EXAMPLES.read_text(encoding='utf-8')) if ROUTES_FOR_EXAMPLES.exists() else []


def input_catalog():
    input_types = {'photo_pair':'raster-pair','synthetic_multilight':'six-light-zip'}
    routes = [dict(kind=kind, label=label, input=input_types.get(kind, 'x3p' if domain=='height' else 'raster'))
              for kind,(domain,label) in ROUTES.items()]
    examples = []
    for item in bundled_examples():
        example = dict(item, url='/examples/'+quote(item['file'], safe=''))
        if partner := item.get('partner'):
            example['partnerUrl'] = '/examples/'+quote(partner, safe='')
        examples.append(example)
    return dict(routes=routes, examples=examples, maxUploadBytes=MAX_UPLOAD, maxImagePixels=IMAGE_PIXELS,
                minRasterSide=64, rasterFormats=sorted(IMAGE_FORMATS), illumination=ILLUMINATIONS,
                amesRedProfiles=AMES_RED_PROFILES)


def checked_asset(root, name):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()) or path.suffix.lower() not in ('.jpg','.jpeg','.png','.webp') or not path.is_file():
        raise FileNotFoundError
    return path


def import_editor(kind, view_id):
    if not isinstance(view_id,str) or not 0 < len(view_id) <= 128:
        raise ValueError('找不到指定檢體。')
    if kind=='external':
        index=EXTERNAL_REVIEW/'data.js'
        text=index.read_text(encoding='utf-8').strip().removesuffix(';')
        view=next((v for v in json.loads(text.split('=',1)[1])['views'] if v['id']==view_id), None)
        if view is None:
            raise FileNotFoundError
        folder=EXTERNAL_REVIEW
        name=f'{view["case"]} · {view["variant"] if view["domain"]=="photo" else view["domain"]}'
        scope={'photo':'實拍顯微照片','relief':'灰階浮雕','height':'原生高度顯示圖'}.get(view['domain'],'外部檢體')
        files={'image':view['reviewInput'],**{key:layer.get('reviewPred') for key,layer in view['layers'].items()}}
    elif kind=='gray':
        folder=HERE/'library'/'gray'
        rows=[v for v in json.loads((folder/'index.json').read_text())['entries']
              if v['case']==view_id and v['view']=='gray' and v.get('predictionView') is True]
        if not rows or len({v['input'] for v in rows})!=1:
            raise FileNotFoundError
        name=view_id
        scope='作業灰階原圖'
        files={'image':rows[0]['input'],**{v['layer']:v.get('current') for v in rows}}
    else:
        raise ValueError('資料來源無效。')
    paths={key:checked_asset(folder,file) for key,file in files.items() if file}
    with Image.open(paths['image']) as im:
        size=im.size
    for key,path in paths.items():
        if key!='image':
            with Image.open(path) as im:
                if im.size!=size:
                    raise ValueError('此檢體的遮罩與原圖格網不一致。')
    return Source(source_id(kind,view_id),name,size,scope,lambda part: paths[part].read_bytes() if part in paths else None)



def preview(image):
    file=BytesIO()
    image.save(file,'WEBP',quality=83,method=2)
    return base64.b64encode(file.getvalue()).decode('ascii')


def overlay(canvas, mask, size, color, direction=None):
    original=canvas.copy()
    if mask is not None:
        visible=np.asarray(Image.fromarray(mask).resize(size,Image.Resampling.NEAREST))
        original[visible]=(.48*original[visible]+.52*np.asarray(color)).round().astype('uint8')
    return preview(paint_direction(Image.fromarray(original), direction))


def library_drag_direction(query):
    pack = query.get('pack', [''])[0]
    if pack not in ('gray','cross'):
        raise FileNotFoundError
    folder = HERE/'library'/pack
    values = {key:query.get(key, [''])[0] for key in ('input','cyan','drag')}
    if not all(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,175}', value) for value in values.values()):
        raise FileNotFoundError
    with Image.open(checked_asset(folder, values['input'])) as image:
        size = image.size
    masks = {key:np.asarray(binary_image(checked_asset(folder, values[key]).read_bytes(), size)) > 0
             for key in ('cyan','drag')}
    return infer_direction(masks)


def collect(out):
    replay=out/'replay'
    manifest=json.loads((replay/'manifest.json').read_text())[0]
    stage=json.loads((replay/'evaluation.json').read_text())['records']
    diagnostics=json.loads((out/'diagnostics.json').read_text())
    shape=manifest['height'],manifest['width']
    validity=read_binary(manifest['validity_mask']) if manifest.get('validity_mask') else None
    shrink=min(1,510/max(shape))
    size=(max(1,round(shape[1]*shrink)),max(1,round(shape[0]*shrink)))
    with Image.open(manifest['display']) as image:
        full_image=image.convert('RGB')
        orig=full_image.resize(size,Image.Resampling.LANCZOS)
    with Image.open(manifest['gray_png']) as image:
        gray=image.convert('RGB').resize(size,Image.Resampling.LANCZOS)
    layers={}
    files={}
    for row in stage:
        key,method=row['layer'],row['method']
        path=None
        if method=='specialized' and manifest['masks'].get(key):
            path=Path(manifest['masks'][key])
        elif method=='gray':
            path=out/'gray'/f'{key}.png'
        elif method=='fusion' and row.get('fusionPath'):
            path=Path(row['fusionPath'])
        pixels=None
        if path is not None and path.is_file() and row['predicted'] is not None:
            with Image.open(path) as stored:
                pixels = regrid(np.asarray(mask_plane(stored)) > 0, shape)
            if method=='gray' and validity is not None:
                pixels &= validity
            files[f'{method}/{key}.png']=pixels
        coat=layers.setdefault(key,{'scope':manifest['layerScopes'][key]})
        coat[method]={'image':overlay(np.asarray(orig),pixels,size,COLORS[key]),
                      'pixels':int(pixels.sum()) if pixels is not None else None,
                      'status':row['status'],'agreement':row['agreement']}
    direction_anchor=diagnostics.get('dragDirectionAnchor','cyan')
    direction_reference=diagnostics.get('dragDirectionReference')
    directions={}
    for method in ('specialized','gray','fusion'):
        anchor=direction_anchor if method!='gray' else 'cyan'
        direction=infer_direction({key:files.get(f'{method}/{key}.png') for key in (anchor,'drag')},
                                  anchor_layer=anchor, reference=direction_reference if method!='gray' else None)
        if direction is not None:
            directions[method]=direction
            drag_fill=files[f'{method}/drag.png'] if anchor=='cyan' else None
            layers['drag'][method]['image']=overlay(np.asarray(orig),drag_fill,
                                                   size,COLORS['drag'],direction)
    use_gray = manifest['mode'] == 'assignment_gray' or (
        manifest['mode'] == 'height_palette' and diagnostics.get('method') != 'verified_relative_height_palette')
    primary = 'gray' if use_gray else 'specialized'
    primary_masks={key:files[f'{primary}/{key}.png'] for key in KEYS if f'{primary}/{key}.png' in files}
    buffered=BytesIO()
    with ZipFile(buffered,'w',ZIP_DEFLATED) as archive:
        for name,pixels in files.items():
            stream=BytesIO()
            Image.fromarray(pixels.astype('uint8')*255).save(stream,'PNG')
            archive.writestr(name,stream.getvalue())
        for image,name in ((manifest['display'],'display.png'),(manifest['gray_png'],'gray-input.png'),
                           (manifest.get('validity_mask'),'valid.png')):
            if image:
                archive.write(image,name)
        prior = out/'primary-specialized'/'drag.png'
        if prior.is_file():
            archive.write(prior,'primary-specialized/drag.png')
        archive.writestr('diagnostics.json',json.dumps(dict(diagnostics,dragDirection=directions),
                                                      ensure_ascii=False,indent=2))
        if manifest['mode'] == 'height_palette' and (out/'valid.png').is_file():
            archive.write(out/'valid.png', 'relative-height-support.png')
        archive.writestr('evaluation.json',json.dumps([{k:v for k,v in row.items() if k!='fusionPath'}
                                                      for row in stage],ensure_ascii=False,indent=2))
        stream=BytesIO()
        render_overlay(full_image,primary_masks,COLORS,direction=directions.get(primary),
                       direction_anchor=direction_anchor).save(stream,format='PNG')
        if buffered.tell()+stream.tell() < RESULT_LIMIT-64*1024:
            archive.writestr('combined.png',stream.getbuffer())
    pair=diagnostics.get('pairRegistration') or {}
    quality=diagnostics.get('greenAngularCoverage') or {}
    if quality.get('warning'):
        layers['green']['warning']={'message':quality['warning'],'coverageDegrees':quality['coverageDegrees'],
                                    'evaluableDegrees':quality['evaluableDegrees']}
    return {'images':{'original':preview(orig),'grayInput':preview(gray)},'layers':layers,
            'aspect':f'{size[0]} / {size[1]}','dimensions':[shape[1],shape[0]],'route':manifest['routeLabel'],
            'pair':{'used':bool(pair.get('pair_used')),'agreement':pair.get('agreement')} if pair else None,
            'primaryMethod':primary, 'fineReleased':diagnostics.get('fineReleased',[]),
            'singleBlueTrial':diagnostics.get('singleBlueTrial'),
            'dragDirection':directions, 'dragDirectionAnchor':direction_anchor,
            'dragDirectionReference':direction_reference}, buffered.getvalue()


def read_exact(stream, count):
    data=stream.read(count)
    if len(data)!=count:
        raise ValueError('上傳未完成，請重新選擇檔案。')
    return data


def inputs(stream, count, route, base):
    if route=='photo_pair':
        if count<=8 or count>2*MAX_UPLOAD+8:
            raise ValueError('兩張照片各需小於 35 MB。')
        primary_size, partner_size=unpack('>II',read_exact(stream,8))
        if count!=primary_size+partner_size+8 or not (0<primary_size<=MAX_UPLOAD and 0<partner_size<=MAX_UPLOAD):
            raise ValueError('照片組資料格式無效。')
        primary,partner=base/'side-photo',base/'ring-photo'
        primary.write_bytes(read_exact(stream,primary_size))
        partner.write_bytes(read_exact(stream,partner_size))
        return [str(primary), '--partner',str(partner)]
    if not 0<count<=MAX_UPLOAD:
        raise ValueError('單一檔案需小於 35 MB。')
    primary=base/{'height':'input.x3p','ames_height':'input.x3p','synthetic_multilight':'lights.zip'}.get(route,'image')
    primary.write_bytes(read_exact(stream,count))
    return [str(primary)]


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def send(self,data,mime,status=200,download_name=None):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; form-action 'self'; frame-ancestors 'none'")
        self.send_header('Content-Length',str(len(data)))
        if download_name:
            if re.fullmatch(r'[A-Za-z0-9 _.()-]+',download_name):
                self.send_header('Content-Disposition',f'attachment; filename="{download_name}"')
            else:
                self.send_header('Content-Disposition',"attachment; filename*=UTF-8''"+quote(download_name,safe=''))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            return

    def payload(self,data,status=200):
        self.send(json.dumps(data,ensure_ascii=False).encode('utf-8'),'application/json; charset=utf-8',status)

    def trusted(self):
        host=self.headers.get('Host','')
        origin=self.headers.get('Origin')
        return re.fullmatch(r'(?:localhost|127\.0\.0\.1)(?::\d{1,5})?',host) and (not origin or origin=='http://'+host)

    def app_control(self, shutdown=False):
        if self.server.agent_token is None:
            return self.payload({'error':'not_found','message':'Managed app control is unavailable.'},404)
        scheme, _, bearer = self.headers.get('Authorization','').partition(' ')
        if scheme.lower() != 'bearer' or not CONTROL_SECRET.fullmatch(bearer) or not compare_digest(bearer,self.server.agent_token):
            return self.payload({'error':'unauthorized','message':'The managed app token is required.'},401)
        if shutdown:
            with self.server.control_lock:
                initiate = not self.server.stopping.is_set()
                self.server.stopping.set()
            try:
                self.payload({'status':'stopping','pid':os.getpid()},202)
            finally:
                if initiate:
                    Thread(target=self.server.shutdown,daemon=True).start()
            return
        status = 'stopping' if self.server.stopping.is_set() else 'running'
        self.payload({'status':status,'pid':os.getpid()})

    def do_GET(self):
        if not self.trusted():
            return self.send_error(403)
        url=urlsplit(self.path)
        path=url.path
        if path==CONTROL_PATH+'status':
            return self.app_control()
        if path==API_PREFIX+'/health':
            stopping = self.server.stopping.is_set()
            return self.payload({'status':'stopping' if stopping else 'ready','apiVersion':'1'},503 if stopping else 200)
        if path==API_PREFIX+'/inputs':
            return self.payload(input_catalog())
        if path==API_PREFIX+'/library-drag-direction':
            try:
                return self.payload({'direction':library_drag_direction(parse_qs(url.query))})
            except (FileNotFoundError, ValueError, OSError):
                return self.payload({'direction':None},404)
        if path==API_PREFIX or path.startswith(API_PREFIX+'/'):
            query = parse_qs(url.query, keep_blank_values=path == API_PREFIX+'/library/overlap')
            return self.api_response(mask_api().request('GET', path, query))
        assets={'/':('index.html','text/html'),'/theme.js':('theme.js','text/javascript'),'/viewer.js':('viewer.js','text/javascript'),
                '/library.js':('library.js','text/javascript'),'/style.css':('style.css','text/css'),
                '/visible-features.js':('visible-features.js','text/javascript'),
                '/i18n.js':('i18n.js','text/javascript'),'/i18n-ui.js':('i18n-ui.js','text/javascript'),
                '/i18n-service.js':('i18n-service.js','text/javascript'),
                '/i18n-viewer.js':('i18n-viewer.js','text/javascript'),
                '/i18n-workspaces.js':('i18n-workspaces.js','text/javascript'),
                '/i18n-library.js':('i18n-library.js','text/javascript'),
                '/mask-editor.js':('mask-editor.js','text/javascript'),'/mask-editor.css':('mask-editor.css','text/css'),
                '/mask-workspace.js':('mask-workspace.js','text/javascript'),
                '/test-workspace.js':('test-workspace.js','text/javascript')}
        if path in assets:
            name,mime=assets[path]
            content=(HERE/name).read_bytes()
            if path=='/' and (EXTERNAL_REVIEW/'data.js').is_file() and (EXTERNAL_REVIEW/'index.html').is_file():
                link='<a class="external-link" href="/external-review/" data-i18n>外部資料驗證與盲標</a>'
                content=content.replace(b'<!-- external-review-link -->',link.encode())
            return self.send(content,mime+'; charset=utf-8')
        if path=='/test-results':
            return self.payload([test_row(row) for row in test_store.list()])
        match=test_path.fullmatch(path)
        if match:
            return self.test_get(unquote(match[1]),match[2],parse_qs(url.query,keep_blank_values=match[2]=='export'))
        if path=='/mask-edits':
            return self.payload(mask_store.list())
        editor=editor_path.fullmatch(path)
        if editor:
            return self.editor_get(editor.groups(),parse_qs(urlsplit(self.path).query))
        if path.startswith('/external-review/'):
            name=unquote(path[len('/external-review/'):]) or 'index.html'
            if name=='reader-bundle.zip':
                bundle=EXTERNAL_REVIEW.parent/'9mm_外部細痕雙人盲標包.zip'
                if bundle.is_file():
                    return self.send(bundle.read_bytes(),'application/zip',download_name=bundle.name)
                return self.send_error(404)
            file=(EXTERNAL_REVIEW/name).resolve()
            allowed=name in ('index.html','評估報告.html','逐案修正報告.html','上輪評估報告.html','上輪清冊與計分.zip','修正版本稽核.json','逐案修正對照.png','同張照片的人工輪廓.png','review.css','data.js','blind-data.js','load-review.js','review.js','readers.js','i18n-review.js')
            allowed=allowed or (name.startswith('assets/') and file.suffix.lower() in ('.png','.webp','.jpg','.jpeg'))
            native_x3p=bool(re.fullmatch(r'sources/x3p/([0-9a-f]{2})/\1[0-9a-f]{62}\.x3p',name))
            source_mask=bool(re.fullmatch(r'sources/dundee-512/([0-9a-f]{2})/\1[0-9a-f]{62}\.png',name))
            allowed=allowed or native_x3p or source_mask
            allowed=allowed or name in EXTERNAL_TABLES
            if allowed and file.is_relative_to(EXTERNAL_REVIEW.resolve()) and file.is_file():
                if name in EXTERNAL_TABLES:
                    return self.send(file.read_bytes(),'text/csv; charset=utf-8',download_name=name)
                if native_x3p:
                    proposal=parse_qs(urlsplit(self.path).query).get('download',[''])[0]
                    filename=proposal if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 _.-]{0,120}\.x3p',proposal) else file.name
                    return self.send(file.read_bytes(),'application/octet-stream',download_name=filename)
                return self.send(file.read_bytes(),mimetypes.guess_type(file.name)[0] or 'application/octet-stream')
            return self.send_error(404)
        if path=='/favicon.ico':
            return self.send(b'','image/x-icon',204)
        match=re.fullmatch(r'/library/(gray|cross)/(index\.json|[a-zA-Z0-9][a-zA-Z0-9_.-]*\.(?:png|jpg|jpeg|webp))',path)
        if match:
            folder,name=match.groups()
            asset=HERE/'library'/folder/name
            if asset.is_file():
                mime=mimetypes.guess_type(name)[0]
                return self.send(asset.read_bytes(),mime)
            return self.send_error(404)
        if path=='/examples':
            return self.payload(bundled_examples())
        if re.fullmatch(r'/examples/[a-z0-9][a-z0-9_.-]{0,80}',path):
            asset=HERE/'examples'/path.rsplit('/',1)[1]
            if asset.is_file() and asset.name!='catalog.json':
                preview=re.fullmatch(r'route-([a-z_]+)\.webp',asset.name)
                if preview and preview[1] in ROUTES:
                    return self.send(asset.read_bytes(),'image/webp')
                return self.send(asset.read_bytes(),'application/octet-stream',download_name=asset.name)
        if re.fullmatch(r'/download/[a-f0-9]{32}',path):
            with results_lock:
                archive=results.get(path.rsplit('/',1)[-1])
            if archive:
                return self.send(archive,'application/zip',download_name='9mm-masks-v2.zip')
        self.send_error(404)

    def api_response(self, response):
        if response.mime is None:
            return self.payload(response.body,response.status)
        return self.send(response.body,response.mime,response.status,response.filename)

    def api_post(self, path, query):
        if self.headers.get_content_type()!='application/json':
            return self.payload({'error':'unsupported_media_type','message':'遮罩 API 請使用 application/json。'},415)
        try:
            count=int(self.headers.get('Content-Length','0'))
            if not 0<count<=MAX_EDIT_BODY:
                return self.payload({'error':'invalid_size','message':'JSON 請求為空或超過大小限制。'},413)
            self.connection.settimeout(30)
            body=json.loads(read_exact(self.rfile,count))
        except (ValueError,OSError):
            return self.payload({'error':'invalid_request','message':'無法讀取 JSON 請求。'},422)
        return self.api_response(mask_api().request('POST',path,query,body))

    def test_get(self, name, action, query):
        try:
            if action is None:
                return self.payload(test_row(test_store.get(name)))
            if action=='edit':
                return self.payload(test_editor_state(test_store.get(name)))
            if action=='download':
                return self.send(test_store.download(name),'application/zip',download_name=name+'.zip')
            if action=='export':
                version=query.get('version',['predicted'])[0]
                split=query.get('split',['unassigned'])[0]
                data=test_store.export(name,version,split)
                return self.send(data,'application/zip',download_name=f'{name}-{version}-{split}.zip')
            member=query.get('member',[''])[0]
            data,mime=test_store.read(name,member)
            row=test_store.get(name)
            attachment=Path(member).name if member in row['originals'] else None
            return self.send(data,mime,download_name=attachment)
        except FileNotFoundError:
            return self.payload({'message':'找不到這筆測試或其檔案。'},404)
        except (ValueError,OSError) as exc:
            return self.payload({'message':str(exc)},400 if action=='export' else 422)

    def test_post(self, match):
        try:
            if self.headers.get_content_type()!='application/json':
                return self.payload({'message':'測試儲存資料須使用 JSON。'},415)
            count=int(self.headers.get('Content-Length','0'))
            if not 0<count<=MAX_EDIT_BODY:
                return self.payload({'message':'儲存資料大小超過上限或為空。'},413)
            self.connection.settimeout(30)
            body=json.loads(read_exact(self.rfile,count))
            if not isinstance(body,dict):
                raise ValueError('儲存資料格式不符。')
            if match is None:
                row=test_store.save(body.get('name'),test_draft(body.get('token')))
                return self.payload(test_row(row))
            name=unquote(match[1])
            action=body.get('action')
            if match[2]!='edit' or action not in ('save','reset'):
                return self.send_error(404)
            if type(body.get('revision')) is not int:
                raise ValueError('找不到這個編輯版本。請重新開啟檢體。')
            edited=body.get('masks') if action=='save' else dict.fromkeys(KEYS)
            if not isinstance(edited,dict) or set(edited).difference(KEYS):
                raise ValueError('請提供有效的遮罩圖層。')
            blobs={}
            for key,value in edited.items():
                if value is None:
                    blobs[key]=None
                elif isinstance(value,str):
                    blobs[key]=base64.b64decode(value,validate=True)
                else:
                    raise ValueError('遮罩須提供 PNG 資料。')
            return self.payload(test_editor_state(test_store.update_edited(name,blobs,body['revision'])))
        except (EditConflict,TestNameConflict) as exc:
            return self.payload({'message':str(exc)},409)
        except FileNotFoundError:
            return self.payload({'message':'找不到這筆測試。若尚未儲存，請重新執行預測。'},404)
        except (Base64Error,ValueError,OSError) as exc:
            return self.payload({'message':str(exc)},422)

    def editor_get(self, parts, query):
        case_id, action, layer = parts
        token=query.get('token',[None])[0]
        source=editor_draft(case_id,token)
        try:
            if action is None:
                return self.payload(mask_store.state(case_id,source,token))
            if action=='export' and not layer:
                version=query.get('version',['predicted'])[0]
                split=query.get('split',['unassigned'])[0]
                if version not in ('predicted','edited') or split not in SPLITS:
                    raise ValueError('請選擇有效的版本與資料夾。')
                return self.send(mask_store.export(case_id,version,split),'application/zip',
                                 download_name=f'mask-{case_id[:12]}-{version}-{split}.zip')
            if action=='image' and not layer:
                data=mask_store.content(case_id,'predicted','image',source)
                with Image.open(BytesIO(data)) as im:
                    mime=Image.MIME.get(im.format,'image/png')
                return self.send(data,mime)
            if action in ('predicted','edited') and layer:
                return self.send(mask_store.content(case_id,action,layer,source),'image/png')
            return self.send_error(404)
        except FileNotFoundError:
            return self.payload({'message':'找不到遮罩。若尚未儲存，請重新執行預測。'},404)
        except (ValueError,OSError) as exc:
            return self.payload({'message':str(exc)},422)

    def editor_post(self, path, query):
        try:
            if self.headers.get_content_type()!='application/json':
                return self.payload({'message':'編輯資料須使用 JSON。'},415)
            count=int(self.headers.get('Content-Length','0'))
            if not 0<count<=MAX_EDIT_BODY:
                return self.payload({'message':'編輯資料大小超過上限或為空。'},413)
            self.connection.settimeout(30)
            body=json.loads(read_exact(self.rfile,count))
            if not isinstance(body,dict):
                raise ValueError('編輯資料格式不符。')
            if path=='/mask-edits/import':
                source=import_editor(body.get('source'),body.get('viewId'))
                token=uuid4().hex
                remember_draft(token,source)
                return self.payload(dict(id=source.id,token=token))
            case_id, action, _ = editor_path.fullmatch(path).groups()
            token=query.get('token',[None])[0]
            source=editor_draft(case_id,token)
            if action is not None or body.get('action') not in ('save','reset'):
                return self.send_error(404)
            return self.payload(mask_store.mutate(case_id,body,source,reset=body['action']=='reset',token=token))
        except EditConflict as exc:
            return self.payload({'message':str(exc)},409)
        except FileNotFoundError:
            return self.payload({'message':'找不到指定檢體或未儲存預測已過期。'},404)
        except (ValueError,OSError,TimeoutError) as exc:
            return self.payload({'message':str(exc)},422)

    def detect_input(self):
        if self.headers.get_content_type() != 'application/octet-stream':
            return self.payload({'error':'unsupported_media_type','message':'請上傳 application/octet-stream。'},415)
        if not detect_slots.acquire(blocking=False):
            return self.payload({'error':'busy','message':'有其他圖種辨識正在執行，請稍後重試。'},429)
        try:
            count=int(self.headers.get('Content-Length','0'))
            if not 0<count<=MAX_UPLOAD:
                return self.payload({'error':'invalid_size','message':'單一檔案需小於 35 MB。'},413)
            self.connection.settimeout(30)
            return self.payload(describe_detection(BytesIO(read_exact(self.rfile,count)),ROUTES))
        except (BadZipFile,ValueError,OSError,ParseError,Image.DecompressionBombError) as error:
            return self.payload({'error':'invalid_file','message':str(error) or '無法讀取檔案。'},422)
        finally:
            detect_slots.release()

    def visible_features(self, query):
        if query:
            return self.payload({'error':'invalid_request','message':'可見特徵分割不接受查詢參數。'},422)
        if self.headers.get_content_type() != 'application/octet-stream':
            return self.payload({'error':'unsupported_media_type','message':'請上傳 application/octet-stream。'},415)
        lengths = self.headers.get_all('Content-Length', [])
        if len(lengths) != 1 or not re.fullmatch(r'[0-9]{1,18}', lengths[0]):
            return self.payload({'error':'length_required','message':'請指定單一有效的 Content-Length。'},411)
        count = int(lengths[0])
        if not 0 < count <= MAX_UPLOAD:
            return self.payload({'error':'invalid_size','message':'請上傳不超過 35 MiB 的非空檔案。'},413)
        if not feature_slots.acquire(blocking=False):
            return self.payload({'error':'busy','message':'可見特徵分割正在執行，請稍後重試。'},429)
        try:
            self.connection.settimeout(self.timeout)
            result = analyze_bytes(read_exact(self.rfile, count))
        except TimeoutError:
            return self.payload({'error':'upload_timeout','message':'讀取上傳檔案逾時。'},408)
        except (ValueError, OSError, Image.DecompressionBombError) as error:
            return self.payload({'error':'invalid_file','message':str(error) or '無法讀取檔案。'},422)
        finally:
            feature_slots.release()
        return self.payload(result)

    def do_POST(self):
        if not self.trusted():
            return self.send_error(403)
        request=urlsplit(self.path)
        if request.path==CONTROL_PATH+'shutdown':
            return self.app_control(shutdown=True)
        if self.server.stopping.is_set():
            return self.payload({'error':'stopping','message':'The managed app is shutting down.'},503)
        if self.headers.get('Transfer-Encoding'):
            return self.payload({'error':'length_required','message':'請使用固定長度的上傳資料。'},411)
        match=test_path.fullmatch(request.path)
        if match and match[2]=='export':
            return self.send_error(404)
        if match or request.path=='/test-results':
            return self.test_post(match)
        if request.path=='/mask-edits/import' or editor_path.fullmatch(request.path):
            return self.editor_post(request.path,parse_qs(request.query))
        if request.path==API_PREFIX+'/detect':
            return self.detect_input()
        if request.path==API_PREFIX+'/visible-features':
            return self.visible_features(request.query)
        api_analysis=request.path==API_PREFIX+'/analyze'
        if not api_analysis and request.path.startswith(API_PREFIX+'/'):
            return self.api_post(request.path,parse_qs(request.query))
        if request.path!='/analyze' and not api_analysis:
            return self.send_error(404)
        if api_analysis and self.headers.get_content_type()!='application/octet-stream':
            return self.payload({'error':'unsupported_media_type','message':'請上傳 application/octet-stream。'},415)
        if not slots.acquire(blocking=False):
            return self.payload({'error':'busy','message':'已有本機分析進行中，請稍後再試。'},429)
        try:
            query=parse_qs(request.query)
            route=query.get('kind',['auto'])[0]
            detection=None
            illumination=query.get('light',['unknown'])[0]
            red_profile=query.get('red',['official'])[0]
            if (route not in ROUTES and route!='auto') or illumination not in ILLUMINATIONS or red_profile not in AMES_RED_PROFILES:
                raise ValueError('請選擇有效圖種與照明。')
            count=int(self.headers.get('Content-Length','0'))
            maximum = 2*MAX_UPLOAD+8 if route=='photo_pair' else MAX_UPLOAD
            if api_analysis and not 0<count<=maximum:
                return self.payload({'error':'invalid_size','message':'單一檔案需小於 35 MB。'},413)
            display_name=query.get('name',['input'])[0][:200]
            testing=api_analysis or query.get('test',['0'])[0]=='1'
            self.connection.settimeout(30)
            with TemporaryDirectory(prefix='local-9mm-v2-') as location:
                local=Path(location)
                source=inputs(self.rfile,count,route,local)
                if route=='auto':
                    detection=describe_detection(Path(source[0]),ROUTES)
                    route=detection['kind']
                    if route is None:
                        return self.payload({'error':'type_uncertain','message':detection['reason'],'detection':detection},422)
                hashes=[]
                for name in source[::2]:
                    with open(name,'rb') as f:
                        hashes.append(file_digest(f,'sha256').hexdigest())
                editor_id=source_id('analyze',route,illumination,red_profile,*hashes)
                out=local/'run'
                cmd=[sys.executable,str(ROOT/'analyze_v2.py'),*source,'--mode',route,'--output',str(out),
                     '--illumination',illumination,'--ames-red',red_profile]
                result=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
                if result.returncode:
                    print(result.stderr,flush=True)
                    if result.returncode==2:
                        message=result.stderr.strip().splitlines()[-1]
                        raise ValueError(message.removeprefix('輸入錯誤：'))
                    raise RuntimeError('分析程式暫時無法完成。詳細訊息已記錄到啟動視窗。')
                packet,archive=collect(out)
                if testing:
                    originals=[(display_name,Path(source[0]).read_bytes())]
                    if route=='photo_pair':
                        partner_name=query.get('partnerName',['ring-photo'])[0][:200]
                        originals.append((partner_name,Path(source[2]).read_bytes()))
            if len(archive)>RESULT_LIMIT:
                raise ValueError('分析結果壓縮檔超過本機瀏覽器下載上限。')
            token=uuid4().hex
            with results_lock:
                results[token]=archive
                while len(results)>12 or sum(map(len,results.values()))>RESULT_LIMIT:
                    results.popitem(last=False)
            packet['download']='/download/'+token
            method=packet['primaryMethod']
            packet['kind']=route
            if detection:
                packet['detection']=detection
            anchor=packet['dragDirectionAnchor']
            reference=packet['dragDirectionReference']
            remember_draft(token, Source.analysis(editor_id,display_name,packet['dimensions'],archive,method,packet['route'],
                                                  direction_anchor=anchor,direction_reference=reference))
            packet['editor']=dict(id=editor_id,token=token)
            if testing:
                remember_test(token,TestDraft(archive,method,tuple(originals),packet['route'],
                                             illumination,editor_id,draft_id=token,direction_anchor=anchor,
                                             direction_reference=reference))
                packet['testDraft']=token
            if api_analysis:
                return self.payload(mask_api().analyzed(packet,display_name))
            self.payload(packet)
        except (subprocess.TimeoutExpired,TimeoutError):
            self.payload({'error':'analysis_timeout','message':'處理超時。請確認本機 Chrome 可啟動後再試。'},
                         504 if api_analysis else 422)
        except RuntimeError as error:
            self.payload({'error':'analysis_failed','message':str(error)},500 if api_analysis else 422)
        except (BadZipFile,ValueError,OSError,ParseError,Image.DecompressionBombError) as error:
            self.payload({'error':'invalid_request','message':str(error)},422)
        finally:
            slots.release()


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--port',type=int,default=8766)
    cli.add_argument('--ready-file',type=Path)
    cli.add_argument('--mask-store',type=Path)
    cli.add_argument('--test-store',type=Path)
    cli.add_argument('--agent-control-file',type=Path)
    args=cli.parse_args()
    agent_token = None
    if args.agent_control_file is not None:
        try:
            agent_token = args.agent_control_file.read_text(encoding='ascii').strip()
        except (OSError,UnicodeError):
            cli.error('Unable to read the managed app control token.')
        if not CONTROL_SECRET.fullmatch(agent_token):
            cli.error('The managed app control token is invalid.')
    global mask_store,test_store
    if args.test_store:
        test_store=TestResultStore(args.test_store,COLORS)
    if args.mask_store:
        mask_store=MaskStore(args.mask_store)
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.agent_token = agent_token
        server.stopping = Event()
        server.control_lock = Lock()
        server.daemon_threads = agent_token is None
        url=f'http://127.0.0.1:{server.server_port}'
        if args.ready_file:
            staging=args.ready_file.with_suffix('.tmp')
            staging.write_text(url+'\n')
            os.replace(staging,args.ready_file)
        print(url,flush=True)
        server.serve_forever()


if __name__=='__main__':
    main()
