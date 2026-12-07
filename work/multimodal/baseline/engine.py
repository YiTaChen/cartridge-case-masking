"""Read the existing checked gray runtime without altering its model or assets."""
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
OUTPUT = WORK.parent / 'outputs'


def released():
    original = OUTPUT / '9mm_灰階模型試驗比較.html'
    current = WORK / 'green_texture' / 'processor.js'
    red_recovery = HERE / 'assignment-red.js'
    orientation = (HERE / 'assignment-orientation.js').read_bytes()
    browser = WORK / 'physical_review' / 'browser'
    baseline_html = original.read_bytes()
    data, old_inference, app = re.findall(br'<script>(.*?)</script>', baseline_html, flags=re.S)
    begin = b'window.PILOT_DATA='
    marker = b';window.V8_DRAG_MODELS='
    assert data.startswith(begin) and data.endswith(b';')
    packed, drag = data[len(begin):-1].split(marker, 1)
    slim = {key: value for key,value in json.loads(packed).items() if key in ('model','classes')}
    engine = begin + json.dumps(slim,separators=(',',':')).encode() + marker + drag + b';\n' + old_inference
    config, model_folder = re.search(
        br'window.grayUpliftManifest = (\{.*?\});window.grayUpliftFolder = (.*?);',app,re.S
    ).groups()
    model_folder = json.loads(model_folder)
    sources = WORK / 'gray_uplift' / 'web'
    engine += b'\n' + (sources/'gray-preprocess.js').read_bytes() + b'\n' + (sources/'gray-runtime.js').read_bytes()
    engine += b'\nwindow.grayUpliftManifest='+config+b';window.grayUpliftFolder="/assets";'
    engine += b'\n'+(browser/'bridge.js').read_bytes()+b'\n'+current.read_bytes()
    engine += b'\n'+red_recovery.read_bytes()+b'\n'+orientation
    digests = {'gray_app_sha256':hashlib.sha256(baseline_html).hexdigest(),
               'published_processor_sha256':hashlib.sha256(current.read_bytes()).hexdigest(),
               'assignment_red_sha256':hashlib.sha256(red_recovery.read_bytes()).hexdigest(),
               'assignment_orientation_sha256':hashlib.sha256(orientation).hexdigest(),
               'model_config_sha256':hashlib.sha256(config).hexdigest()}
    return engine, OUTPUT/model_folder, digests
