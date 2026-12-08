"""Native-grid fine-mark segmentation for assignment grayscale uploads."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from PIL import Image
from multimodal.contract.evaluate import read_binary, regrid, save_mask
from . import blue, green

HERE = Path(__file__).resolve().parent

@lru_cache(maxsize=1)
def config():
    return json.loads((HERE / 'model.json').read_text(encoding='utf-8'))

def predict_blue(image, cyan, previous):
    return blue.predictor(HERE / 'blue.pt', image, cyan, previous)


def predict_layers(image, cyan, previous):
    """All inputs and outputs share the original pixel grid, including rectangular crops."""
    expected = (image.height, image.width)
    if cyan.shape != expected or any(previous[key].shape != expected for key in ('drag','green')):
        raise ValueError('Fine masks and grayscale input must have identical geometry')
    if min(expected) < 4:
        return {k: previous[k].copy() for k in ('drag','green')}
    return {'drag': predict_blue(image, cyan, previous['drag']),
            'green': green.predict(np.asarray(image), cyan, previous['green'], model_path=HERE/'green.npz')}

def rewrite_replay(manifest, replay):
    record = json.loads(manifest.read_text())[0]
    with Image.open(record['display']) as im:
        image = im.convert('L')
    shape = image.size[::-1]
    receipt_path = replay/'receipt.json'
    receipt = json.loads(receipt_path.read_text())
    reply = receipt['cases'][record['id']]
    if reply.get('error'):
        return None
    folder = replay/'predictions'/record['id']
    def native(key):
        return regrid(read_binary(folder/f'{key}.png'),shape)
    previous = {key:native(key) for key in ('drag','green')}
    estimates = predict_layers(image, native('cyan'), previous)
    sizes = {}
    for key, mask in estimates.items():
        destination = folder/f'{key}.png'
        stage = folder/f'{key}-updated.png'
        save_mask(stage,mask)
        stage.replace(destination)
        sizes[key] = int(mask.sum())
        reply['layers'][key].update(count=sizes[key],nativeSize=list(image.size),size=None,
                                    status=('provisional' if key=='green' else 'predicted') if sizes[key] else 'empty')
    receipt_path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    return {'version':config()['version'], 'nativeSize':list(image.size),'pixels':sizes}
