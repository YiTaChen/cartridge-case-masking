"""Determine fusion weights on development groups and score on exact native grids."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

if __package__:
    from .fusion import METHODS,score,fuse
else:
    from fusion import METHODS,score,fuse

KEYS = ('red','cyan','green','drag','purple')


def branch(row):
    if row['domain']=='synthetic':
        return row.get('mode','synthetic_single')
    return row['domain']


def read_binary(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('L')) >= 128


def regrid(mask, shape):
    h,w = shape
    if mask.shape == shape:
        return mask
    yy = np.minimum(mask.shape[0]-1, np.floor((np.arange(h)+.5)*mask.shape[0]/h).astype('int32'))
    xx = np.minimum(mask.shape[1]-1, np.floor((np.arange(w)+.5)*mask.shape[1]/w).astype('int32'))
    return mask[np.ix_(yy,xx)]


def pair(row,key,predictions,receipt):
    shape = (row['height'],row['width'])
    special = read_binary(row['masks'][key]) if key in row['masks'] else np.zeros(shape,bool)
    legacy = None
    legacy_status = 'unassessed' if key == 'purple' else 'unavailable'
    reply = receipt['cases'][row['id']]
    if key != 'purple' and not reply.get('error'):
        pack = predictions / row['id'] / (key+'.png')
        legacy = regrid(read_binary(pack),shape)
        if row.get('validity_mask'):
            legacy = legacy & read_binary(row['validity_mask'])
        legacy_status = reply['layers'][key]['status']
    assert special.shape == shape
    return special,legacy,legacy_status


def save_mask(path,mask):
    Image.fromarray(mask.astype('uint8')*255).save(path)


def fit(rows,preds,receipt):
    choices = {}
    dev = defaultdict(list)
    for row in rows:
        if row['split'] != 'dev':
            continue
        for key, ref in row['refs'].items():
            if key == 'purple':
                continue
            dev[row['domain'],branch(row),key,row['source'],ref['kind']].append((row,key,ref))
    for scope, subset in dev.items():
        bytype = defaultdict(list)
        positive_groups = set()
        n_pos = set()
        for row,key,ref in subset:
            a,b,_ = pair(row,key,preds,receipt)
            truth = read_binary(ref['path'])
            if ref['presence'] == 'positive':
                positive_groups.add(row['group'])
                n_pos.add(row['specimen'])
                assert truth.any()
            else:
                assert not truth.any()
            for mode in METHODS:
                result = fuse(a,b,key,mode,row['statuses'].get(key),row.get('confidence',{}).get(key))
                s = score(result.mask,truth)
                bytype[mode].append((row['specimen'], s['dice'] if ref['presence']=='positive' else 1-float(result.mask.any())))
        values = {mode:item_average(results) for mode,results in bytype.items()}
        allowed = len(positive_groups)>=2 and len(n_pos)>=6
        candidate = max(METHODS,key=values.get) if allowed else 'edge_consensus'
        if allowed and values[candidate] - values['source_only'] < .0075:
            candidate = 'source_only'
        choices['|'.join(scope)] = {'method':candidate,'development_n':len(n_pos),'group_n':len(positive_groups),
                                    'positive_or_empty_balanced_per_item':values,
                                    'decision': 'development-locked' if allowed else 'limited-development-default'}
    return choices


def item_average(pairs):
    units = defaultdict(list)
    for specimen,value in pairs:
        units[specimen].append(value)
    return float(mean(mean(values) for values in units.values()))


def add_metric(row, current, kind, true):
    current.update(score(kind,true))
    current['referenceKind'] = row['kind']
    current['presence'] = row['presence']
    if row['presence'] == 'negative':
        current['dice'] = None
        current['iou'] = None
        assert not true.any()
    elif not true.any():
        raise ValueError('Positive reference is empty')


def summary(records):
    groupings = defaultdict(list)
    for row in records:
        if row['split'] in ('test','diagnostic') and row['referenceKind']:
            scope = tuple(row[k] for k in ('domain','branch','layer','referenceKind','split','method'))
            groupings[scope].append(row)
    report = []
    for scope, group in sorted(groupings.items()):
        domain, arm, layer, kind, split, method = scope
        valid_pos = [r for r in group if r['presence']=='positive' and r['dice'] is not None]
        valid_neg = [r for r in group if r['presence']=='negative' and r['predicted'] is not None]
        positives = len({r['specimen'] for r in group if r['presence']=='positive'})
        negatives = len({r['specimen'] for r in group if r['presence']=='negative'})
        result = {'domain':domain,'branch':arm,'layer':layer,'referenceKind':kind,'split':split,'method':method,
                  'positiveSpecimens':positives,'negativeSpecimens':negatives,
                  'nPosScored':len({r['specimen'] for r in valid_pos}),'nNegScored':len({r['specimen'] for r in valid_neg}),
                  'positiveViews':len(valid_pos),'negativeViews':len(valid_neg),
                  'meanDice':item_average((r['specimen'],r['dice']) for r in valid_pos) if valid_pos else None,
                  'meanIoU':item_average((r['specimen'],r['iou']) for r in valid_pos) if valid_pos else None,
                  'negativeFlagRate':item_average((r['specimen'],float(r['predicted']>0)) for r in valid_neg) if valid_neg else None}
        report.append(result)
    return report


def evaluate(root,frozen=None, combined=None, receipt=None):
    rows = json.loads((root/'manifest.json').read_text()) if combined is None else combined
    receipt = json.loads((root/'receipt.json').read_text()) if receipt is None else receipt
    assert {r['id']:r['gray_sha256'] for r in rows} == {k:r['gray_sha256'] for k,r in receipt['cases'].items()}
    preds = root/'predictions'
    chosen = fit(rows,preds,receipt) if frozen is None else frozen
    (root/'fusion-frozen.json').write_text(json.dumps(chosen,indent=2))
    indexed = []
    save_root = root/'blends'
    save_root.mkdir(exist_ok=True)
    # A new image has source provenance but no reference. Only use an unambiguous development context.
    use_context = defaultdict(list)
    for scope, policy in chosen.items():
        domain, arm, layer, source, _ = scope.split('|',4)
        use_context[domain,arm,layer,source].append(policy)
    for row in rows:
        folder = save_root/row['id']
        folder.mkdir(exist_ok=True)
        for key in KEYS:
            special,legacy,legacy_status = pair(row,key,preds,receipt)
            ref = row['refs'].get(key)
            native_status = row['statuses'].get(key)
            confidence = row.get('confidence',{}).get(key)
            matched = use_context[row['domain'],branch(row),key,row['source']]
            selected = matched[0]['method'] if len(matched)==1 else 'edge_consensus'
            result = fuse(special,legacy,key,selected,native_status,confidence)
            path = folder/(key+'.png')
            save_mask(path,result.mask)
            true = read_binary(ref['path']) if ref else None
            for method,data,status in [('specialized',special,native_status),('gray',legacy,legacy_status),('fusion',result.mask,result.decision)]:
                item = {k:row[k] for k in ('id','specimen','domain','group','split','source','display_sha256','original_sha256','gray_sha256')}
                item.update(layer=key,branch=branch(row),method=method,status=status,predicted=int(data.sum()) if data is not None else None,
                            referenceKind=ref['kind'] if ref else None,presence=ref['presence'] if ref else 'unknown',
                            agreement=result.agreement,fusionRule=selected,fusionPath=str(path) if method=='fusion' else None,
                            dice=None,iou=None,tp=None,fp=None,fn=None,reference=None)
                if true is not None and data is not None:
                    add_metric(ref,item,data,true)
                indexed.append(item)
    payload = {'summary':summary(indexed),'records':indexed,'fusion':chosen,
               'assignment':'Combines registered masks on same pixel grid, choices frozen on development only.',
               'browser':{k:v for k,v in receipt.items() if k!='cases'}}
    (root/'evaluation.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    print("Cases",len(rows),"individual comparisons",len(indexed),"summary rows",len(payload['summary']))
    return payload


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    opts = parser.parse_args()
    evaluate(opts.root.resolve())
