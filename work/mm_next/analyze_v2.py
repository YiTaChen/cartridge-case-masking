"""Route an input to the selected local model and save coordinate-aligned comparisons."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OLD = WORK / 'multimodal'
sys.path.insert(0, str(WORK))

from multimodal.baseline.prepare import prepare, sha
from multimodal.contract import evaluate as report
from mm_next.app.inputs import inspect_x3p, raster, six_views, verify_size
from mm_next.app.quality import green_coverage
from mm_next.app.fine_review import constrain, explain_photo

ROUTES = {
    'height': ('height', '原生 X3P · 通用高度'),
    'ames_height': ('height', 'Ames 樣式 X3P · 分析環帶'),
    'relief_gray': ('relief', '一般灰階浮雕'),
    'ames_relief': ('relief', 'Ames 樣式灰階浮雕 · 分析環帶'),
    'height_palette': ('relief', '高度偽彩顯示圖'),
    'assignment_gray': ('relief', '作業灰階圖 · 既有灰階模型'),
    'photo': ('photo', '單張反射顯微照片'),
    'photo_pair': ('photo', '同枚環光／側光照片 · 側光格網'),
    'synthetic_single': ('synthetic', '受控仿真 · 單張'),
    'synthetic_single_low_fp': ('synthetic', '仿真單張 · 低誤報藍色（試驗）'),
    'synthetic_multilight': ('synthetic', '受控仿真 · 六光合成'),
}
DEFAULT_ROUTES = {'height':'height', 'relief':'relief_gray', 'photo':'photo', 'synthetic':'synthetic_single'}
FIELDS = ('cyan','drag','green')
UNKNOWN = {'unassessed','independent_identity_unvalidated','unavailable','unsupported','not_supported'}


def photo_models():
    package = str(HERE / 'photo')
    if package not in sys.path:
        sys.path.insert(0, package)
    from photo_cyan import predict, predict_paired
    return predict, predict_paired


def classify_layers(masks, statuses, scopes, label, keys=report.KEYS):
    for key in keys:
        if masks.get(key) is not None and np.any(masks[key]):
            scopes[key] = label
        elif statuses.get(key) not in ('unassessed', 'unsupported'):
            scopes[key] = '無足夠候選 · 待複核'


def promote_ames(domain, data, valid, masks, statuses, confidence, scopes, red_profile):
    from mm_next.ames.orientation import predict_height, predict_relief

    field = data[0] if domain == 'height' else data
    details = {'fineReleased': [], 'amesRedProfile': red_profile}
    if red_profile == 'local':
        from mm_next.red_local.model import predict as predict_local_red
        red_input = field if domain == 'height' else np.asarray(Image.fromarray(field).convert('L'))
        result = predict_local_red(red_input,domain,valid)
        confidence['red'] = None
        scopes['red'] = 'Ames 局部槍機端面紅 · 研究候選 · 保留驗證 1 枚'
        details['researchRed'] = dict(heldPositiveSpecimens=1, threshold=result['threshold'], sigma=result['sigma'],
            scope='同枚 JPEG 人工局部紅的已審查案例；粗環帶為另一個定義。')
    else:
        result = predict_height(field,valid,data[1]) if domain == 'height' else predict_relief(field)
        confidence['red'] = result['confidence']
        scopes['red'] = 'Ames 端面分析環帶 ROI'
        details['annularROI'] = result['diagnostics']
    masks['red'] = result['red']
    statuses['red'] = result['status']
    release = HERE / 'paired' / 'release.json'
    if release.is_file():
        policy = json.loads(release.read_text())
        enabled = policy.get(domain, [])
        if not isinstance(enabled, list) or any(key not in FIELDS for key in enabled):
            raise ValueError('Ames 局部模型釋出版設定格式錯誤。')
        if enabled:
            from mm_next.paired.orientation import predict as precise
            answer = precise(field, domain=domain, valid=valid)
            for key in enabled:
                mask = answer.get(key)
                if mask is None:
                    continue
                masks[key] = mask
                statuses[key] = 'candidate' if np.any(mask) else 'review'
                confidence[key] = None
                scopes[key] = 'Ames 局部痕跡候選 · 新版'
                details['fineReleased'].append(key)
    details['greenAngularCoverage'] = green_coverage(masks.get('cyan'),masks.get('green'),valid)
    return details


def run_algorithm(path, route, illumination, partner=None, red_profile='official', retained_single=None):
    domain, title = ROUTES[route]
    scopes = dict.fromkeys(report.KEYS, '未評估')
    if domain == 'height':
        from multimodal.height.x3p_io import read_x3p, height_gray
        from multimodal.height.segment import predict
        inspect_x3p(path)
        grid, valid, meta = read_x3p(path)
        result = predict(grid, valid, meta['xy_spacing_metadata'])
        statuses, confidence = result['statuses'], result['confidence']
        masks = {key: result[key] for key in report.KEYS}
        gray, bounds = height_gray(grid, valid)
        classify_layers(masks, statuses, scopes, '通用高度局部候選', ('cyan', 'green', 'drag'))
        scopes['red'] = '通用高度端面環帶候選'
        diag = dict(result['diagnostics'], height=meta, range=bounds)
        if route == 'ames_height':
            diag.update(promote_ames(domain, (grid, meta['xy_spacing_metadata']), valid,
                                     masks, statuses, confidence, scopes, red_profile))
            constrain(route, gray, valid, masks, statuses, confidence, scopes, diag)
            diag['greenAngularCoverage'] = green_coverage(masks.get('cyan'), masks.get('green'), valid)
        return Image.fromarray(gray), masks, statuses, confidence, scopes, diag, valid

    if route == 'synthetic_multilight':
        photos, metadata = six_views(path)
        source = photos[metadata['display_index']]
        views = [np.asarray(photo) for photo in photos]
    else:
        source = raster(path)
        metadata, views = None, None
    pixels = np.asarray(source)
    validity = None
    if route == 'assignment_gray':
        return (source, dict.fromkeys(report.KEYS), dict.fromkeys(report.KEYS,'unassessed'),
                dict.fromkeys(report.KEYS), dict.fromkeys(report.KEYS,'作業灰階模型'),
                {'mode':route,'grayOnly':True}, None)
    if domain == 'photo':
        predict, predict_pair = photo_models()
        gray = np.asarray(source.convert('L'))
        packet = predict(gray, 'side' if route=='photo_pair' else illumination)
        layers = packet['layers']
        masks = {key:item.mask for key,item in layers.items()}
        statuses = {key:item.status for key,item in layers.items()}
        confidence = {key:item.confidence for key,item in layers.items()}
        diag = dict(packet['diagnostics'], perLayer={key:item.reason for key,item in layers.items()})
        scopes['red'] = '反射照片端面粗 ROI'
        scopes['cyan'] = '反射照片擊針區粗 ROI'
        classify_layers(masks, statuses, scopes, '反射照片局部候選 · 待複核', ('green', 'drag'))
        if route == 'photo_pair':
            ring = np.asarray(raster(partner).convert('L'))
            from photo_robust import pair_masks
            paired = pair_masks(packet, predict_pair(ring, gray))
            diag['pairRegistration'] = paired['diagnostics']
            if paired['diagnostics'].get('pair_used'):
                for key in ('red','cyan'):
                    masks[key] = paired[key]
                    statuses[key] = 'candidate' if np.any(masks[key]) else 'review'
                    confidence[key] = None
                    scopes[key] += ' · 同枚配準'
        from mm_next.app.region_boundaries import refine_partition
        inner, outer, change = refine_partition(gray, masks.get('cyan'), masks.get('red'))
        if change:
            masks.update(cyan=inner, red=outer)
            diag['boundaryRefinement'] = change
            for key in ('cyan', 'red'):
                confidence[key] = None
                scopes[key] += ' · 依灰階調整共用邊界'
                diag['perLayer'][key] = scopes[key]
        explain_photo('side' if route=='photo_pair' else illumination, masks, statuses, scopes, diag)
        return source, masks, statuses, confidence, scopes, diag, validity

    frame = None
    if domain == 'synthetic' or route in ('ames_relief', 'relief_gray'):
        from mm_next.app.rotation_frame import find_frame
        frame = find_frame(source, tight_round=route == 'relief_gray')
        if frame is not None:
            pixels = frame.working(pixels)

    if domain == 'synthetic':
        from mm_next.synthetic.orientation import turned_lighting
        from mm_next.synthetic.surface_net import predict_selected
        trial = route == 'synthetic_single_low_fp'
        model_mode = 'synthetic_single' if trial else route
        analysis_light, analysis_views = metadata, views
        if frame is not None and views is not None:
            analysis_light = turned_lighting(metadata, frame.angle)
            analysis_views = [frame.working(view) for view in views]
        packet = predict_selected(pixels, model_mode, metadata=analysis_light, views=analysis_views,
                                  include_trial=trial)
        masks, statuses = packet['masks'], packet['status']
        confidence = packet.get('confidence', {})
        diag = dict(packet['diagnostics'], lighting=metadata)
        scopes = dict.fromkeys(report.KEYS, '受控仿真遮罩 · 未代表實拍')
        if trial:
            if retained_single is not None:
                retained_single['mask'] = masks['drag'] if frame is None else frame.restore(masks['drag'])
            masks['drag'] = packet['trial']
            statuses['drag'] = 'research_candidate' if masks['drag'].any() else 'review'
            scopes['drag'] = '單張仿真 · 低誤報藍色試驗'
            diag['singleBlueTrial'] = json.loads((HERE/'synthetic'/'single_local'/'app_trial.json').read_text())
            diag['singleBlueTrial']['prediction'] = packet['trial_diagnostics']
        for key in diag.get('deployed_dense_layers', []):
            if key in scopes:
                scopes[key] = '受控仿真遮罩 · 新版六光密集模型'
    else:
        from multimodal.relief.relief import predict
        result = None
        if route == 'relief_gray':
            from mm_next.app.assignment_relief import predict as analyze_textured_relief
            result = analyze_textured_relief(pixels)
        if result is not None:
            masks = result['masks']
            statuses = {key:'candidate' if mask is not None and mask.any() else 'review'
                        for key,mask in masks.items()}
            confidence = {}
            diag = dict(result['diagnostics'])
            marker = result.get('dragDirection')
            if marker is not None:
                origin = marker['origin']
                radius = marker['circleRadius']
                if frame is not None:
                    point = np.asarray(origin[::-1])*frame.shape-.5
                    point = (frame.matrix @ point + frame.offset + .5)/frame.source_shape
                    origin = point[::-1].tolist()
                    radius *= np.sqrt(abs(np.linalg.det(frame.matrix)))*min(frame.shape)/min(frame.source_shape)
                diag.update(dragDirectionAnchor='purple',
                            dragDirectionReference={'origin':origin,'circleRadius':radius})
            scopes.update(red='紋理與邊緣支持的端面區域', cyan='作業示例中的淺藍延伸區',
                          drag='沿凹區延伸的拖痕候選', green='孔緣外觀候選 · 待複核',
                          purple='作業示例中的中央凹區外觀 · 剪切成因待複核')
            statuses['green'] = statuses['purple'] = 'review'
        else:
            packet = None
            if route == 'height_palette':
                from mm_next.app.relative_palette import predict as recover_relative_height
                packet = recover_relative_height(pixels)
                if packet is not None:
                    validity = packet['validity']
            if packet is None:
                packet = predict(pixels, mode=route)
            masks, statuses = packet['masks'], packet['status']
            confidence = packet.get('confidence', {})
            diag = dict(packet['diagnostics'])
            if diag.get('method') == 'verified_relative_height_palette':
                classify_layers(masks, statuses, scopes, '已知色階的相對高度候選')
                scopes['red'] = '已知色階的端面分析環帶候選'
            else:
                classify_layers(masks, statuses, scopes, '既有浮雕局部候選')
        if route == 'ames_relief':
            diag.update(promote_ames(domain, pixels, validity, masks, statuses, confidence, scopes, red_profile))
            constrain(route, pixels, None, masks, statuses, confidence, scopes, diag)
        if result is None and route in ('ames_relief', 'relief_gray'):
            from mm_next.app.relief_upload import review_upload

            gray = np.asarray(Image.fromarray(pixels).convert('L'), dtype=np.float32) / 255
            review_upload(route, gray,
                          masks, statuses, confidence, scopes, diag, review_annulus=red_profile == 'official')
        if route == 'relief_gray' and result is None:
            from mm_next.app.relief_profile import apply as refine_relief_core
            from mm_next.app.relief_support import apply as exclude_missing_surface
            refine_relief_core(pixels, masks, statuses, confidence, scopes, diag)
            exclude_missing_surface(pixels, masks, statuses, confidence, scopes, diag)
        if route == 'ames_relief':
            diag['greenAngularCoverage'] = green_coverage(masks.get('cyan'), masks.get('green'), validity)
    if frame is not None:
        masks = {key:frame.restore(mask) for key, mask in masks.items()}
        diag['rotationFrame'] = {'workingSize':list(frame.shape[::-1]),'sourceSize':list(source.size)}
    if route == 'ames_relief':
        from mm_next.app.relief_local import apply as refine_local_layers
        refine_local_layers(source, frame, masks, statuses, confidence, scopes, diag)
        diag['greenAngularCoverage'] = green_coverage(masks.get('cyan'), masks.get('green'), validity)
    return source, masks, statuses, confidence, scopes, diag, validity


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(repr(value))


def make_case(path, out, route, illumination='unknown', partner=None, red_profile='official'):
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError('已有輸出的資料夾不會被覆寫。')
    if route=='photo_pair' and (partner is None or partner == path):
        raise ValueError('照片組需要同枚且不同的環光與側光檔案。')
    if partner is not None and route!='photo_pair':
        raise ValueError('環光配對檔只適用於同枚照片組。')
    if red_profile not in ('official','local') or (red_profile=='local' and route not in ('ames_height','ames_relief')):
        raise ValueError('局部紅色研究定義只適用於 Ames 高度或浮雕路徑。')
    sources = [path] + ([partner] if partner else [])
    for asset in sources:
        verify_size(asset)
    digests={asset:sha(asset) for asset in sources}
    if partner is not None and digests[path] == digests[partner]:
        raise ValueError('環光與側光輸入是同一份檔案。')
    retained_single = {} if route=='synthetic_single_low_fp' else None
    image,masks,statuses,confidence,scopes,diagnostics,valid = run_algorithm(
        path,route,illumination,partner,red_profile,retained_single=retained_single)
    if any(sha(asset)!=digest for asset,digest in digests.items()):
        raise ValueError('分析期間輸入原檔變更。')
    domain,title = ROUTES[route]
    if red_profile == 'local':
        title = title.replace('分析環帶','局部紅研究')
    export = out/'specialized'
    export.mkdir(parents=True)
    display = out/'display.png'
    image.save(display)
    files={}
    shape=(image.height,image.width)
    for key in report.KEYS:
        mask=masks.get(key)
        if mask is None:
            continue
        mask=np.asarray(mask,dtype=bool)
        if mask.shape!=shape:
            raise ValueError(f'{key} 遮罩與來源網格不一致。')
        if not np.any(mask) and statuses[key] in UNKNOWN:
            continue
        file=export/f'{key}.png'
        report.save_mask(file,mask)
        files[key]=str(file)
    validity=None
    if valid is not None and not valid.all():
        validity=out/'valid.png'
        report.save_mask(validity,valid)
    data={'id':'user-sample','specimen':path.stem,'domain':domain,'mode':route,'group':'local-upload',
          'split':'diagnostic','source':'使用者自備原圖','routeLabel':title,
          'display':str(display),'original':str(path),'input_dimensions':[image.width,image.height],
          'baseline_conversion':'有效高度 p1 到 p99 映射為灰階' if domain=='height' else 'Pillow Rec.601 luminance',
          'masks':files,'statuses':statuses,'confidence':confidence,'layerScopes':scopes,
          'validity_mask':str(validity) if validity and route != 'height_palette' else None}
    if validity and route == 'height_palette':
        data['relative_height_support'] = str(validity)
    if retained_single is not None:
        prior = out/'primary-specialized'/'drag.png'
        prior.parent.mkdir()
        report.save_mask(prior,np.asarray(retained_single['mask'],dtype=bool))
    diagnostics.update(route=route, routeLabel=title, layerScopes=scopes, inputDigests={a.name:val for a,val in digests.items()},
                       dimensions=data['input_dimensions'])
    (out/'diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2,default=scalar)+'\n')
    manifest=out/'case.json'
    manifest.write_text(json.dumps([data],ensure_ascii=False,indent=2,default=scalar)+'\n')
    return manifest


def export_aligned(run, output, payload):
    case = json.loads((run/'manifest.json').read_text())[0]
    shape=(case['height'],case['width'])
    valid=report.read_binary(case['validity_mask']) if case.get('validity_mask') else None
    gray_out=output/'gray'
    gray_out.mkdir()
    for record in payload['records']:
        key, method=record['layer'],record['method']
        if method=='gray' and record['predicted'] is not None:
            mask=report.regrid(report.read_binary(run/'predictions'/'user-sample'/f'{key}.png'),shape)
            if valid is not None:
                mask &= valid
            report.save_mask(gray_out/f'{key}.png',mask)
        if method!='gray' and key not in case['masks'] and case['statuses'][key] in UNKNOWN:
            record['predicted'] = None
            if method=='fusion' and record.get('fusionPath'):
                Path(record['fusionPath']).unlink()
                record['fusionPath'] = None
    (run/'evaluation.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--domain', choices=tuple(DEFAULT_ROUTES))
    cli.add_argument('--mode', choices=tuple(ROUTES))
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--illumination', choices=('unknown','ring','side'),default='unknown')
    cli.add_argument('--partner', type=Path, help='ring-light photograph; input file is the side-light photograph')
    cli.add_argument('--ames-red', choices=('official','local'), default='official',
                     help='Ames red layer definition; local is a separately scored research candidate')
    cli.add_argument('--native-only',action='store_true')
    args=cli.parse_args()
    if args.domain is None and args.mode is None:
        cli.error('Specify --domain or --mode')
    route=args.mode or DEFAULT_ROUTES[args.domain]
    if args.domain is not None and ROUTES[route][0] != args.domain:
        cli.error('Selected domain and mode do not agree')
    output=args.output.resolve()
    try:
        manifest=make_case(args.input.resolve(),output,route,args.illumination,
                           args.partner.resolve() if args.partner else None,args.ames_red)
    except (ValueError, OSError, BadZipFile, ParseError) as error:
        cli.exit(2, f'輸入錯誤：{error}\n')
    if not args.native_only:
        run=output/'replay'
        prepare([manifest],run)
        subprocess.run([sys.executable,str(OLD/'baseline/run.py'),str(run),'--shards','1'],check=True)
        if route == 'assignment_gray':
            from mm_next.app.assignment_cyan_frame import recover_rotated_layers
            frame_result = recover_rotated_layers(manifest, run)
            from mm_next.app.assignment_fine import rewrite_replay
            details = output / 'diagnostics.json'
            payload = json.loads(details.read_text())
            if frame_result is not None:
                payload['expandedMatteLayers'] = frame_result
                payload['expandedMatteCyan'] = dict(frame_result, applied='cyan' in frame_result.get('restoredLayers', {}))
            payload['assignmentFineMarks'] = rewrite_replay(manifest, run)
            details.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
        gray_fusion=json.loads((OLD/'calibrated_fusion.json').read_text())
        if route == 'synthetic_single_low_fp':
            row = json.loads((run/'manifest.json').read_text())[0]
            # Match the previous single-image fusion policy with the selected specialized mask.
            evaluated = report.evaluate(run,frozen=gray_fusion,combined=[dict(row,mode='synthetic_single')])
            for record in evaluated['records']:
                record['branch'] = route
        else:
            evaluated = report.evaluate(run,frozen=gray_fusion)
        export_aligned(run,output,evaluated)
    print(output)


if __name__=='__main__':
    main()
