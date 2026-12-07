"""Detect the input family from file contents without running mask inference."""

from __future__ import annotations

from pathlib import PurePosixPath
from zipfile import ZipFile, is_zipfile

from PIL import UnidentifiedImageError

from mm_next.app.inputs import inspect_x3p, raster, six_views


def classify(source):
    if is_zipfile(source):
        if hasattr(source,'seek'):
            source.seek(0)
        with ZipFile(source) as z:
            names = z.namelist()
        native = 'main.xml' in names
        multiple = any(PurePosixPath(name).name=='lighting.json' for name in names)
        if native and multiple:
            raise ValueError('壓縮檔同時含高度格網和六光設定，請分開上傳。')
        if native:
            if hasattr(source,'seek'):
                source.seek(0)
            meta = inspect_x3p(source)
            manufacturer = meta['manufacturer'].strip().casefold()
            model = meta['model'].strip().casefold()
            ames = ((manufacturer.startswith('cadre') and model.startswith('topmatch'))
                    or (manufacturer.startswith('nanofocus') and model.startswith('usurf')))
            chosen = 'ames_height' if ames else 'height'
            reason = ('X3P 包含原生高度格網，儀器記錄與現有 Ames 分析路徑的檢體來源相符。' if ames else
                      '檔案內有完整 X3P 高度格網，建議使用通用高度演算法。')
            return dict(route=chosen,confidence='high',reason=reason,candidates=['height','ames_height'],
                        format='X3P',width=meta['width'],height=meta['height'])
        if multiple:
            if hasattr(source,'seek'):
                source.seek(0)
            photos,_ = six_views(source)
            return dict(route='synthetic_multilight',confidence='high',
                        reason='ZIP 有合格的六光設定，並包含六張同尺寸輸入影像。',
                        candidates=['synthetic_multilight'],format='ZIP',width=photos[0].width,height=photos[0].height)
        raise ValueError('ZIP 須包含 X3P 的 main.xml 或六光分析的 lighting.json。')

    if hasattr(source,'seek'):
        source.seek(0)
    try:
        image = raster(source)
    except UnidentifiedImageError as exc:
        raise ValueError('無法辨識檔案內容。請選擇影像、X3P 或六光 ZIP。') from exc
    from mm_next.app.raster_type import detect_raster
    outcome = detect_raster(image)
    return dict(outcome,format='raster',width=image.width,height=image.height)


def describe_detection(source, routes):
    details = classify(source)
    route = details['route']
    candidates = list(dict.fromkeys(details['candidates']))
    return dict(kind=route,kindLabel=routes[route][1] if route else None,confidence=details['confidence'],
                reason=details['reason'],format=details['format'],width=details['width'],height=details['height'],
                alternatives=[dict(kind=key,label=routes[key][1]) for key in candidates if key in routes and key!=route])
