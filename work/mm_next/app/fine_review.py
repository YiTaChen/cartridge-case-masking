"""Check whether a measured center is observable before publishing local fine masks."""

import numpy as np
from scipy import ndimage as nd


def central_void(image, valid=None):
    """Locate an extended unmeasured basin, or its flat black rendering.

    Half-resolution detection bounds the work on native X3Ps. Native quantitative validity
    takes precedence. With only a rendered image, require the characteristic black background,
    a large featureless central region and an independently visible surrounding surface.
    This never treats an ordinary dark pixel or a textured/shadowed area as a missing sample.
    """
    a = np.asarray(image)
    if a.ndim == 3:
        a = a[..., 0] if np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2]) else None
    if a is None or a.ndim != 2 or min(a.shape) < 64:
        return None
    h, w = a.shape
    pitch = max(1, round(min(h, w) / 320))
    if valid is not None:
        hole = ~np.asarray(valid, dtype=bool)
    else:
        # Recognize the zero fill emitted by the Ames slope renderer, never a merely dark pixel.
        hole = a == 0
    sampled = hole[::pitch, ::pitch]
    yy, xx = np.ogrid[:sampled.shape[0], :sampled.shape[1]]
    side = min(sampled.shape)
    mid_y, mid_x = (np.asarray(sampled.shape) - 1) * .5
    if valid is None:
        outside = ((yy-mid_y)/sampled.shape[0])**2 + ((xx-mid_x)/sampled.shape[1])**2 > .48**2
        if not outside.any() or sampled[outside].mean() < .35:
            return None
    middle = (yy-mid_y)**2 + (xx-mid_x)**2 <= (.265*side)**2
    distances = nd.distance_transform_edt(sampled)
    cy, cx = np.unravel_index(np.argmax(np.where(middle, distances, -1)), sampled.shape)
    radius = float(distances[cy, cx])
    if radius < .055*side:
        return None
    offset = np.hypot(yy-cy, xx-cx)
    shoulder = (offset > 1.4*radius) & (offset < 2.5*radius)
    if not shoulder.any() or (~sampled[shoulder]).mean() < .45:
        return None
    if valid is None:
        observed = a[::pitch, ::pitch][shoulder & ~sampled]
        if not observed.size:
            return None
        contrast = float(np.percentile(observed,90)-np.percentile(observed,10))
        if contrast < (4/255 if a.dtype.kind=='f' and a.max() <= 1 else 4):
            return None
    return dict(x=int(cx*pitch), y=int(cy*pitch), radius=round(radius*pitch,1),
                diameterFraction=round(2*radius/side,3), shoulderObserved=round(float((~sampled[shoulder]).mean()),3))


def constrain(route, image, valid, masks, statuses, confidence, scopes, diagnostics):
    """Mutate working predictions, keeping the actual upload and measured values intact."""
    if route not in ('ames_height', 'ames_relief'):
        return
    zone = central_void(image, valid if route == 'ames_height' else None)
    if zone is None:
        return
    diagnostics['fineCenterObservability'] = dict(zone)
    measured = route == 'ames_height'
    description = ('中心有連續缺測的高度點' if measured else '中心有連續純黑平坦區，缺少可辨表面紋理')
    for k in ('cyan','drag','green'):
        m = masks.get(k)
        if k == 'green':
            # Aperture-shear marks can remain visible at the margin even when the center
            # itself was not measured. Trim only unsupported pixels, never the whole rim.
            if m is not None and np.any(m):
                a=np.asarray(image)
                if a.ndim == 3: a=a[...,0]
                if measured:
                    observed=np.asarray(valid,bool)
                else:
                    # Only the zero basin connected to the detected center is observationally
                    # unsupported; real dark rims or smaller dark islands elsewhere survive.
                    zero=a==0
                    seeds=np.zeros(zero.shape,bool); seeds[zone['y'],zone['x']]=True
                    unobserved=nd.binary_propagation(seeds,mask=zero)
                    # Keep the transition: a genuinely measured steep slope can also
                    # map to zero and be connected to fill at the edge after rendering.
                    clear_interior=nd.binary_erosion(unobserved,iterations=3)
                    observed=~clear_interior
                kept=np.asarray(m,bool) & observed
                masks[k]=kept
                if kept.any():
                    statuses[k]='candidate'
                    scopes[k]='孔緣殘存可見紋理候選，剪切類別待人工複核'
                    continue
            reason=description+'；可見孔緣未產生有支撐的剪切候選'
        else:
            # The local cyan model predicts a filled interior, and the drag head is
            # located relative to it. Neither output can be anchored inside an unobserved basin.
            reason=description+('；完整擊針壓痕內緣無法核實' if k=='cyan' else '；拖曳起點與溝槽的連續性無法核實')
        masks[k]=None
        statuses[k]='review_missing_height' if measured else 'review_flat_center'
        confidence[k]=None
        scopes[k]=reason


def explain_photo(illumination, masks, statuses, scopes, diagnostics):
    """Separate light-gated missing predictions from evidence-negative classifications."""
    for k, key in [('green','qualified_green_arcs'),('drag','qualified_drag_arcs')]:
        if masks.get(k) is not None and np.any(masks[k]):
            continue
        # Geometry/exposure diagnostics come from the fine model on the same raw photo.
        # A qualifying geometry alone cannot authenticate a shear or drag class.
        count=diagnostics.get(key)
        flare=diagnostics.get('flare_share')
        if count is None:
            statuses[k]='review_pin_not_localized'
            scopes[k]='照明下未定位可供細痕演算法使用的擊針邊界'
        elif illumination=='side':
            if count==1 and flare is not None and flare < .28:
                statuses[k]='review_side_light_shape'
                scopes[k]='側光具有單一候選形態，尚待排除單側陰影或反光'
            else:
                statuses[k]='review_side_light'
                scopes[k]='側光單張缺獨立照明互證，痕跡存在與否待判'
        elif illumination not in ('ring','side'):
            statuses[k]='review_unknown_light'
            scopes[k]='光照方式不明，細痕判讀待複核'
        elif flare is not None and flare >= .28:
            statuses[k]='review_clipped_reflectance'
            scopes[k]='孔緣局部取樣的極亮／極暗值偏多，細痕證據不足'
        else:
            statuses[k]='review_ambiguous_texture'
            scopes[k]='找不到可唯一定位且連續的'+('孔緣剪切候選' if k=='green' else '拖曳溝槽候選')
        if 'perLayer' in diagnostics:
            diagnostics['perLayer'][k]=scopes[k]
