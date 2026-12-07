"""Locate and draw the direction marker for the firing-pin drag layer."""
from __future__ import annotations

from collections.abc import Mapping
from math import pi, sqrt

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

COLOR = (26, 38, 219)
CONNECTIVITY = np.ones((3, 3), dtype=bool)


def bounds(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    if rows.size and columns.size:
        return slice(rows[0], rows[-1]+1), slice(columns[0], columns[-1]+1)
    return None


def infer_direction(masks: Mapping, *, anchor_layer='cyan', reference=None):
    """Return the impression center and a supported distal point in the upload's frame."""
    if masks.get('drag') is None:
        return None
    drag = np.asarray(masks['drag'], dtype=bool)
    if drag.ndim!=2 or not drag.any():
        return None
    if reference is None:
        if masks.get(anchor_layer) is None:
            return None
        core = np.asarray(masks[anchor_layer],dtype=bool)
    else:
        # A textured relief can provide a measured center even if its
        # labelled proximal appearance only occupies part of the bowl.
        center = np.asarray(reference['origin'][::-1])*drag.shape-.5
        radius = reference['circleRadius']*min(drag.shape)/.34
        start = np.maximum(0,np.floor(center-radius).astype(int))
        end = np.minimum(drag.shape,np.ceil(center+radius).astype(int)+1)
        if np.any(end<=start):
            return None
        y,x = np.ogrid[start[0]:end[0],start[1]:end[1]]
        core = np.zeros(drag.shape,dtype=bool)
        core[start[0]:end[0],start[1]:end[1]] = np.hypot(y-center[0],x-center[1])<=radius
    if core.ndim != 2 or core.shape != drag.shape:
        return None
    core_bounds, drag_bounds = bounds(core), bounds(drag)
    if core_bounds is None or drag_bounds is None:
        return None

    height, width = core.shape
    region = tuple(slice(min(a.start,b.start),max(a.stop,b.stop))
                   for a,b in zip(core_bounds,drag_bounds))
    labels, count = ndi.label(core[region], CONNECTIVITY)
    if count > 1:
        areas = np.bincount(labels.ravel())[1:]
        anchor = labels == (1+areas.argmax())
        if np.partition(areas, -2)[-2] >= .65*anchor.sum():
            return None
    else:
        anchor = labels > 0
    area = int(anchor.sum())
    if area < 9:
        return None
    if reference is None:
        radius = sqrt(area/pi)
        center = np.asarray(ndi.center_of_mass(anchor))
    else:
        center = center-np.asarray([axis.start for axis in region])
    del labels

    outside = drag[region] & ~core[region]
    minimum = max(4, round(area*.012))
    if int(outside.sum()) < minimum:
        return None
    distance = ndi.distance_transform_edt(~anchor)
    labels, _ = ndi.label(outside, CONNECTIVITY)
    candidates = []
    for index, component in enumerate(ndi.find_objects(labels), start=1):
        if component is None:
            continue
        selected = labels[component] == index
        if selected.sum() < minimum:
            continue
        gap = float(distance[component][selected].min())
        if gap > max(2., .28*radius+.5):
            continue
        points = np.argwhere(selected) + [item.start for item in component]
        delta = points - center
        lengths = np.linalg.norm(delta, axis=1)
        bearing = np.mean(delta / np.maximum(lengths[:, None], 1.), axis=0)
        strength = float(np.linalg.norm(bearing))
        if strength < .66:
            continue
        bearing /= strength
        projections = delta @ bearing
        if np.median(projections) < .72*radius:
            continue
        cap = points[projections >= np.quantile(projections, .88)]
        target = np.median(cap, axis=0)
        tip = cap[np.argmin(np.linalg.norm(cap-target, axis=1))]
        score = len(points)*strength / (1.+gap/radius)
        candidates.append((score, bearing, tip))
    if not candidates:
        return None

    score, bearing, tip = max(candidates, key=lambda item:item[0])
    if any(other >= .55*score and np.dot(direction,bearing) < .55
           for other,direction,_ in candidates):
        return None
    if np.linalg.norm(tip-center) < max(3., .82*radius):
        return None
    offset = np.array([axis.start for axis in region]) + .5
    short = min(core.shape)
    circle = float(np.clip(.34*radius, .013*short, .075*short))
    denominator = np.array([height,width],dtype=float)

    return {
        'origin':((center+offset)/denominator)[::-1].tolist(),
        'tip':((tip+offset)/denominator)[::-1].tolist(),
        'circleRadius':circle/short if reference is None else reference['circleRadius'],
    }


def paint_direction(image: Image.Image, direction: dict | None) -> Image.Image:
    """Paint an antialiased cue above an RGB mask overlay at its native scale."""
    if direction is None:
        return image
    width, height = image.size
    short = min(image.size)
    start = np.asarray(direction['origin']) * (width, height)
    tip = np.asarray(direction['tip']) * (width, height)
    axis = tip-start
    length = np.linalg.norm(axis)
    if length < 1:
        return image
    axis /= length
    radius = short*direction['circleRadius']
    stroke = max(1.6,min(short*.011,radius*.30))
    head = min(.28*length,max(4*stroke,.33*radius))
    side = np.array([-axis[1],axis[0]])*(.55*head)
    base = tip-head*axis
    margin = max(radius,head)+stroke+2
    left, top = np.maximum(np.floor(np.minimum(start,tip)-margin), 0).astype(int)
    right, bottom = np.minimum(np.ceil(np.maximum(start,tip)+margin), image.size).astype(int)
    origin = np.array([left,top])
    scale = 3
    tile = Image.new('RGBA', ((right-left)*scale,(bottom-top)*scale))
    pen = ImageDraw.Draw(tile)

    def point(position):
        return tuple(np.round((position-origin)*scale).astype(int))

    pen.line((point(start),point(tip-.70*head*axis)), fill=COLOR, width=round(stroke*scale))
    pen.ellipse((*point(start-radius),*point(start+radius)), outline=COLOR, width=round(stroke*scale))
    pen.polygon((point(tip),point(base+side),point(base-side)), fill=COLOR)
    tile = tile.resize((right-left,bottom-top),Image.Resampling.LANCZOS)
    image.paste(tile,(left,top),tile)
    return image
