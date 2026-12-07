(() => {
  "use strict";

  const SIDE = 192;
  const ANGLES = 96;
  const TAU = 2 * Math.PI;

  function at(mask, side, x, y) {
    const col = Math.round(x), row = Math.round(y);
    return col >= 0 && row >= 0 && col < side && row < side ? mask[row * side + col] : 0;
  }

  function bilinear(gray, x, y) {
    x = Math.min(SIDE - 1, Math.max(0, x));
    y = Math.min(SIDE - 1, Math.max(0, y));
    const x0 = Math.floor(x), y0 = Math.floor(y);
    const x1 = Math.min(x0 + 1, SIDE - 1), y1 = Math.min(y0 + 1, SIDE - 1);
    const dx = x - x0, dy = y - y0;
    const a = gray[y0 * SIDE + x0] * (1 - dx) + gray[y0 * SIDE + x1] * dx;
    const b = gray[y1 * SIDE + x0] * (1 - dx) + gray[y1 * SIDE + x1] * dx;
    return a * (1 - dy) + b * dy;
  }

  function fromMask(layer, size) {
    if (!layer?.mask || !Number.isInteger(layer.size) || layer.mask.length !== layer.size ** 2) {
      return new Uint8Array(size * size);
    }
    if (layer.size === size) return layer.mask.slice();
    const rows = Int32Array.from({length: size}, (_, i) =>
      Math.min(layer.size - 1, Math.floor((i + .5) * layer.size / size)));
    return Uint8Array.from({length: size * size}, (_, i) =>
      layer.mask[rows[Math.floor(i / size)] * layer.size + rows[i % size]]);
  }

  function describeCore(layer, gray) {
    const values = fromMask(layer, SIDE);
    let x = 0, y = 0, n = 0, dark = 0, luminance = 0;
    for (let p = 0; p < values.length; p++) {
      if (!values[p]) continue;
      x += p % SIDE;
      y += Math.floor(p / SIDE);
      luminance += gray[p];
      dark += Number(gray[p] < .22);
      n++;
    }
    const radius = Math.sqrt(n / Math.PI);
    if (radius < SIDE * .052 || radius > SIDE * .205 || dark < .55 * n || luminance > .27 * n) return null;
    const cx = x / n, cy = y / n;
    if (Math.hypot(cx - (SIDE - 1) / 2, cy - (SIDE - 1) / 2) > SIDE * .235) return null;
    return {values, cx, cy, radius};
  }

  function protectedCore(core) {
    const {values, cx, cy, radius} = core;
    // A very small erosion prevents uncertain rim pixels from becoming an exclusion.
    return Uint8Array.from(values, (on, p) => {
      if (!on) return 0;
      const x = p % SIDE, y = Math.floor(p / SIDE);
      if (Math.hypot(x - cx, y - cy) < radius * .34) return 1;
      return Number(at(values, SIDE, x - 1, y) && at(values, SIDE, x + 1, y) &&
                    at(values, SIDE, x, y - 1) && at(values, SIDE, x, y + 1));
    });
  }

  function redOutline(legacy, core) {
    const size = legacy?.size || SIDE;
    const mask = fromMask(legacy, size);
    if (!core) return {size, mask, removed: 0};
    const inner = fromMask({mask: protectedCore(core), size: SIDE}, size);
    let removed = 0;
    for (let i = 0; i < mask.length; i++) {
      if (mask[i] && inner[i]) {
        mask[i] = 0;
        removed++;
      }
    }
    return {size, mask, removed};
  }

  function ray(core, gray, red, angle) {
    const a = angle * TAU / ANGLES;
    const u = Math.cos(a), v = Math.sin(a);
    const {values, radius, cx, cy} = core;
    const center = (r) => [cx + u * r, cy + v * r];
    const value = (r) => bilinear(gray, ...center(r));
    let edge = radius * .74;
    for (let r = radius * .48; r <= radius * 1.40; r += .7) {
      if (at(values, SIDE, ...center(r))) edge = r;
    }
    if (edge < radius * .61 || edge > radius * 1.34) return null;
    let best = null;
    for (let r = edge + 1; r < Math.min(edge + radius * .55, radius * 1.56); r += .6) {
      const location = center(r);
      if (at(red, SIDE, ...location) || at(red, SIDE, ...center(r + 2.5)) ||
          at(values, SIDE, ...location)) continue;
      const l = (value(r - 1.15) + value(r - 2.15)) / 2;
      const rgt = (value(r + 1.15) + value(r + 2.15)) / 2;
      const fine = rgt - l;
      const wide = value(r + 3.0) - value(r - 3.0);
      if (fine < .035 || wide < .035 || value(r) > .83) continue;
      const local = Math.abs(bilinear(gray, location[0] + v * 1.7, location[1] - u * 1.7) -
                             bilinear(gray, location[0] - v * 1.7, location[1] + u * 1.7));
      const score = .59 * fine + .32 * wide + .09 * local;
      if (!best || score > best.score) best = {r, edge, score, fine, wide, local};
    }
    return best;
  }

  function bandCandidate(gray, red, core) {
    const empty = new Uint8Array(SIDE * SIDE);
    if (!core) return {size: SIDE, mask: empty, pixels: 0, reason: "core_not_localized"};
    const rays = Array.from({length: ANGLES}, (_, j) => ray(core, gray, red, j));
    const strength = j => rays[(j + ANGLES) % ANGLES]?.score || 0;
    const smoothed = rays.map((_, j) => (.24 * strength(j - 1) + .52 * strength(j) + .24 * strength(j + 1)));
    const sorted = smoothed.slice().sort((a, b) => a - b);
    const median = sorted[ANGLES / 2];
    const q75 = sorted[Math.floor(ANGLES * .75)];
    const peak = sorted[ANGLES - 1];
    const diagnostics = {median, q75, peak, supportingRays: rays.filter(Boolean).length};
    if (peak < .083 || peak - median < .052) {
      return {size: SIDE, mask: empty, pixels: 0, reason: "no_local_margin", ...diagnostics};
    }
    const floor = Math.max(.059, .60 * peak, median + .036);
    const active = smoothed.map((v, j) => v >= floor && Boolean(rays[j]));
    const gap = active.indexOf(false);
    if (gap < 0) return {size: SIDE, mask: empty, pixels: 0, reason: "continuous_rim", ...diagnostics};
    const arcs = [];
    let arc = [];
    for (let i = 1; i <= ANGLES; i++) {
      const j = (gap + i) % ANGLES;
      if (active[j]) arc.push(j);
      else if (arc.length) {
        arcs.push(arc);
        arc = [];
      }
    }
    const candidates = arcs.flatMap((group) => {
      if (group.length < 6 || group.length > 22) return [];
      const ra = group.map(j => rays[j].r - rays[j].edge).sort((a, b) => a - b);
      if (ra[ra.length - 1] - ra[0] > Math.max(4.5, .21 * core.radius)) return [];
      const average = group.reduce((s, j) => s + smoothed[j], 0) / group.length;
      const contrast = average - .5 * (strength(group[0] - 3) + strength(group[group.length - 1] + 3));
      // A short, weak highlight can be ordinary glare on a circular wall.
      const localPeak = Math.max(...group.map(j => smoothed[j]));
      if (contrast < .029 || average < q75 + .019 || (group.length < 9 && localPeak < .235)) return [];
      return [{group, score: average * Math.sqrt(group.length), average}];
    }).sort((a, b) => b.score - a.score);
    if (!candidates.length || (candidates[1] && candidates[1].score > .85 * candidates[0].score)) {
      return {size: SIDE, mask: empty, pixels: 0, reason: "ambiguous_or_fragmented_arc", ...diagnostics};
    }
    const chosen = candidates[0];
    const chosenBins = new Set(chosen.group);
    const radius = core.radius;
    let pixels = 0;
    for (let p = 0; p < empty.length; p++) {
      if (red[p] || core.values[p]) continue;
      const dx = p % SIDE - core.cx, dy = Math.floor(p / SIDE) - core.cy;
      const angle = (Math.atan2(dy, dx) + TAU) % TAU;
      const j = Math.round(angle * ANGLES / TAU) % ANGLES;
      if (!chosenBins.has(j)) continue;
      const here = rays[j];
      const half = Math.max(1.3, Math.min(2.9, radius * .10));
      const distance = Math.hypot(dx, dy);
      if (distance > here.edge + .4 && Math.abs(distance - here.r) <= half && gray[p] < .86) {
        empty[p] = 1;
        pixels++;
      }
    }
    if (pixels < 12 || pixels > Math.PI * radius * radius * .35) {
      empty.fill(0);
      return {size: SIDE, mask: empty, pixels: 0, reason: "arc_area_outside_range", ...diagnostics};
    }
    return {size: SIDE, mask: empty, pixels, reason: "localized_margin_candidate", angleDegrees: chosen.group.length * 360 / ANGLES, ...diagnostics};
  }

  function inspectDrag(drag, core) {
    if (!drag || !core) return {layer: null, coreCoverage: null};
    const inner = fromMask({mask: protectedCore(core), size: SIDE}, drag.size);
    let i = 0, n = 0, a = 0;
    for (let p = 0; p < inner.length; p++) {
      i += Number(inner[p] && drag.mask[p]);
      n += inner[p];
      a += drag.mask[p];
    }
    const cover = n ? i / n : 0;
    if (!n || !a || cover < .78 || i / a < .72) return {layer: null, coreCoverage: cover};
    const blank = new Uint8Array(drag.mask.length);
    return {layer: {size: drag.size, mask: blank, status: "review"}, coreCoverage: cover};
  }

  window.applyPhysicalReview = ({image, legacy, candidate}) => {
    const pixels = window.grayUpliftPreprocess.readImage(image);
    const gray = window.grayUpliftPreprocess.normalized(pixels, SIDE);
    const core = describeCore(candidate?.cyan, gray) || describeCore(legacy?.cyan, gray);
    const red = redOutline(legacy?.red, core);
    const green = bandCandidate(gray, fromMask(red, SIDE), core);
    const drag = inspectDrag(candidate?.drag, core);
    const notes = [];
    if (!red.mask.some(Boolean)) notes.push("端面邊界待複核。");
    if (green.pixels) notes.push("孔邊有局部灰階證據，綠色為待複核候選。");
    else notes.push("灰階證據不足以確定孔邊局部剪切區，綠色待複核。");
    if (drag.layer) notes.push("拖痕候選覆蓋大部分中央凹痕，列待複核。");
    return {
      red: {size: red.size, mask: red.mask, status: red.mask.some(Boolean) ? "predicted" : "review"},
      green: {size: green.size, mask: green.mask, status: green.pixels ? "provisional" : "review"},
      ...(drag.layer ? {drag: drag.layer} : {}),
      notes,
      review: {
        coreLocalized: Boolean(core),
        redRemovedProtectedPixels: red.removed,
        dragCoreCoverage: drag.coreCoverage,
        dragAbstained: Boolean(drag.layer),
        greenReason: green.reason,
        greenCandidatePixels: green.pixels,
        greenAngleDegrees: green.angleDegrees || 0,
        greenMedian: green.median ?? null,
        greenPeak: green.peak ?? null,
      },
    };
  };
})();

(function publish(result){
const window={};
(() => {
  "use strict";

  const MASK_SIZE = 192;
  const ANGLES = 128;
  const TEXTURE_SIZE = 384;
  const TAU = Math.PI * 2;

  function gaussian(plane, side, sigma) {
    const bound = Math.ceil(sigma * 2.6);
    const weights = Float32Array.from({length: 2 * bound + 1}, (_, i) =>
      Math.exp(-.5 * ((i - bound) / sigma) ** 2));
    const mass = weights.reduce((sum, v) => sum + v, 0);
    const horizontal = new Float32Array(plane.length);
    const output = new Float32Array(plane.length);
    for (let y = 0; y < side; y++) {
      for (let x = 0; x < side; x++) {
        let sum = 0;
        for (let d = -bound; d <= bound; d++) {
          sum += plane[y * side + Math.max(0, Math.min(side - 1, x + d))] * weights[d + bound];
        }
        horizontal[y * side + x] = sum / mass;
      }
    }
    for (let y = 0; y < side; y++) {
      for (let x = 0; x < side; x++) {
        let sum = 0;
        for (let d = -bound; d <= bound; d++) {
          sum += horizontal[Math.max(0, Math.min(side - 1, y + d)) * side + x] * weights[d + bound];
        }
        output[y * side + x] = sum / mass;
      }
    }
    return output;
  }

  function tensor(gray) {
    const n = TEXTURE_SIZE;
    // Remove the slowly varying wall/background transition before measuring line orientation.
    const fine = gaussian(gray, n, .65);
    const broad = gaussian(gray, n, 1.7);
    const detail = Float32Array.from(fine, (v, i) => v - broad[i]);
    const jxx = new Float32Array(n * n), jyy = jxx.slice(), jxy = jxx.slice();
    for (let y = 1; y < n - 1; y++) {
      for (let x = 1; x < n - 1; x++) {
        const i = y * n + x;
        const gx = .5 * (detail[i + 1] - detail[i - 1]);
        const gy = .5 * (detail[i + n] - detail[i - n]);
        jxx[i] = gx * gx;
        jyy[i] = gy * gy;
        jxy[i] = gx * gy;
      }
    }
    return [jxx, jyy, jxy].map(values => gaussian(values, n, 2));
  }

  function angularBins(core) {
    const size = MASK_SIZE;
    return Uint8Array.from({length: size * size}, (_, i) => Math.floor(
      (Math.atan2(Math.floor(i / size) - core.cy, i % size - core.cx) * ANGLES / TAU + ANGLES) % ANGLES));
  }

  function longestEmpty(angles) {
    const first = angles.indexOf(1);
    if (first === -1) return ANGLES;
    let gap = 0, longest = 0;
    for (let i = 1; i <= ANGLES; i++) {
      gap = angles[(first + i) % ANGLES] ? 0 : gap + 1;
      longest = Math.max(gap, longest);
    }
    return longest;
  }

  function components(mask) {
    const n = MASK_SIZE, seen = new Uint8Array(mask.length);
    const parts = [];
    for (let i = 0; i < mask.length; i++) {
      if (seen[i] || !mask[i]) continue;
      const items = [i];
      seen[i] = 1;
      for (let j = 0; j < items.length; j++) {
        const p = items[j], x = p % n, y = Math.floor(p / n);
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (x + dx < 0 || x + dx >= n || y + dy < 0 || y + dy >= n) continue;
            const q = p + dy * n + dx;
            if (!mask[q] || seen[q]) continue;
            seen[q] = 1;
            items.push(q);
          }
        }
      }
      parts.push(items);
    }
    return parts;
  }

  function guideHalo(guide) {
    if (!guide?.mask?.some(Boolean)) return null;
    const {size,mask} = guide;
    const n = MASK_SIZE;
    const map = Int32Array.from({length:n}, (_, x) => Math.min(size - 1, Math.floor((x + .5) * size / n)));
    const halo = new Uint8Array(n * n);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        if (!mask[map[y] * size + map[x]]) continue;
        for (let dy = Math.max(0, y - 3); dy <= Math.min(n - 1, y + 3); dy++) {
          for (let dx = Math.max(0, x - 3); dx <= Math.min(n - 1, x + 3); dx++) {
            if ((dx-x)**2 + (dy-y)**2 <= 10) halo[dy * n + dx] = 1;
          }
        }
      }
    }
    return halo;
  }

  function quantify(points, planes, memberships, guide) {
    const [xx, yy, xy] = planes;
    let sumX = 0, sumY = 0, weights = 0, textured = 0, guided = 0;
    const angles = new Uint8Array(ANGLES);
    for (const q of points) {
      const x = q % MASK_SIZE, y = Math.floor(q / MASK_SIZE);
      const i = (y * 2) * TEXTURE_SIZE + x * 2;
      const a = .25 * (xx[i]+xx[i+1]+xx[i+TEXTURE_SIZE]+xx[i+TEXTURE_SIZE+1]);
      const b = .25 * (yy[i]+yy[i+1]+yy[i+TEXTURE_SIZE]+yy[i+TEXTURE_SIZE+1]);
      const c = .25 * (xy[i]+xy[i+1]+xy[i+TEXTURE_SIZE]+xy[i+TEXTURE_SIZE+1]);
      const anisotropy = Math.hypot(a-b,2*c) / (a+b+1e-6);
      const energy = Math.sqrt(a+b);
      if (anisotropy >= .35 && energy >= .014) {
        const weight = anisotropy*energy;
        const direction = Math.atan2(2*c,a-b);
        sumX += weight * Math.cos(direction);
        sumY += weight * Math.sin(direction);
        weights += weight;
        textured++;
      }
      angles[memberships[q]] = 1;
      guided += guide?.[q] || 0;
    }
    return {points, angles, angularCount: angles.reduce((s,x)=>s+x,0),
      axis: Math.atan2(sumY, sumX) / 2, directionalStrength: weights ? Math.hypot(sumX,sumY)/weights : 0,
      texturedFraction: textured/points.length, guideOverlap: guided/points.length};
  }

  function substantialGaps(angles) {
    const first = angles.indexOf(1);
    if (first < 0) return 0;
    let gaps = 0, length = 0;
    for (let i = 1; i <= ANGLES; i++) {
      if (!angles[(first + i) % ANGLES]) length++;
      else {
        if (length >= ANGLES / 16) gaps++;
        length = 0;
      }
    }
    return gaps;
  }

  // Extend a verified texture segment along its visible wall, only where the
  // independent grayscale segmentation also proposes green. Dark interruptions,
  // the protected indentation and disconnected islands stop the expansion.
  function extendSegments(seeds, candidate, gray, g) {
    if (!candidate?.size || candidate.mask?.length !== candidate.size ** 2) return seeds;
    const n = MASK_SIZE;
    const map = Int32Array.from({length:n}, (_, x) => Math.floor((x + .5) * candidate.size / n));
    const proposed = i => candidate.mask[map[Math.floor(i / n)] * candidate.size + map[i % n]];
    const shade = gaussian(gray, n, 1);
    const seedIntensity = [];
    let supported = 0, frontier = [];
    for (let i = 0; i < seeds.length; i++) {
      if (!seeds[i]) continue;
      frontier.push(i);
      seedIntensity.push(shade[i]);
      if (proposed(i)) supported++;
    }
    if (supported < frontier.length * .8) return seeds;
    seedIntensity.sort((a,b) => a-b);
    const minimum = seedIntensity[Math.floor(.05 * (seedIntensity.length - 1))];
    const out = seeds.slice();
    for (let step = 0; step < Math.ceil(.45 * g.radius) && frontier.length; step++) {
      const next = [];
      for (const i of frontier) {
        const x = i % n, y = Math.floor(i / n);
        for (let v = Math.max(0,y-1); v <= Math.min(y+1,n-1); v++) {
          for (let u = Math.max(0,x-1); u <= Math.min(x+1,n-1); u++) {
            const q = v*n+u;
            if (!out[q] && !g.protectedPin[q] && proposed(q) && shade[q] >= minimum) {
              out[q] = 1;
              next.push(q);
            }
          }
        }
      }
      frontier = next;
    }
    return out;
  }

  function splitWide({mask, g, rawAngles, areaCap, nativeGray, guide, candidate, gray}) {
    if (mask.reduce((sum, x) => sum + x, 0) > areaCap ||
        nativeGray?.length !== TEXTURE_SIZE * TEXTURE_SIZE) return null;
    // A ring-like proposal needs a visible interruption and independent local edge support.
    // A large total angle is permitted only when it belongs to distinct supported sections.
    const gap = longestEmpty(rawAngles);
    const oneGap = gap >= Math.ceil(ANGLES * .20);
    const separateArcs = substantialGaps(rawAngles) >= 2;
    if (!oneGap && !separateArcs) return null;
    const halo = guideHalo(guide);
    if (!halo) return null;
    const viable = components(mask).filter(points => points.length >= Math.max(17,Math.ceil(.024 * g.radius**2)));
    if (viable.length < 2) return null;
    const maps = tensor(nativeGray);
    const memberships=angularBins(g);
    let accepted = viable.map(p => quantify(p,maps,memberships,halo))
      .filter(c=> c.angularCount >= 5 && c.angularCount <= 55 &&
        c.directionalStrength >= .43 && c.texturedFraction >= .40 &&
        (c.points.length >= 25 || c.guideOverlap >= .20));
    if (accepted.length < 2 || !accepted.some(c=>c.guideOverlap >= .20)) return null;
    // Several physically separate bands may jointly cover a broad angle. Use
    // their axial agreement with a guide-supported band to reject circular edges.
    if (!oneGap) {
      const strong = accepted.filter(c => c.directionalStrength >= .55 && c.texturedFraction >= .50);
      const anchor = strong.filter(c => c.guideOverlap >= .20)
        .sort((a,b) => b.guideOverlap - a.guideOverlap)[0];
      if (!anchor) return null;
      accepted = strong.filter(c => Math.cos(2*(c.axis-anchor.axis)) >= Math.cos(2*Math.PI/5));
      if (accepted.length < 2) return null;
    }
    const output = new Uint8Array(mask.length), retained = new Uint8Array(ANGLES);
    for (const c of accepted) {
      for (let i = 0; i < ANGLES; i++) retained[i] ||= c.angles[i];
      for (const index of c.points) {
        if (!g.protectedPin[index]) output[index] = 1;
      }
    }
    const span = retained.reduce((s,x)=>s+x,0)/ANGLES;
    if (oneGap && (span > .66 || longestEmpty(retained) < Math.ceil(ANGLES * .20))) return null;
    if (!oneGap && (span > .80 || substantialGaps(retained) < 2)) return null;
    const selected = oneGap ? output : extendSegments(output, candidate, gray, g);
    return {mask:selected, span, gap:gap/ANGLES, segments:accepted.map(c=>({
      pixels:c.points.length, span:c.angularCount/ANGLES, directionalStrength:c.directionalStrength,
      texturedFraction:c.texturedFraction, guideOverlap:c.guideOverlap,
    }))};
  }
  window.greenTextureSegments={splitWide,TEXTURE_SIZE};
})();

(() => {
  "use strict";
  const SIZE = 192, ANGLES = 128, RADIAL = 35, FIRST = -20, LAST = 17, CHANNELS = 21;
  const TAU = 2 * Math.PI;
  const directions = Array.from({length: ANGLES}, (_,i) => [Math.cos(i*TAU/ANGLES),Math.sin(i*TAU/ANGLES)]);
  const wrap = a => (a + ANGLES) % ANGLES;
  const clamp = (n,lo,hi) => Math.max(lo,Math.min(hi,n));
  const median = x => {
    const s = Array.from(x).sort((a,b)=>a-b);
    return (s[Math.floor(s.length/2)]+s[Math.floor((s.length-1)/2)])/2;
  };
  function resize(layer) {
    if (!layer || !layer.size || layer.mask?.length !== layer.size ** 2) return null;
    const map = Int32Array.from({length:SIZE},(_,x) => Math.min(layer.size-1,Math.floor((x+.5)*layer.size/SIZE)));
    return Uint8Array.from({length:SIZE*SIZE},(_,i) => Number(layer.mask[map[Math.floor(i/SIZE)]*layer.size+map[i%SIZE]]>0));
  }
  function describe(layer, grey, allowOffset = false) {
    const mark = resize(layer);
    if (!mark) return null;
    let sx=0,sy=0,area=0,dark=0,grayMass=0;
    for (let p=0;p<mark.length;p++) {
      if (!mark[p]) continue;
      sx+=p%SIZE; sy+=Math.floor(p/SIZE); area++; grayMass+=grey[p]; dark+=Number(grey[p]<.22);
    }
    const cx=sx/area,cy=sy/area,radius=Math.sqrt(area/Math.PI);
    const room = dark >= .90*area && grayMass <= .15*area ? SIZE*.235 : SIZE*.205;
    if (radius < SIZE*.052 || radius > room || dark < .55*area || grayMass > .27*area
        || (!allowOffset && Math.hypot(cx-(SIZE-1)/2,cy-(SIZE-1)/2)>SIZE*.235)) return null;
    const protectedPin = Uint8Array.from(mark,(on,i) => on && Number(
      Math.hypot(i%SIZE-cx,Math.floor(i/SIZE)-cy)<.34*radius ||
      (mark[i-1] && mark[i+1] && mark[i-SIZE] && mark[i+SIZE])));
    return {cx,cy,radius,mark,protectedPin};
  }
  function sample(image,x,y) {
    x=clamp(x,0,SIZE-1.000001); y=clamp(y,0,SIZE-1.000001);
    const ix=Math.floor(x),iy=Math.floor(y),u=x-ix,v=y-iy,k=iy*SIZE+ix;
    return (1-v)*((1-u)*image[k]+u*image[k+1])+v*((1-u)*image[k+SIZE]+u*image[k+SIZE+1]);
  }
  function avg3(image) {
    const result=new Float32Array(SIZE**2);
    for (let y=0;y<SIZE;y++) {
      for (let x=0;x<SIZE;x++) {
        let sum=0;
        for (let a=-1;a<=1;a++) for (let b=-1;b<=1;b++) {
          sum+=image[clamp(y+a,0,SIZE-1)*SIZE+clamp(x+b,0,SIZE-1)];
        }
        result[y*SIZE+x]=sum/9;
      }
    }
    return result;
  }
  function boundary(g, m, core) {
    const {cx,cy,radius}=core;
    const min=Math.max(7,Math.floor(.63*radius)), max=Math.min(69,Math.ceil(1.70*radius+4));
    const states=max-min+1;
    const edges=new Float32Array(ANGLES);
    const edgeScores=new Float32Array(ANGLES);
    const scores=directions.map(([u,v],a)=>{
      const A=(image,r)=>sample(image,cx+u*r,cy+v*r);
      let marked=radius*.68;
      for(let t=radius*.45;t<Math.min(max,radius*1.43);t+=.65) {
        if(A(core.mark,t)>.65) marked=t;
      }
      edges[a]=marked;
      return Float32Array.from({length:states},(_,j)=>{
        const r=min+j;
        if (r<marked-5) return -1;
        const near=(A(m,r+2.2)-A(m,r-2.2));
        const wide=(A(m,r+4.7)-A(m,r-4.7));
        const dark=(A(m,r-3)+A(m,r-5))/2;
        const bright=(A(m,r+2)+A(m,r+4))/2;
        const raw=A(g,r+1)-A(g,r-1);
        return .50*near+.34*wide+.16*raw+.09*bright-.18*dark-.011*Math.abs(r-marked-5);
      });
    });
    let startAngle=0,best=-Infinity,startR=0;
    for(let a=0;a<ANGLES;a++)for(let r=0;r<states;r++) {
      if(scores[a][r]>best){best=scores[a][r];startAngle=a;startR=r;}
    }
    let prior=new Float64Array(states).fill(-Infinity);prior[startR]=0;
    const backs=[];
    for(let q=1;q<ANGLES;q++) {
      const a=wrap(startAngle+q);
      const next=new Float64Array(states);
      const parents=new Int16Array(states);
      for(let r=0;r<states;r++){
        let value=-Infinity, previous=r;
        for(let p=Math.max(0,r-4);p<=Math.min(states-1,r+4);p++) {
          const s=prior[p]-.040*(r-p)**2;
          if(s>value){value=s;previous=p;}
        }
        next[r]=value+scores[a][r];parents[r]=previous;
      }
      prior=next;backs.push(parents);
    }
    let last=startR,maximum=-Infinity;
    for(let r=Math.max(0,startR-4);r<=Math.min(states-1,startR+4);r++) {
      const v=prior[r]-.040*(r-startR)**2;
      if(v>maximum){maximum=v;last=r;}
    }
    const contour=new Float32Array(ANGLES);
    for(let q=ANGLES-1;q>0;q--) {
      const a=wrap(startAngle+q);
      contour[a]=last+min;edgeScores[a]=scores[a][last];last=backs[q-1][last];
    }
    contour[startAngle]=startR+min;edgeScores[startAngle]=scores[startAngle][startR];
    const rim=Float32Array.from(contour,(v,a)=>(2*v+contour[wrap(a-1)]+contour[wrap(a+1)])/4);
    return {rim,edges,edgeScores};
  }
  function pairedOffset(cyan, fallback, grey) {
    // A crop can displace a valid pit from the image center. Require the
    // independent core estimates to agree and keep the search inside the image.
    const first = describe(cyan, grey, true);
    const second = describe(fallback, grey, true);
    if (!first || !second) return null;
    const radius = Math.max(first.radius, second.radius);
    const smaller = Math.min(first.radius, second.radius);
    const agreement = Math.hypot(first.cx - second.cx, first.cy - second.cy) <= .20 * smaller;
    const margin = Math.min(first.cx, first.cy, SIZE - 1 - first.cx, SIZE - 1 - first.cy);
    if (!agreement || radius > 1.18 * smaller || margin < 1.7 * radius + 4) return null;
    return first;
  }

  function make({grey,size,cyan,fallback,allowOffset}) {
    if(size!==SIZE || grey?.length!==SIZE*SIZE) return null;
    const located = describe(cyan,grey) || describe(fallback,grey);
    const offset = !located && allowOffset ? pairedOffset(cyan, fallback, grey) : null;
    const core = located || offset;
    if (!core) return null;
    const mid=avg3(grey);
    const g=boundary(grey,mid,core);
    const scale=clamp(core.radius/27,.75,1.34);
    const fields=Array.from({length:CHANNELS},()=>new Float32Array(RADIAL*ANGLES));
    const xx=new Float32Array(RADIAL*ANGLES),yy=xx.slice();
    const ix=core.cx,iy=core.cy;
    const strengthMedian=median(g.edgeScores);
    for(let q=0;q<RADIAL;q++) {
      const delta=FIRST+q*(LAST-FIRST)/(RADIAL-1);
      const rowA=new Float32Array(ANGLES);
      for(let a=0;a<ANGLES;a++) {
        const idx=q*ANGLES+a;
        const [u,v]=directions[a];
        const r=g.rim[a]+delta*scale;
        const x=ix+u*r,y=iy+v*r;
        xx[idx]=x;yy[idx]=y;
        const sampleR=(field,step)=>sample(field,x+u*step,y+v*step);
        const f=sampleR(grey,0),m=sampleR(mid,0);
        const inside=sampleR(mid,-2),outside=sampleR(mid,2);
        const outer=sampleR(mid,4.5),inner=sampleR(mid,-4.5);
        const left=sample(mid,x+2.5*v,y-2.5*u),right=sample(mid,x-2.5*v,y+2.5*u);
        const farLeft=sample(mid,x+6*v,y-6*u),farRight=sample(mid,x-6*v,y+6*u);
        rowA[a]=m;
        const values=[f,m,f-m,outside-inside,outer-inner,2*m-inside-outside,(left+right)/2-m,
          Math.abs(left-right),Math.abs(farLeft-farRight),m-(farLeft+farRight)/2,delta/20,
          (r-g.edges[a])/core.radius,sample(core.protectedPin,x,y),g.edgeScores[a]-strengthMedian,
          (g.rim[a]-.5*(g.rim[wrap(a-7)]+g.rim[wrap(a+7)]))/6,0,
          inside,outside,Math.abs(f-inside),Math.abs(f-outside),r/core.radius-1];
        for(let k=0;k<CHANNELS;k++) fields[k][idx]=values[k];
      }
      const typical=median(rowA);
      for(let a=0;a<ANGLES;a++) fields[15][q*ANGLES+a]=rowA[a]-typical;
    }
    return {...core,...g,scale,fields,xx,yy,offCenterRecovery:Boolean(offset)};
  }
  function raster(g, field) {
    const result=new Float32Array(SIZE*SIZE);
    for(let i=0;i<result.length;i++) {
      if (g.protectedPin[i]) continue;
      const dx=i%SIZE-g.cx,dy=Math.floor(i/SIZE)-g.cy;
      if (Math.hypot(dx,dy)<.67*g.radius) continue;
      const p=(Math.atan2(dy,dx)*ANGLES/TAU+ANGLES)%ANGLES;
      const a=Math.floor(p),b=wrap(a+1),u=p-a;
      const edge=g.rim[a]*(1-u)+g.rim[b]*u;
      const q=((Math.hypot(dx,dy)-edge)/g.scale-FIRST)*(RADIAL-1)/(LAST-FIRST);
      if(q<0||q>RADIAL-1) continue;
      const bot=Math.min(RADIAL-2,Math.floor(q)),v=q-bot,k=bot*ANGLES;
      result[i]=(1-v)*(field[k+a]*(1-u)+field[k+b]*u)+v*(field[k+ANGLES+a]*(1-u)+field[k+ANGLES+b]*u);
    }
    return result;
  }
  window.physicalGreenFeatures={SIZE,ANGLES,RADIAL,FIRST,LAST,CHANNELS,TAU,make,raster,wrap,median};
})();

(() => {
  "use strict";

  const config = {"pixel":0.5,"arc":0,"rules":{"minimum_component":6,"max_area":0.58,"max_span":0.66},"arcWeight":0.65,"arcRows":[7,29],"layers":[{"input":21,"output":12,"k":1,"d":1,"w":"eOSUvlLw87yWINW9zFAFvgdAvD05/X++C86qvqC8kr5FdMu9WW1gPmYRGb2i2xI9C2WWPoidFT70ode91dmDPX2zoTyz9oi+l3LsPRG0jL6EWoe9A/8BvdeBgL4m56a9ZUdLvWI0jT16DKc8FJOCvkHxlb5XuKG+MdMKPfpt5b2fRZK+Z6EzPuJyZb7Ptzu+ZxDcvSAdUr6oALq89/MxPcFpa776cTa+gjDCPTp8Vj6cE0w80fA0PlGWNj5whCG+19J3PjWU0TxxWkk9PZJwviaY7DuMrk69NWRbvoYoID6Ktri9OmbaPSw0JT4Q+ac9UeZZvgM3ZL5781I+q5GzPZHLBj5eRkA+S0xaPbu1YT6FP4o83AWsvdlSBb2iMIQ+/JWdvPGd0b0X5TK+GiT2PY5tSL7sQZQ9NpxdPc3WeDyd5r294ah8PuttET3Y5I49mxxdPbXBML08IPq9bocDPn4c27u3U46+ZSGmvV91tb1rkhO9zoZFvnUYQj4owwY+JiNNvh4tOD6zA0W+EfX9OyIEAb52cU4+YgPEvfh//z3hTB4+igTCvTKJLr7jbaa+pa1/vsDmp71Teq+90cKLPV5Aob7WS2y+gEq7vWVVMD4soHM+OTgivhHoPD40Iwi8XdEdvgcw1L3nhq09YCfuPWmQtL2I4Yk+F2uhPKIgCT6wGO487bAMPuOwDz1kbYA8HaU9PlWLub28orQ9uxWFvVxj9D12ux8+kJgOviPwTry+Wz69Y3y3vQT7kbp9Fw49yyQyPlh6dj26Ex0+MBVTPrNBYj5VhBW+gGZDvgHNZr7p2+K9JJd4PbizHj0JzHW+rxumvtuISj5CDH4+vCCMvBljLz1VqMO9cAoHvupSzjwAVxC+WB0KvWHkqb7dsTg+j8X5vptSCr+KRWM+FvqFvi2gQL6Z91c9FKYBv8TCxb4rFcu+nZzSPaH1xL0ON3I8ZrarPbI1jr53IRc9GBoXvmX2z77QhfG+nN/ZvvrDkb6qH0q+WZMCPgnzFz45pCK9NkqVvGs9BT35S1E+wTSiPXB2nb3oqhY+TYqBvk0oCj53q0W8BSitPhyiSb1uTh29zSACPqU/0L3PUIw+ZQjjPWCVOr7WTZ47Zu85vrlyqb6iAWI+n1WAvqD3wjwluuU7lWnyveH6xL721BS+dpvqvdv6Eb4S7uw90ESLPqZcDb4AIig+ZwqwPO9BQ77NJd69ebYBv5RX0b295NC9lwgFv0f1776Kc7K+BPr1vdp/sD2ZAg+++FF/vdgMbL6jCny+P1bPPYCxtrxrZ/S9J6nJvRufbz0rSC89AHpfPtCHrb5mZvs9N8nRPUaqDD4u1Tk+","b":"dQi1PMR01DyY3TG+5dEpPl4nprwgpZQ9DUdjvvGGA764ogE+kgmhvb40sb2nQ7U9"},{"input":12,"output":12,"k":3,"d":1,"w":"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","b":"JeeCvebSrbz2oU69v2ZovRPFe73pWZi9BYWtvCFDKL1GPOi8crTLvMQljr2Qaum7"},{"input":12,"output":12,"k":3,"d":2,"w":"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","b":"eTSfvTQ+jjzbZbO9PcFtPoq2sj54v1U+idSFPklkgj4LZ4C8PpR1Pjd+4Lxdsg4+"}],"angles":[{"input":24,"output":12,"k":7,"d":2,"w":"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","b":"/vbyPTgXQ75TiEs9xAeqvfXIFbxkes29q+1Gu/ROij28TKU8X+lGvOVJDj6c//Q8"},{"input":12,"output":1,"k":5,"d":3,"w":"2WlCvsrmlL00UP69tGM9vhUrT71BnPy8KCv4PSLuXj7n6XK9bqqfPbBGLr5SpEw9I0gSvVpgJL6x7jS+Nx2bvSq5tr0qWwA+LL0lPin6Ez6N1KQ9U0q0PQlHlb1LQBE+RSsyPd316z1ZnRM+I7MIPp9Njzyfo9m9/qv3vS8mYT0lhhM8CeMBvqMKIL2FXF2+t24gvihS5L3PNXa9UTJvvUrsDrxUnPI92Eq1PeTh0z1iVQO964ANvI3DkzwSHTY9WdrrPSwUBD5pRji+tUnmvWp00LzfJ3o9yRzQPBxGtrtYSLU8Kz2mPFkVm719p06+","b":"kDwrvg=="}],"head":{"input":12,"output":1,"k":1,"d":1,"w":"UxiGvv8aGj7woLW9xc7WPp7T9z7ylvE++fMMP+0i6z7F8Oe+BI2WPkVtzb4bNBc+","b":"1FJsPg=="},"mode":"fusion","strength":1.0};
  const {SIZE, ANGLES, RADIAL, FIRST, LAST, TAU, make, raster, wrap, median} = window.physicalGreenFeatures;
  const area=ANGLES*RADIAL;

  function floats(encoded) {
    const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));
    const view=new DataView(bytes.buffer);
    return Float32Array.from({length:bytes.length/4},(_,i)=>view.getFloat32(4*i,true));
  }
  function layer(raw) { return {...raw,w:floats(raw.w),b:floats(raw.b)}; }
  function sigmoid(x) {return 1/(1+Math.exp(-x));}
  function network(parameters) {
    return {...parameters, convs: parameters.layers.map(layer),
      angularConvs: parameters.angles.map(layer), head: layer(parameters.head)};
  }
  const priorNetwork = network(config);
  const apertureNetwork = network({"layers":[{"input":21,"output":12,"k":1,"d":1,"w":"woiTvdIugT626gg/yAS8PWnCar0P9IA9jW/3Pc+FsD6Me2A++HxIPmHETr7QVRO+kZjBvRFWmr79YhU+ZSz4Pdw8BL2kzN+9YdkvvsUTn7yjt6A9CjsIv0LuCb8gPs++5GtevoXdxDyhmlK/AgOjvmGB+r6uZV6+NyOLviqDWb7/R8U9zDl3u2G/dr7zBIW8NXTjPV/JOr4fiWW+6w7dvHnihb5NsR6+X4GVvZgKlzyScvA+GuWaPlXnpj2otes+MkiIPev0wjzkSwE+b8ZAPkCVYj4akac9TTWfvUINQD0JzR29Sku1PLpaPT70uKQ+u7PWvRw/872ewWU+zAlfPn9fhj5Kc2M+0j40PvZGID5lKXY+lQJWvQjcBbz06gy+PI13Pie5DL2vyag98FFnvcAqYL6pwoQ92/PrvHjJ1j0yb/I9XButvQ9BgD0mfNc9jUDNPYVjVrvRUNW9Q1cEPBu3HL6trx2+EaP8PSU8SrxwZya+AjhTPZU8bT5LcTi80nLLPPTrhz4NCk09nL00vooRHD6txxU+sjIjPsJ/772LjJc+r2gwPSPfQj6hqyk9bs1kvswEJD5KAAI+3PKXvuS/L754oK++FKgnPolwnTxNp1Y8XNSEPR5FSL1wJx2+5TCzvhxbGr2rI1Y9bvDSvmJ8374Z9NK9y2fUvp6ZDb+UHpK+dZBPPpObPD7Nmdu+wKfgvW5avb4FZBE+gkmovPWJM77JUjK+QuPrO2x1wb5GNkE9n7LJvRI1PL9Kiwe+8KwDv+H/dr3tPJe+jf5nPbQUN77Sy7C+TInrvepYEr59S7u97i/lvdiPtb1x94i+vweDvUVYFz6/EIs+wHjtPY3Ibz3Jncc9zQJgvRHPQT6htv09+4SePVpo6r1P1Kq9MXHDPcuKAj6m0KQ+MwL5vElVGL5TS9M+TuqIvuBOmT7QpFC8qfGfPpucUb65gAK+FqDqvWal1b3i55M8LsRnPt0b5b1Eeh0+8UJQvraM77zE3sS7qdg1PgNBFT7u0jG9lZhMPc2AjL6pcce94daVPNxZvj1muyM+tZZzvZufwz0AdRU+pG07vopcJrySNRc9jFPtPaZmzD2CJ7i9mmRJvUAXsr2Svzg9GSNuvx0GH7+0v/Y+4tSGvX6pYz4cHIm+M/gKv+9fV74DT4g+OTbnvVgCJL49K727kJjbPFkWwr3DML+9dhhtvblMar8mx0g9vFFRv3ZK4jvrz9E8V9ZZv1U9K7+jhn++a+kQvq/pxLpcQdC+pSBHvr3LBr8zVzG+oNLQPRCuOT0iCkq+qWaJO4mBfryi55w9at9qvRLt0L3VcOG+DQghPfB4/D0Do949","b":"XZpWPk1+Jj3PEjm+p3kyPnbSjz1U8GQ+6gORvMSOCz6iBWs9EP/Evdqkob05QCk+"},{"input":12,"output":12,"k":3,"d":1,"w":"yL6rvZMrxD2ekLk7hIibPVbDTrw2+YA98uWiPSba+bypn589Q/HtPdmFCz7h77I9W/BVPnJjKT7CKpc+Bcy/PYTYeD6zwTg+zJawPWmD9j2K59s9QecRvaqZfDxCzsQ7ZpDrPMX94z3hKpM9suQrvjtILL4+1y2+wiJhvbXNGr6T/SC+qf4Vvlmj8r283CC+bDh8PW1IFD3ybe89aK40vPJbBTyNURc9Z8LWPXRDczuCd9s8a4kyvDQVqjq28Ky9dtSbvKDzDDwADA29BTRFPYIqJ70CAwM+Kw0CPZ1qILwPTbM8ctyUPfD2Dz6kd0U+k/YuPqbCCz6w20Y+NmwXPrUczj2DIU4+hbNlPsgMYj4PSDY+umB9PQoWKz59RVQ+c4eMvR21c7s9MAK+nrFTvrOdVL6zDE2+VihZvpJiRr5tzHO+YNqmvSrsrL3LsbY9HdGNPWEGsD3pLMS9G9SKPfnIyb2SdT89aSFmvEYU9D1AfB682+W8Pkxmpj5S0JE+0v+pPimRnT4IlLI+iR2BPsuCVD4VoIA+J2bOPqJ/gT64sqI+RRrDPlT7hD6IKpY+ZfyjvV+CljyrWS69AY1svI93K71KbIs9x9eRPc8aKz3Pghg9TE0qPiTBQT7KUvM9gvb1Pb6fPj7jE44+azm/O19fCz6kddI96dKePST7wj3TOTE+7p0PPlvAmT06RnU+tIJfPaHphD2PJIo8mP7yOxY7pL1ZINK90SOrPSlwTL2I9fi83p0kvSUckL0ZSY09uHIGPoud2z3W25Q9nge7PfG1yj3IYfQ9jpfZPS9qkj0LWBW9eEzIPLkRo71VI888N496vIrKIz1LtXi92CfuPNqDIz2qzwq9tvYdPkVX5j2J9NQ9tpEHPkMThz3odS0+F5oCPeCPyD2Ww209sfxgu9ZsiD20Hfc8qksCPnabCj4JMRG9eyojveP8rT1d1GM9u/mNuwQIrL2ZmyK+ySRjPaaJZb0Venu9FWlcPXAXej1pga49TEaXvZW02DxQDqU8b5dlPTk387w4koW9vxvXvOimFLtLPw48ohxTPn21HD79UVA+sGefPhZ4Tj5I0o0+Ce5jPrxSRz5Fn2Y+++OXPjbLiT63cmw+Mbm/PhQTuD6pALo+lIxBPiKZRz6K/0k+Svq/vPh6gL1EgOy9gL8rvNNejb3wZRU9XrKhvAZzrzpQh+K9KgN+Pjtonz5UcGY+Wm1oPlGlgD4+HBw+wKPVPWtctD1+Ctg9hjs/Pq/RYD6BO4I+yp/bPVFFQj5d3Ok9EN6gPXJq8jwGDAM+xFl0PchMxD1ovpu9dQmWux+VGTzm7CS9w2hnu4uSNj1lORq8jiXDPVx2ZDxx3vY9cpO8PSa9Sz2C5Oo8YcXqPMa8lz3RlQs+517tveUL0zxzQjo9i5F5PBy5Hr0MKdC8qS8WPZKSHj40axU+dAQ+PqnzSz4jJIY9ceNBPlY8Az6WJko+cX8XPl/C1D2rvm0+Qf43PQrlE72we2S9GBbfPGwrbjxhUPM96DVyPbi+Tj2B1ge98hIpPTu3sTwsmYS8MM5Tvd2okDzU/Do6UHrbvLNAKT0Yl/m8NyTFPTz/U71IUCq85XJAvZLLFL31Q809Ue8jPjnJED4KrxQ+S5VUPqLmaD5G5Ow9t4w0Pn8nnD6kV0c+L8pCPjpDNT4zb6E+b0S5Po+hoT66wIw+xSSpPg+1dj7Uqo4+60yLPs5Ioz6Ip44+BCtoPvWzsz35+UI+wZxePktTbj51i08+VfBcPiwoxj0SBQ0+qGHivZNU572sd/i9TzgSvgH4vL1T7ye9G/uaO2Z8M76li329lF7RvYsDIr5CInm+MVrzvXez1b244ve9nCo7vhhTQr7F8Va+T7Q/PiLSIj7GFz8+gjglPid0tz1VrYA8LrboPYuoSz2+DBw+/afuvfk2jr3qoTe+jm0UveNPir3r08q7XinnvbGvoL2wHOq8FrAyPj3EFD4MM/I9wiJaPuLdsz3DOAE+U2rPPUKbXT7Lks49OhJKvAwZcj1lLU2811HgvBGEkL3rZR6+w60cvptGyr3x/Lu9ArQAPg9hFT7HWyY+eAu/PQ0Cwz0ZST4+WkeYPZYAxT3AK+A9KbGrPfXzkj0z2ns+f2gKPptfGj7E4SA+6cQ0PtI8kj2CjT4+PIDhPdD2+T3YXKA9XNJqPbgSJD3h55S9ULTivPlgHr2vaIC9wEMzvprjXr5DBYC+WPSjvgQ4j76rPTW+1rqQvkKzj74RYFK+/vhVvhF0kb5bpwi+/485vvH2gb6kGIK+jMNqvmB7kr4ayUy+KIOavXVuhT1ui5W9aBC/O8mAyj2c9Iu9H/YKvNjxJTyrv1g8v/ElPbMVyj0+8KQ9LKoAvf8bsDy1+1c9xZHdPHC4mTyV5ZE95MAhPCPaAD2rxLC9yXArvP0fVL2hAMi9FF5lPKFn97qwqx29XU0sveZjEz2Q3Ss9AmdMvSGXYz2ep4E9s8s4PEAg3Lptaa299bOMvILCMz1goQQ9P+S6vartI71+2fg7BU3nvVyb6jy2b0C9ShyBvT+AO7sfbdm8lrzWvGvHuTyNav88h8MxvQYZpLtQBTe9D1xdPY6Amz19CjW9nGzgPODAMj2shoC9Ef9jO4dPJD2K96G9A/R9vaC+hT1xhhE96sAOPfiX5bxKcNe8eZ+PvYlBjb2uweG8F0+CPBGOCLxMmMi9I7XVvUBqw700tIa9K/86PJtXCr35vPU8qxT+vTKhAT3D5Go9fy4SPQA0QL2KMAY9ZwLuvaqoYTz2HXu9nAmfPdio3Tw7l5C9OceOvHv4ib3JKCm8069bvb1Si70IqRw9jFKbvZrnB7sbPVe9H/advcehZjtnEwu9+XWivYPB3DxwWei91WLOvCRJVb6ckz++qXpmvPjMSb2jxTi9QnwOPTYAmb3f5/88oJKSPsoAJz5FITw+kwSgPoSfbD4EenI+FzVZPSoTJz5GGls9kJpmPnxEBz7UMw8+JsfMPT28KD5iBVE9IcS8PVhGuj1NKzA+h25FO8I+hjywUIW9aWxAPaJh1Dz588G9yU3BPeir57vImWG9aEcoPraNCj5YBBc+DFnqPWkuID5/Jjc+oVhZPNVvuz3R+Fs9D0bQvCVelL18Hfm92dYhPPoWhz3SrRU9IsqtPVxucDqvGIg9SkjJPAUluD2VMUM9Jw8qPq7vBz5OqkA+kYFVPukHZj47PAw+x1KjPcKl6Dz9L3Y9e/h0PMLbzj3JG0G7hYhAPDlybb3xkuM9VBccvmnUz71o6J+9ATUMvlW+Ir5lgqu9o4+FvWoWe7wRiJy9pmiIvYQ21z3DnVq9JvTkPWgS9j05sys8PaxDPc04ybxSpgU+UDNIPU92xj2caGg+gLsnPjfAUz6UZ6k+LbJqPtlNPT4jXU4+C5M8PiG9az6cuno+RjOqPlcniT7HKFo+T2JWPnqWQD4S0Kw+NK+pPE1lQz1VbFc9+oJYPWArBj3jurO98uGTuyw+ir2VZK296liePUCbkD39/G095wo7PWqsuD0UVoO9gXfIvIgag71C8Km9G+mivSrXBj2M7Xo9+P9NvQAaYjuov/s8SYruvLbiiruCu6g8kty8vfSICL1QREY9s9yevSViDzz/c9O9+Uq6vNV0Zz2D1L+9LIAjvfuL2zx7D/g8LzIQvYNZybty3tw8W0xqu2gvfj0W4Du9v789vY0wvzs2Cb+9ZUbVPGV3Bz0rjbW8IWOkvXtJT73be6m97ZC/vSKdMj2xcVc9pdhzve4Hkb365bI9fH+EPQUM/7xTgRc9jVSDPXhmi70WIW896+fLvEMYB7pJPi69ICniu2r5m72rzwG9r3N8va0Dor2SBs+8QuvHvO5XvDzosAm9vdJ2Pe9xtzxJI+M8heDovKxANT33WgO9KqmjvSLpabteoBy9/7zvPBillb2WxZU9K4++PIZNr72qfQm9ZMY5vQiDkbxiZWs9bSfHPH2tgr0+WoY9WrViPdVegD2mJqy9EIi4vbhZqr3iX6293qZQPXDtcTwPYFC8aUosvjp9xr3xKtK8R6E0vkz3672QeEi9ppONvT5k270m9TG7BGhoPiq8Wz4Mhyc+sqpIPo0vBD6Na40+70ljPUmHMT62+rk9NFu0PbKoOD7BGAE+J9gSPtsXtT30wDs+o6dFPieVFD6u1cM9EDdkPOxTVL0xxIW8NnUJvP5d9DwY83i8LLBAPb2m4rlw4dO8BFjmPFnCsDx8lxo9JT6lPeVnED5qIPc91J4kO4qftD2xLgU+ARYhvUPj/73v1C68QQ1dvX7adb0Rve46sR1wPOeA5z0AiWy9UWmaPWh5dD2wPoo7RMk7Pih1Dz4wf449QK9GPu7mLj6mscw9o/aZPHTSCz5mirk9cMyWPfDLiD2CtcA9WUHSvMJiCD7Szfw9l4RBvvvQwLzLDxe+LhPcvPcYE76BQR++k93VvUx4Db438iy+mpeIPU+YQzwutGo90AbQPZdMYD09uVS9mbOEPW7AvD3K+es7BLM7PqveRj6i9pc9du6NPlgVnD4yxCU+z8JOPinoAT4XlCc+bFSPPi3KKz4LW30+dO54PmvhqT7ukkM+K79BPkO8bT7CeHs+mdXpvPJf9Tw2FKw8hG9SPKiYab1ecIU9NyKuPRJQKr0rR748FAKBvYvVir1i2Qo99RqUvVjl07yGwfw86CPZvDdKeL2MJps9LVJYvXvSvDwkJdA8d02hPadH1710mNy9ZcqKPCCYrr3QJJS9p0N9vGHRhLzwzV68kT6EPRNtar3w/cy9qoNMvQx4oDxndaA9cdtGPDXmqD3Ek/g845ifvBmIsryc/0q8hkizvUrJxLtPSps9OohZvZPagT0LOz28Fg9kO3h3xL3nofO8AK2OPU+i6zxP+Jq9FSw5vTRJaD2Bufy8ByiNvU55Rb2hpWu9kxb5vB2fqjla2jG9kFyNPNmrlj3c8w68YsuPvZdNv73vony9UCQ2vHClgDvLZI28bA7IvaOip71fXzK8/zAOPXxP2b2nqxG97y31vEEggj1y9Ds9vj6svYHhj72MlIG9khp2PFb4jTyE6Cy8pdcVPbH3mj1Tg2270gfbvHzDzby7gka9kzh7PMCYmD2wU0G96jRRPBhBJb0G4qY9nOKWPW/p3L26zo699L+JvYcjlD0W0Ay93lMCPbtVlzo7jQQ9mdIOvpn6rL2Gko29oNGkOlp/HL2FEfq8RH76PIHVVr3aCjY94IE4PnpXJz5hmCg+deyGPp7JMj7l+Zc+di8lPovfOT5OGlQ+RqIAPjqOZD0Zakc+8692Ppx0Nj6VKB4+pCaaPTykxz2WqDo+Ca+qPDM6nr03db09DtClvS1zQzsh/Zy8t4fBu5nryLxfwIw9ZLucPZK6qj1yd6k9PdnbPHLW8zzFBB8+OmtJPfKRsT0LoO09/q06vTU3FL7bGrG8Wb6cPcRBPD1Qj8C7L2SXPXTA8z14NEs6tchFPColNz1ERoy80kPNPeN+TD7lA1k+Bi+aPaIkMj6eYkU+vMoMvWkbNj1OglW8X0JNPFU6IT4m/Qy89UAcPbvEIj2rJ+w9jVsrvjmBML2/p6O993QHvgwsg70bORm+rmrMvXkhArwFDq690j79PBcAlz1snb28lVG0vIS7iT0kqXw8x7z5PXACrD0I1Ym8dQDHPY+lLD6UC7Y9WHWAPkTDeD7mR54+L6oGPiBLnD5OPyM+eOZAPu0gZD6SL68+UyOgPiYbyT5V2Ko+K6mjPuEDiz5O25s+P/wCvS0Mp718LxW+skN4vbiyHL6gJJK9iqInvfJnCzzruui8OQ+fvBWOwzxtT+o8sJRJPonyQz5+5i8+XOQuPlCejT4HgIs+D14qPlsazT0r1to95EU/Pop3Zj65uDo+cH+3Pd12nz2UrVI+Nm5YPXPa2z3o7ts93oD2Pb8P1z023Ho99PuIPU4JGzw7esE8G8nePVNsBzwCY9s9oV3oPeWvDj4Tiy68o+cCPGwTJT7SmhA+x0s/vjdgpL1kLSm+k0QIu4tOf7sO2gy+2/wwvdZViz3pjrG84VMYvm8EO77M0Ee+dS2JPdUivD3W2B687GZPPlxAlD18lCc+fdOfvcLQq7ve0nw9Drq6PTlL4zw50oA9oAU4PdQMOzxeRoo9WqAZvUnI+b2ipyy+hdQzvvmn+b0YBcy84gO2PGi/lr1wXQC+PmRsPK8Zor09yCo9ChC0vI22yjzIyw48d10SPYpAQr0Trbg9UrcfPbRZX72igY+8SG4QPhzZaT6KqZI+1sitPduQkD5T1xE+5e9ePtwCVD5kVGQ+hju9Pvttmz5r1Ww+sPlePqGWiD63cIM+PNtEvTHrfbxBD1m9PqPOvNCbpzv9Yh++7kEAvuEbIL7Fdt69q+fuPaOvDD1YjfA95mDrPcT+sT0pj1c+ZvUQPsv9gT6y4DQ+10kdPjZguz0QyyU+V7PJPdii/z3uAHM+KzuCPR78KD6yWtA9ROOXPVMqoT2aMJ88sWeWvfcL0zrMR149HvzYPfW0W70wRi+9AHOOPUpu1j1BMYo9S/I8PXR4Pz7BIyM+N60KPktltTy3/gI+PyO0vAW6o70Ktrq7ClZpPX/AbD1oXL+9LSp1vXGdIb0Bs4w9c1XHPHHraL0Jl769SgCYPX4UBj6f1rw9SJErPkTNoz0CESo+uR4WvDrVPT2Z9vM9WqgyPRrNEj2rCes83zQCPgc7xz1GbNc9ehk1vsghL74CLBC+2pISvi7wU77yiSG+SSCnvSTqKb7dMqi9Wil/PCfRvj3+9TI9nyU2vWr6p7vQKA29k7XPPeGeUT35D/E96wroPH38FT7ORgY+8YoUPuysMD4+RSk+if4pPg0cFT4dHPo9cMBMPhnkCT5bBw0+J4+FPom+aj7BaFg+3PyPPmXUrz5Ra08+","b":"joCCPQtVCb0LXUC9zGAkPg0F1r1nMws89gskvaYYrj23b8O91urOvC2sEr38i4o9"},{"input":12,"output":12,"k":3,"d":2,"w":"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","b":"Nq/BPXJKML2FexE+afPhPbsgfL0doaw9T/7VPU1srz2AW9a9Wc+TvenlRr3/a549"}],"angles":[{"input":24,"output":12,"k":7,"d":2,"w":"lAJRvlKrKr4UHKC9poIbvuHvYr6plFu+ezUKvl1/mb0KuVO9inorvVh2Yz0IsNE775SJvUslAb1GLFq+uxSwvY/OEL6SVka++uQVvtL1Pb2onz+9LqRUPQTJLL1LEq093tGQPbbT0zzcvE89bfpGvW6nzLy3Tj094RFoveDYDzzOwAC80/hOvUjhNT3tTxy8ucXQPURx3z2acNm765fZPek0TT1TkJk7Us8qPQEskj0OIwU9krmevOWTwrz7uBM9RKhxPcYpZj3G8h09RxyUPR5/N71HvsS8J4zDvEvrQDwd5A+9HZZVvfRaMr3j0F096zzluyluqzxK5VU9+0vDPD/i7btnq4+8NzC9vJdQjL3lD8y88kIkvSKO1LxAlVM7WVQ/PfPKXD0V8Y69ASekveU0I70tBuA9Ym+fPoQPbD62BHw+YlxxPgRWIj53hU0+b9LevZhpyrwo9qq9gRjxvEujR70jDA2+kTLOPHl+Nr0hGF49T3zdvPbY2TwCw4E8abrQO+kOYbxxEQW+UulOvS4cDr7ymga+nlIQO5aMmrsj50i9EgUjvWdaB71ecUu9vC7ZvHsXUTxuD468H979vC1YYjzHFyU96DWbu9EIGz0MKVQ9c1LNvOBeJD29mfM8CVNYvYH/nLzZDlA9nN07vXcM6Ltgdqc9Pw36vFUaAD3QGnm92pqNvQYPKbsG1g87YQNWPdalbL07c2o8fnvsPI1xTTwOQLO839aCvQHQZz1x4688DxZvPVayTL1igjK9lnS+PC71Fr1/LJi8ieehvc7hjz3n/9O8iviJOl6HCjzwuhg9boKwvYhi+7yxVAQ9ozwkvUJUhbysu6u9b6TpPHySk70Ely4+vrWSPib7nz4lOZQ+lEQ7PmVrbT4UD4g+6ERLvhhENL51Hfe9y/soPcSosz0g+Nk8d2s2veu8rTwOCYQ9BBF2vf8dj71rm1q7G7GEPa0yYr0acUK+a3obviYgSL2Nv167+zYDPrBnpLywhbM8BqaPvCB0A77V/UQ9jt/WPVZf1j2A2J49jyqJvcry9zwLz/u8iaWCPbk8gL15YXc9kFgFPFdc9TxNnQ++3UkXPGyAJbzCN7E9sG3LtxaZ3T2niJi9S+kDvbtc+LwyEzQ8F0nOvBwVObynMLq8MuoIvDoT0r0dGoO8c6nivMC9BD3GdFI8fKCwPQwpir0eZD29UZqVPIY+lr3MOD49SuiRvVdrkjxX5IE7v1o+PSXVMb1nBoi9V8aQPKmpb72PkTE8fKqpOrzg5DyysUQ9g149vemTxTy1q3Q9q6GYPcPmYT2iUw0+qiYUPuzQHD5v+Xk+ir1IPjDzFT1zF9U8FtG8PR1UtDwjpFw9n4mEPRN8yzzkuEW90WPcvbTP4LwOYIq9ZGILPdVUOj18iYW9M9OLvX5V9zy4/Qs+MH9zPdq18D3rk8I9XnApvduaJj2cxFu9sFEtvp6vH77Mksc8UkuUPb0trD0PGSQ9yT/ROoaPfT1p6US8uUbkO1b2lj3Xao29wHivPFlQXrzl0Bq+4ioRvl1Bzjy1/CE9puqxPYC84zyFjBA+yIi5vbPtrb3vTuu93c82vaJ4MLocAwg9urecPBQVAb0lWIS8FS+0vXUKSjwgWgI+1gmNPYcj2DwDE2U8mN9LPUaowTwkLu48W0EFPU77F7wyH1u9tP45PW3aeL1fAGa9OsEkvaU+Ur15c489Np8cvbBWYrugcJe9Ztx5vf/BPb2TkdK8pmGQvVKuEbwoOQw+AbOaPDnlID4+CmM930RtvARYML2EYvO9xYkVPiS8BD6ch2o98F8LPiEM6z0ai3I9B8kOPoB8gD1OKjG90do+PbPvnzy2c4O9fO9jPBgair1eKuI8SqwbPabYyT1lfBM+u5AYPkp64j1xKxE+QgypPUR9aD1nhdq8xI2SPbLdHT3iM7O8dRbBPUUydb37Cko7/45ePIb+Mj0IJAW9VNWSvLgJUj3ncoc9de7tvBnCKj1cVGw9cW6uPBQcjD2iquY9N1ylPQY1xz3G2h09Z59VvKdBBj0QjnK7fhVkPRP5YzzvEOQ9FholPVVbxrzPcsY9tEWtO+dMgT0Wz7a86p+SPW3wmbw6GQO9e0o/vXDBgb22Mls9MtczO9zkezwsL4M9bRE+vGl8kryXtzc9XMewvBZh/ruBbQC85RJ2PSALKT02FYm9RXMaPbC1Qb1cTj+9LbBpveWsoL2/cXS9Zis9vWblKL2fvOm8G9bOvP0pXz1R49w9WFCJPRm6Fb1cHaQ9kIegPP/Ngb1r4My8St2JvKY0hj3dOps9iJJpu8OalT04w4U9SVwHvXGaxj0jmqc94qmPuxC8sz3JF/S8pdDgPZ/l3D28tQE+Ib04Pcp0jD0S9XA8rEvTPARkmr2/GW09yNmvOy/2Bz36v/O8X7EbvWueF71ESZ4926LKPeTsjTuWFIY9nMfNPZeilD06bwE+xHNWPUJhoz1Rtw09WkVNPWD90T1xTvw8Vp0LPnLN2D3WMP89coWqPZJ04DsVVAg+24raPYMkGj7MYBO8zvaOvfzUQD3C1mm9xoWfPL6/XL29hy48o3S+vcyAqrsGeLE8m5YXPaVAoLwcnJw9TlLFvA+AEL0+cCA7ts00vVPmK711b/E8xyiDvX6LlL3vG+O9NLb3vUHEML69HtK9TPtBvorRK748UT++7+vZPc0d7D14ThE9tgoYPndcGT53oSY+7mgQPuqQCD1e7Ie9VHdMvACh1blZ+pS8QTy3u806jT3UnrY9zNNfPS3sqj2Rgvw96W8aPgQLjj06SgA+M+/RPZHMfD1bUwW9sQzyvMw/mzyph9M9hOC2PcwdALxT8mY9nqYCO7IDrzx8xAy9a8+kvOMWvbtJaMK8NihBvaobY71NIpw86uegvOoDXrwhfHY9OjqDPbcQTDymC0882GmiPcALYD3ia4o9zx2KPDCrEz6Lrc89vQ+GvEcvkz02Zhi7UC0YPSeU7j0o9Ji9A5jbvD39Lzysqic8mVywvBeqtTyP+1S9dS5sPWjFmbzqdjm9oeyIvbmT5DlSSb686ztaPFjOf73Yb387pn+ZPbNUrj3IXV+9LfRfvWaLAj1vZrM9ZtHGvMepYr1ziYa91b8yPVggm72jmoE7+NmUPJEgEb1t7Ie9bM3juyuUXjyHiLU9wnspPItc7LyPNDM9J1SPPRZcOTzBaDS9+CSQPdarQb3y6kw954lqPV0JKL3FR089OxkjPQVfTLzkhAU90hzNPbxB4z01fs49PW6+PXh/zD3u5B0+SCDhPASdfr32L9k8PK4nPUMmYLwwQ4g8ropcPG7haL1Y4aw9O5pWPV5cnzsiTro9DnMHPcrfIz0+h368ZFP/PcjnCj6VxiI9gWsiPth+AT7vg+s9F+DQPRxHiz270sU9kD8EPsb73z0vNRo9Q08PPq4VhDx9PqI8WW7/PEGwXD0s6xw97mYWukY9lT053xk9acGfvfQ6MD0ACgU9GAaQvbZgoD1AYqq8uOrWPbAPiL3PMps9xiUkvKLRVrwgL7s8PK+0Pfv2lry9wXu9thf9vXKjG758kPG9lidJvnTjQb70B8e9/qvDvV0ENb5watS9eexCvmN6Er6pKsa9Ae1kvh/jr7qs06y6NbUdvXU3RD31z6Y8WHRIvFhR1jx0Pm++4NNzvkZ5YL7wS0e+ANM2vu6qO74dSAi+6tqAvJcjcT2RrJM9t4ikvDr91jz68z89GzW9PPK2hD2/3Zq9uStFPVHeDr2lwmc74OB/PQUJZ73hq4w77IncvOq7Qjs7VoO9CihMPbWs7TwyqB29OoMQPJuF6rwUSyG8TU3Ju91Alb2YVrC7XVJkPQymhj1fUdY8a6RvvSEIbz2aaay8lZQrPVooaL3nq3y9sBH9OoXLfryvFJg8MF18PVnRgz2r8Nk8EGpevY9MY71xDMi8HYvbvPS1ALxjDNa9aeZtvfjjfz0d7bI84srnPOhXX7zUJI88gWEnPeJAIT3NeZM+iPxePpdvgD49AIY+WdR4PlfHSD6QAxk+c/DMvaeDL7slI7070v3DulZw2b1/FY69eES+vJcsmL3pOFW9JElZvQfFrzwXvnO9xbQlPa95cD1GRLG87TMIva552r3SW/G9Cbu+vbgWBr4BsBW+/ejxPHWIMb0Tnlk844CfvWftqby/1uA8iAqEvGJ5Nb3EXUm9sjNMPWHAJT0kMDA9fHQLPT9Wjb2OHzA7WWTkvCil3DwgEXU9N8nIu++3FTxW9p29/YQOPcIdlj1hOKA7LjsJPM79Hr31yEE9TH+gvAZ+Crw8mGS90J1qvBLn9bzbDtQ8KkgNuydhGjyHHLI88lc8vQU2BDxHowQ9VslIvXJrRb2CxZs9sagzPGdElr1a3tw8qp8gvaO2rrwuyDo9cYMivUuBgb2+blC9LFoFvWabOr1ttT08rcrVO83Vjr1f3Jk+T3eqPp+cmz6k5KY+K9yaPgwyRj54xRU+d72aPUkSWD4+nDI+z2gVvnJppb6Sfcq9Xai6vblfij3v99C8lxYevbegDL3DXky9pDAHPVEFSD3PHmY97zqTPca6Kj48LA2+3k1yviIrUb6gAIq9cNM5PXDan7t7h7A9BNhsPenSl72zoT69PSKCPGoV1rxFvO67kLmKvQNDjT2kv0o95c5rPXjYz7y/CQU9qzAYvIZUMD15JgC9FowRvP4SLL0kApq9s+m2PZNCLL3k7De9haKgPLh4C7u9SWE85x+RvXyhCr1Y3xs78G+OPS3Egb04Pt08cEWpvay8sr1/uBq9RTl6vXo1gb3XHUg92O9WvYvmhz3Ypg88eohqPQPwj72tVDK9GzNyvc4UNz1056S9HESvvaRJ8rzyp409Or0tva8XATx/Jsk76mpsvdQYdz1EUfc++gThPgdN1D6uw3U+l5wgPqImury0rw++1leRPqtGqD5aCLo+gE6NPVL93bz0zae9ILjKvTEqH72OAIG9NF8uvcW3gL1JrlK9bXyOPcPZ8LwxJXk+yrajPueZjT7Ksig+B5ipPMTtgz14rRI9rSycvHAuwbpxHEa9Uq0RvRLfyr3T/FW9C1XZPB/6S72/2ZK9qBVWPcBoDbx592K9b9RWPEIwTT3q9Ko91LI1vQdRKL3L9R28lhwIvVDp1DejeOq9DmFIvL38xbwhMDa9bD67vbFPpjyPvwm+2HkGvlc0Pj2w0nS97HSevVgCu712xam7/OS6O/dyrjyxDJa854VSvbMBhDxtQOU7YO06vZJAdT1lWT+9uKMNvTAuiDxbPA+8fkyvPMP+PLxvFfK8dWiavb3gmb3uV+w8n6nmvNONqrxZs3q9P3q9vPNWib3tahk/jVEWP0WD8j6El14+FjlFPWOg/b2vaUq+iqEOPm70dj1xlxs+g5vGPUPM0j2Vuxk+lTzdPTflTj2R8Bc9GgoYvPcJ9TwuvIs9V31TvWhIO7x5Www8CkU+PXuK+D3sdKA93QfqPTNUBj6NmRM9GWDIPSVxYT0PjF299Gm2vLocQj0eR/M8f5LfPPviYDwLtic9VC/qPOoIbj2hb5S77gE+vYskez0VvMO8VUivPctlnjsmvwW9xeSfvDwpN72HfYG9rmx9PMGMH70VsZe8PvjJOzG+Hj2Y4e68B+CVPVu2eD257C+5dCcFPMjLWr25mC89NfkjPYVQkj170Cu9gpo/vaVZhz3+2Qi9U0yTPNXGfj1QAQg9vcGZvaq5ob30TKm9/DLUPJzCCz38riS8IAGcPRDeF72k/3K9z1Z5Pd3/TrpDNqO93L8JPOUK6DzbvhU+hnBFPoX+KT7Czpw940C6PQx1Zj4GRGM+lWVRPbj2AT1biR49XYjHPbi1gD1LOr48hTFmPXhFK7yGvlC9RAcuva1KZD3J5oo9ElOIvUkT+7yW7Og8tsM+vW7vUz0VABm96koJvX1vI7xE1sM9AeblPeB5bT2QhxI+yMYKPmzWn7ybVzk83juUPYfjwbxA1og95LAiveDLGT0Ji/W8gkNxPfHgcD2U7Ik8exXxPb/S/j0quuY9KbeKu4P/CDwRrZo9gL5UPXKU9T01POE97BQgO/9q4j3kq389bLZhPQsTSj2yM++776h0PBjAXj2xvsg9xkkfvOKkWTy8hD494p3guxBwAj33Wgs9XbYvPfG2kL1PZJQ9AemAPWRgEj0XWJ88j1GlOxTagzyNQhw93YTYPZa2fb2D4DS99jihPJxwDz2GGDi9D4u4vOqzor2Onoe9MBqQvUQylz2QGjO8NamJPC+kSb373aO8sVyIvYkRAr6Ckq28R6c2vcS54D0xg4I8lU7CPe2ErrxLdMu8Fn8KvRg5BD0Uxho87ZeKu7nFkj0MA7i9ILIuvNDu2r3r43e9MQqSvRc1obx+0r87/LadvCo6mD2WO4s9xAsvPSK8ezwxxTK8ZCJ7OjiXXL3PNwS8bzCIve6Ser1KfoO9YclUPaRRjryQpUU9jAygPSXcBr3Eype7CduYvbu5hz2ZH0g7pM7vvMqReb0GHm69sa0+PUVGAD24usI8XiymPfJMKT1tbBi9oiEVvYe7jj16+mO9HfRpvdDOg7uhD1e6fCf0vGH0Yr0yW4A9obZAPfTulruY9T68cbCPPERKpr3AH2y9Kt4WPANiPT0KhBm9WSeYPQ2mY73oDGa97VCLPBhYmD3eKG29x0NdPXTTlry9IoQ+d/m4PsD+xD6og98+5G/7PqG3/j5Q3P4+wYcAvb+hizxKRAs9v0dhPu/0cT4Iu5Y+HbCFPn17OL0NPWo82ejZvNzShT1kCCC97pEpvbqr4jxVQig9vyg5PClQ5j2jRO090QVsPufKUT5UFHo+5aqKvEeGPr3muLy9HoKXvLtmZry2cya9EPEsvYPQKz2c4ok9VVyFPft9t7tES5U9nCyCvSooUj2u3ym9DMDsPLz0q73Svui9tDALvgIqijxTZuI7wP2yPWCdQL3FJEs9m/cdvevIn72KXIK8kY1YvP5iCz2rrpk89K9mvGoLM70LJQe+jc5jvUU2PL0FxBS9IwoSPQWIOD1uVos9ACNavY0rNL09Kww8g9rlPEurKT0h/cY87jiWPelkMTzMDNK8WG2XPa74RL0RdD89sXtEu8mjTz1DY0o9A2OUvZ/gvrxXc/s9UZyoPmj6tD6xdeU+dPPhPoKV3D58ie0+l7USvjAFp737pfq9io5RvnylL77sCuW8pukrvpDnK707cjQ8KMCEPdpqDz2f9Pg84q9JvX1jdr1Xae+852jlvaCynb2oW4i9LbkWvhZBhb1xJOq8lMmLvJGZgD1yU+S8CpOUPZrFlD2ZqRM9c9kOPAIsIr0LWDc9hrQCvSJAH7vBQFI7xdIKvdaMTT3+8EI8MDIGPd7lF7lbm169DiWKPbj+tjwRr/+7YNBOPQRWij1JSlc9iIIrPRds6jx9SxM9451CPbUxBTpFfoA9yqagPcxXUr0xKLK8IxQEvelGRrwayFQ9WJBNvfz467wdOdi8Ir8VvExNDD38NQW9ijqAPdoK3T0Q6WU9e5P5ORlcgT0yJjI8VygRPbhcLz1SOSe9v1WFvQXnW72TD7E8etdRva19RTsEGxo+U8H5PQuGIj4YtRg+dfgwPmoA9j0Jljw+Mp4PvKcxwTv19O692MpivSxxDb4gFAq+VuNkvanybz28Fts8G400u/CSDL2/dyC9yeoPPeUkuTrKZC695DPpPNS8cjtYXC+9P0ocvelQUzsmI/69FjvDOoFeHTzDSwi82TlKvTxZML2ngYW8c2KLPdbCQD3+Vzs9ykqdu39wFD3U0Ca97IZgPUQkkD3SYT49A/BSPbf/ir3oNjO9oGwRvTejGL1A36E9EuMXPY5ZXr0X6WO82OJRvTWmGz3FHae9H1RDveIf4rzKt+m8idWEPCCO97xwvFY8huvpu7Bq5DyoCxC9ld5yPbN3YjwzOGe90ny5PD5+L7285ja9/mEpPX+kvbwYjSI9g333PBcQvbwmAsK7tbxYvYF0lbxcvoa9D+4pvCbKIz0EM2c9BCyQvFNC47wGtV8+kQyNPgrTYT7vh+Q9SIMHPrQYgD6HKa4+NTybvEMaJr2iuBu9vAr6PAk9Sz2FtAe9FtQzvCxJ6DwkSY091W3BvEvbfr3ne1o96tOKvZPReD1xSPe9sdO5vQeoIL6EiD296wtzPQVaMb1oEcu8Vzc2vY++1TzNUhe6+jhqvGl5zLyIXcw9gCkovObNdT0PQjS7YlyXPdvSU70eU4Q9smcoPX2DbDud0pm8YzCDPKZcIL2uBcA9j+PCOzm8e7ylYok9GbDyvCtnfjxT1Ce9Z9VSPCcRejm6UBS87BmDvVEKhrw3w0K970LGPXPBiT1EILQ9rbg7PWcXQL27+Um7qxvmu1x6Kr2KzyA9PF/gvNYAOb1UYWK88G9evWzPhrwOQ3S9OT5GPYoVuj3Pdos87Hk3vauliD1irQ292k65PS/ObL3fYhS9aCKPu+rHCr3xdLA+pRLJPh6G3j6/FpM+/ZPAPpXhgT6/Tx0+N5pcPoK5RT5fb0E+jfgLPkm9UD48gB0+lWeiu4EYZz0sdGA9DkiPPeXhhzwdmQ89WE96vRGc8bwh82c+cbEkPkmdOT6jI5w9Zcv2Pe3kwD01ihw9ZFVyvbCej72s1ae9Pz8DPZ2RVj0BwAM9OB6HPKo1/zysSyi8XQL0O4v4AD2fRZo9v4uBvedlTL0sThC+bFttvY72+L2DDvC9en14PGdEk7x9sAM9vHipvef+kr0Hjcm9e7KxvUubhb2OPWY9vIuGPKzdWTqm14+9CUpwvSXmIL2QrpE5djkuvAycsrv3SY+8s0NjvYWRAjzOunc9OXkCPJ9wtbz2gLA8r+k2PeGfE72mH6C8DQj4vHqJpT0l10u8dfTivHzOIbzUy8q8ZDsVPV3hpz0GG/M8FQjHPNmES7oGVKw+eTOxPpUitD4MNpA+xzXGPvTSlT5n/V8+gfq8va3Rk733Psi9CzMIvvLSbzyZ5y+9GLsnPWZj4LwmbGu98cRcvSkmUr0Mq3K9xyItPSrsHD3ZT1i9qDcvPRmrLbygYge+L7bSvddD2LvQJDc9BGRgPTFCQz0yxKC8DISGvZK8iz2bfnu7kaEzPXXeczw9lG+9gQuKPY2s6LxKxpW9nDaHPeIHgr1Epps9AsqHPSpNeL2Iqug7aB3rvE/A27ufa+O8iFMvvSsDPT1eLM+8bd9YPa0SeT0vnYi8Mjckvf5SpLsLHqY96pZ9vc9t77zhyBU8FedJvaduhbwrrTI8Wt4svZfFar1XOKy8g/pavKGSnzvEvpA9zA6rvaZWdz2tiAo9gN12PZaDPD18Wno9YLNmO6vjjj0VXIa7gFyIvRm5K73hHTc9brSCPYM3bTyPkNY9Vg2QPrmtYj5+O5Q+KYatPseK2z4++dg+z8kcPsdZ/T33v8k9Lb4mPjcvOz5dRmA+IeQZPnGfDD2ryTC971VCvRhHiL35OI880AQIPaX52TwnCRA+fqKnPTSMUz5E/Tk+bDIkPv02UT4pIS0+QkrxPJiijL1jwBG+iIUCvmk2YL1YLWK8wM4pvagFtrqYApg9GT4jPRijgT3QC0A9SSGGvH63h726Gfq969HLvVGgkr0mw4K9Yl0wu8P3ozznYMe99hLNvfnepr1Q2ee8tIDmvJu1DL0w4MC8ijZkvdX9tzzpD+e9o4GAvVjx3L1d4/C9pMu0vYSRO7ybrpK9/2xhPUjck7zWeIi9RgcuPZS0NrzzfVS9Xibnu/pXwLww/rC8dHlkPEr5SjwK/1o8XKY3PXzadz05kO+8wVweu6U/jjzH3ZW8tahXvP4djL13wB490Q3cPXRI4D0K6Vo+VdrOPolUuT7RPbo+tfsRvrSdmL3O+CO+691JvkIF171NnsC9rm/hvSTbjzyS9iy9fQAHvSmG+bx+cZu9WzhCuxqkFz04gBm+1kAsvkdPj73NuvS9Bp4yvlAhnr0C5lC+5wtmvXpHGr34dpK9t70ZPV2bE7wFJj68CrKzPadBVb2wDSm827sGPeBWmb3+mJC9ApZaPH55qL28SwM+M2MXPRAylz0nd4I91iKyOwVXzz1xlgM82V7VPS3DvbxNZ+M8knbbPP2sVT1ctjy9w2gzPFyOkTy4Tkk9xAsKu8oD17w0fAm6BSaEu/Z35TzBXIq9lXSKPCswbDyNs0M9JcUuPclyv7zdHZE9R40gPVpnfL3+AaS9OWqDvfmEpL0NS4K81hxUvVtNHj3W3wG9lOZmOsr21Lz4JwY8H13SvIqbpr0UN0E+tcEoPk1bOz5wiEg+jqIaPk1cXj7t7bU99vaWvPSNCL5WbhO+NZXgvVBeDr2VsCq7TeNHvYV77jyWtLM8BzyQvELnk70JW5Y9cRhYvaqmlL26fa+9janzvboR1b0hqFy9T8ugvUi1Eb79HkK+nOyHvVRYDr1Ber697xslvVddur0eEyu9E96CvS0pb70HDms96yCvvRGFXr31IIM9HUPqON03Zz0+Wxk9KjtXPUOGOLyEjSA8PITDPa6fqT0qbtQ7/dc4vLYKMrwd5bI8uAmqvUbCJr3fDzE9tBNGvQzXjz3gt8k8nHWQvVIMET1Opts8UMY7PUKXibzfLM+7jgpNvbDL3rxnx4O8aNNZPDQ+Yr1rrku98roCPSTsl70k0aS9DF0GPcHOvrqqqFq9feV1vR6cVru7uS+9vR9dPGYxJz2LRTo9U2AtvYLbgDubC4Q+QvSjPg6wmD4nJaE+jnyEPrmdjD77vH8+","b":"DPtlvDhoEL0wW/E8loYBPSvTwb3HFeQ89myEPd7lsj1hmCO+6TzOPU62kD2Oex89"},{"input":12,"output":1,"k":5,"d":3,"w":"YT7Gvb8o7r24XI28Wc2qPcQxSbx9vDE93k0SPiT+5D3t8U69y9/YPLCdyj36slm9gp8SPgk86j1JDZ098v70PdABsT0xa/89wmeovQE2pD1GbaK9q410O5WjxL1LDsy9uPXYvbIRTD54tGs7JwNLve9sLD7BD0K9qAfePWX1jb3CUvQ9fYOCPSOhU7yWW4g9gc0EPca++zxB7ZS8B8A8PjoPKL1AEr28uOmpvTNR3zx0dLa7khzVPI6uHj5DCby76IoJPJVSlT0eNUy7Pf+hPTe5hL3h1+g9OuLkPWUm9Lz7gLU8AX8BvqrCAL4fDLa9","b":"0dnPvQ=="}],"head":{"input":12,"output":1,"k":1,"d":1,"w":"9W+qPoMP3T03OuY+l5q+vhEhZD5YAXG+eN79vl3GjL6DlKw8vCpEPn9gND5l/Ng+","b":"ys4KvQ=="},"arcRows":[7,29],"arcWeight":0.65,"pixel":0.34,"broadThreshold":0.48,"broadCoverage":0.76,"blend":0.65,"minimum":16});

  function conv2(source, conv) {
    const n=conv.k;
    const pad=n===1?0:conv.d;
    const pitch=ANGLES+2*pad;
    const core=pad?source.map(g => {
      const padded=new Float32Array(pitch*(RADIAL+2*pad));
      for (let r=0;r<RADIAL;r++) {
        const write=(r+pad)*pitch;
        const at=r*ANGLES;
        padded.set(g.subarray(at+ANGLES-pad,at+ANGLES),write);
        padded.set(g.subarray(at,at+ANGLES),write+pad);
        padded.set(g.subarray(at,at+pad),write+ANGLES+pad);
      }
      return padded;
    }):source;
    return Array.from({length:conv.output},(_,o)=>{
      const target=new Float64Array(area).fill(conv.b[o]);
      for(let c=0;c<conv.input;c++) {
        const weights=(o*conv.input+c)*n*n;
        const plane=core[c];
        if(n===1) {
          const w=conv.w[weights];
          for(let q=0;q<area;q++) target[q]+=plane[q]*w;
          continue;
        }
        const [a,b,d,e,f,g,h,i,j]=conv.w.subarray(weights,weights+9);
        for(let r=0;r<RADIAL;r++) {
          const r0=r*pitch,r1=r0+pad*pitch,r2=r1+pad*pitch;
          for(let p=0;p<ANGLES;p++) {
            const u=p,w=p+pad,z=w+pad;
            target[r*ANGLES+p]+=a*plane[r0+u]+b*plane[r0+w]+d*plane[r0+z]+
              e*plane[r1+u]+f*plane[r1+w]+g*plane[r1+z]+h*plane[r2+u]+i*plane[r2+w]+j*plane[r2+z];
          }
        }
      }
      return Float32Array.from(target,v=>Math.max(0,v));
    });
  }
  function along(source, convolution, relu) {
    const halfway=Math.floor(convolution.k/2);
    return Array.from({length:convolution.output},(_,o)=>Float32Array.from({length:ANGLES},(_,a)=>{
      let v=convolution.b[o];
      for(let c=0;c<convolution.input;c++) {
        const k=(o*convolution.input+c)*convolution.k;
        for(let j=0;j<convolution.k;j++) v+=source[c][wrap(a+(j-halfway)*convolution.d)]*convolution.w[k+j];
      }
      return relu?Math.max(0,v):v;
    }));
  }
  function model(source, settings) {
    const {convs, angularConvs, head, arcRows, arcWeight} = settings;
    let features=source;
    for(const c of convs) features=conv2(features,c);
    const range=arcRows;
    const maxima=[],means=[];
    for(const p of features) {
       const max=new Float32Array(ANGLES).fill(-Infinity);
       const mean=new Float32Array(ANGLES);
       for(let a=0;a<ANGLES;a++) {
          let sum=0;
          for(let r=range[0];r<range[1];r++) {
            const v=p[r*ANGLES+a];
            max[a]=Math.max(max[a],v);
            sum+=v;
          }
          mean[a]=sum/(range[1]-range[0]);
       }
       maxima.push(max);
       means.push(mean);
    }
    let stack=maxima.concat(means).map(p=>{
      const center=Math.fround(p.reduce((sum,v)=>sum+v,0)/ANGLES);
      return Float32Array.from(p,v=>v-center);
    });
    for(let j=0;j<angularConvs.length;j++) stack=along(stack,angularConvs[j],j+1<angularConvs.length);
    const angular=stack[0];
    const pixel=Float32Array.from({length:area},(_,p)=>{
      let v=head.b[0];
      for(let c=0;c<head.input;c++)v+=features[c][p]*head.w[c];
      return sigmoid(Math.fround(Math.fround(v)+Math.fround(arcWeight*angular[p%ANGLES])));
    });
    return {pixel,angular:Float32Array.from(angular,sigmoid)};
  }
  function optical(fields,mode) {
    const score=new Float32Array(area);
    for(let r=0;r<RADIAL;r++) {
      const d=FIRST+r*(LAST-FIRST)/(RADIAL-1);
      const rim=Math.exp(-(((d+3)/4.2)**2));
      const start=r*ANGLES;
      for(let a=0;a<ANGLES;a++) {
        const k=start+a;
        if(fields[12][k]>=.65 || fields[1][k]>=.78) continue;
        const relief=Math.max(0,fields[15][k]), trend=Math.max(0,fields[3][k]);
        const transverse=Math.abs(fields[5][k]);
        const shoulder=Math.min(Math.abs(fields[1][k]-fields[16][k]),Math.abs(fields[1][k]-fields[17][k]));
        const tangent=Math.abs(fields[9][k]);
        const raw=mode==="paired"
          ?.25*transverse+.18*trend+.29*relief+.15*shoulder+.09*Math.abs(fields[2][k])+.04*tangent
          :.15*transverse+.12*trend+.42*relief+.11*shoulder+.10*fields[8][k]+.10*tangent;
        score[k]=raw*rim*Math.max(0,1-2*Math.abs(fields[7][k]));
      }
      const central=median(score.subarray(start,start+ANGLES));
      for(let a=0;a<ANGLES;a++)score[start+a]-=.72*central;
    }
    const pixel=Float32Array.from(score,(v,k)=>{
      const a=k%ANGLES,r=k-a;
      return (2*v+score[r+wrap(a-1)]+score[r+wrap(a+1)])/4;
    });
    const arc=new Float32Array(ANGLES).fill(-Infinity);
    for(let k=0;k<pixel.length;k++)arc[k%ANGLES]=Math.max(arc[k%ANGLES],pixel[k]);
    const angular=Float32Array.from(arc,(_,a)=>{
      let value=0;
      for(let i=-3;i<=3;i++)value+=arc[wrap(a+i)];
      return value/7;
    });
    return {pixel,angular};
  }
  function removeSmall(mask, minimum) {
    const seen=new Uint8Array(mask.length);
    for(let i=0;i<mask.length;i++) {
      if(!mask[i] || seen[i])continue;
      const group=[i];seen[i]=1;
      for(let here=0;here<group.length;here++) {
        const q=group[here], x=q%SIZE, y=Math.floor(q/SIZE);
        for(let d=-1;d<=1;d++)for(let e=-1;e<=1;e++){
          if(x+d<0 || x+d>=SIZE || y+e<0 || y+e>=SIZE)continue;
          const t=q+d+e*SIZE;
          if(mask[t]&&!seen[t]){group.push(t);seen[t]=1;}
        }
      }
      if(group.length<minimum)for(const x of group)mask[x]=0;
    }
  }
  function tile(angle) {
    return Float32Array.from({length:area},(_,idx)=>angle[idx%ANGLES]);
  }
  function logit(p) {
    const q=Math.max(.0001,Math.min(.9999,p));
    return Math.log(q/(1-q));
  }
  window.optimizePhysicalGreen=function optimizePhysicalGreen({grey,size,cyan,fallback,guide,nativeGray,candidate,assignment=true}) {
    if(size!==SIZE || grey?.length!==SIZE*SIZE)return null;
    const g=make({grey,size,cyan,fallback,allowOffset:assignment});
    const mask=new Uint8Array(SIZE*SIZE);
    const packet=(reason,details={})=>({size:SIZE,mask,status:mask.some(Boolean)?"provisional":"review",
        diagnostics:{reason,...details}});
    if(!g)return packet("core_not_localized");
    const inference=model(g.fields,priorNetwork);
    let p=raster(g,inference.pixel);
    if(config.mode==="fusion") {
      const alternate=raster(g,optical(g.fields,"contrast").pixel);
      p=Float32Array.from(p,(v,i)=>v>0?
        sigmoid(logit(v)+config.strength*(alternate[i]-.025)/.026):0);
    }
    if (assignment) {
      // A widely supported wall needs a higher pixel threshold to avoid
      // drifting onto adjacent surfaces. Weak angles remain independent.
      const wall = raster(g, model(g.fields, apertureNetwork).pixel);
      const {blend, pixel, broadThreshold, broadCoverage, minimum} = apertureNetwork;
      const mixed = new Float32Array(mask.length);
      const bins = new Uint8Array(mask.length);
      const peak = new Float32Array(ANGLES);
      for (let i = 0; i < mask.length; i++) {
        if (g.protectedPin[i]) continue;
        const value = blend * wall[i] + (1 - blend) * p[i];
        if (!value) continue;
        mixed[i] = value;
        const dx = i % SIZE - g.cx, dy = Math.floor(i / SIZE) - g.cy;
        const angle = (Math.atan2(dy, dx) * ANGLES / TAU + ANGLES) % ANGLES;
        const bin = Math.floor(angle);
        bins[i] = bin;
        peak[bin] = Math.max(peak[bin], value);
      }
      const strongAngles = peak.reduce((sum, value, bin) => sum + Number(
        (value + peak[wrap(bin - 1)] + peak[wrap(bin + 1)]) / 3 >= .50), 0);
      const broad = strongAngles / ANGLES >= broadCoverage;
      const threshold = broad ? broadThreshold : pixel;
      for (let i = 0; i < mask.length; i++) mask[i] = Number(mixed[i] >= threshold);
      removeSmall(mask, minimum);
      const angles = new Uint8Array(ANGLES);
      let total = 0;
      for (let i = 0; i < mask.length; i++) {
        if (!mask[i]) continue;
        total++;
        angles[bins[i]] = 1;
      }
      const span = angles.reduce((sum, angle) => sum + angle, 0) / ANGLES;
      return packet(total ? "wall_segments" : "no_supported_connected_region",
        {candidates: total, span, strongSpan: strongAngles / ANGLES, threshold, protectedPixels: 0,
          ...(g.offCenterRecovery ? {offCenterRecovery: true} : {})});
    }
    const a=raster(g,tile(inference.angular));
    for(let i=0;i<mask.length;i++) mask[i]=Number(p[i]>=config.pixel&&a[i]>=config.arc);
    removeSmall(mask,config.rules.minimum_component);
    const angles=new Uint8Array(ANGLES);
    let total=0,protectedPixels=0;
    for(let i=0;i<mask.length;i++) {
      if (!mask[i])continue;
      total++;
      protectedPixels+=g.protectedPin[i];
      const dx=i%SIZE-g.cx,dy=Math.floor(i/SIZE)-g.cy;
      const angle=(Math.atan2(dy,dx)*ANGLES/TAU+ANGLES)%ANGLES;
      angles[Math.floor(angle)]=1;
    }
    const supported=angles.reduce((sum,x)=>sum+x,0);
    if(!total)return packet("no_supported_connected_region",{candidates:0, span:0, protectedPixels:0});
    if(total>config.rules.max_area*Math.PI*g.radius*g.radius||supported>config.rules.max_span*ANGLES) {
       const areaCap=config.rules.max_area*Math.PI*g.radius*g.radius;
       const split=window.greenTextureSegments.splitWide({mask,g,rawAngles:angles,areaCap,nativeGray,guide,candidate,gray:grey});
       if(split){
         mask.set(split.mask);
         return packet("directional_segments",{
           candidates:total, rawSpan:supported/ANGLES, span:split.span, gap:split.gap,
           protectedPixels:0, segments:split.segments
         });
       }
       mask.fill(0);
       return packet("ring_or_broad_fill_risk",{candidates:total,span:supported/ANGLES,protectedPixels});
    }
    return packet("localized_candidate",{candidates:total,span:supported/ANGLES,protectedPixels});
  };
})();

result.optimizePhysicalGreen=window.optimizePhysicalGreen;
})(window);


(() => {
  "use strict";
  const original=window.applyPhysicalReview;
  const settings={"layers":{"green":{"method":"green-independent","size":192}}};
  const modeNotes={green:"孔邊局部預測包含方向紋理檢查，候選仍可複核。",cyan:"擊針壓痕已套用灰階邊界校正。",drag:"拖痕依局部支持重新勾勒。",red:"端面沿原圖邊界局部微調。"};
  function keepStatus(layer, prior) {
    const status=layer.mask.some(Boolean) ? layer.status : "review";
    if (!layer.mask.some(Boolean) && prior.status==="review") return prior;
    return {...layer, status};
  }
  window.applyPhysicalReview=async (input, options={})=>{
    const raw=await original(input);
    const plans=settings.layers;
    const image=input.image;
    const decoded=window.grayUpliftPreprocess.readImage(image);
    const grayCache=new Map();
    const g=(size)=>{
      if(!grayCache.has(size))grayCache.set(size,window.grayUpliftPreprocess.normalized(decoded,size));
      return grayCache.get(size);
    };
    const notes=[...raw.notes];
    const checked={};
    for(const [key,plan] of Object.entries(plans)){
      const prior=raw[key]||input.candidate[key];
      let next;
      if(plan.method==="boundary"){
        next=window.physicalEdgeRefine.refine(prior,g(plan.size),plan.size,key,plan.parameters);
      }else if(plan.method==="consensus"){
        next=window.physicalCyanConsensus.combine(prior,input.legacy[key],g(plan.size),plan.parameters);
      }else if(plan.method==="green-independent"){
        next=await window.optimizePhysicalGreen({grey:g(plan.size),size:plan.size,cyan:raw.cyan||input.candidate.cyan,fallback:input.legacy.cyan,nativeGray:g(384),guide:prior,candidate:input.candidate.green,red:raw.red,assignment:options.assignmentGreen});
      }else if(plan.method==="drag-independent"){
        next=await window.optimizePhysicalDrag({image,grey:g(plan.size),size:plan.size,cyan:raw.cyan||input.candidate.cyan,prior, legacy:input.legacy.drag});
      }
      if(next?.mask){
        raw[key]=keepStatus(next,prior);
        notes.push(next.diagnostics?.reason==="directional_segments" ? "保留各自有同向紋理且由間隔分開的孔邊候選，待複核。" : modeNotes[key]);
        checked[key]=next.diagnostics||{method:plan.method};
      }
    }
    return {...raw,notes,review:{...raw.review,uplift:checked}};
  };
})();
