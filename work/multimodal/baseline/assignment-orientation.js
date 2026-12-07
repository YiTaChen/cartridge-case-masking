(() => {
  "use strict";

  const TAU = 2 * Math.PI;
  const RAY_COUNT = 180;
  const DETAIL_GRID = 384;
  const PIN_GRID = 128;
  const directions = Array.from({length: RAY_COUNT}, (_, index) => {
    const angle = index * TAU / RAY_COUNT;
    return [Math.cos(angle), Math.sin(angle)];
  });
  const angularSmoothing = Array.from({length: 21}, (_, index) => Math.exp(-.5 * ((index - 10) / 5) ** 2));
  const smoothingMass = angularSmoothing.reduce((sum, value) => sum + value, 0);

  function workingView(source, angle, side) {
    const view = document.createElement("canvas");
    view.width = view.height = side;
    // The existing grayscale inference checks these image dimensions.
    view.naturalWidth = view.naturalHeight = side;
    const context = view.getContext("2d", {willReadFrequently: true});
    const sourceWidth = source.naturalWidth;
    const sourceHeight = source.naturalHeight;
    const scale = side / Math.max(sourceWidth, sourceHeight);
    context.fillStyle = "#000";
    context.fillRect(0, 0, side, side);
    context.translate(side / 2, side / 2);
    context.rotate(angle);
    context.imageSmoothingQuality = "high";
    context.drawImage(source, -sourceWidth * scale / 2, -sourceHeight * scale / 2,
      sourceWidth * scale, sourceHeight * scale);
    return view;
  }

  function grayscale(image, side) {
    const rgba = image.getContext("2d").getImageData(0, 0, side, side).data;
    return Uint8Array.from({length: side * side}, (_, index) => rgba[4 * index]);
  }

  function pinGeometry(gray) {
    const pixels = window.findPilotPin(Float32Array.from(gray, value => value / 255), PIN_GRID);
    if (!pixels.length) return null;
    const scale = DETAIL_GRID / PIN_GRID;
    const x = pixels.reduce((total, pixel) => total + pixel % PIN_GRID, 0) / pixels.length;
    const y = pixels.reduce((total, pixel) => total + Math.floor(pixel / PIN_GRID), 0) / pixels.length;
    return {x: (x + .5) * scale - .5, y: (y + .5) * scale - .5, radius: scale * Math.sqrt(pixels.length / Math.PI)};
  }

  function sample(gray, x, y) {
    const i = Math.floor(x), j = Math.floor(y);
    if (i < 0 || j < 0 || i >= DETAIL_GRID - 1 || j >= DETAIL_GRID - 1) return NaN;
    const p = j * DETAIL_GRID + i;
    const u = x - i, v = y - j;
    return (1 - v) * ((1 - u) * gray[p] + u * gray[p + 1])
      + v * ((1 - u) * gray[p + DETAIL_GRID] + u * gray[p + DETAIL_GRID + 1]);
  }

  function edgeRadius(gray, pin, dx, dy, threshold, bounds) {
    let consecutive = 0;
    for (let step = 0; step <= 48; step++) {
      const radius = .7 + step * .025;
      const x = pin.x + dx * pin.radius * radius, y = pin.y + dy * pin.radius * radius;
      if (x < bounds.left || x > bounds.right || y < bounds.top || y > bounds.bottom) return null;
      const light = sample(gray, x, y);
      consecutive = light > threshold ? consecutive + 1 : 0;
      if (consecutive === 3) return radius - .05;
    }
    return 1.9;
  }

  function axisFromImage(source) {
    const pin = pinGeometry(grayscale(workingView(source, 0, PIN_GRID), PIN_GRID));
    if (!pin) return null;
    const gray = grayscale(workingView(source, 0, DETAIL_GRID), DETAIL_GRID);
    const core = directions.map(([dx, dy]) => sample(gray,
      pin.x + .32 * pin.radius * dx, pin.y + .32 * pin.radius * dy)).sort((a, b) => a - b);
    const threshold = Math.max(8, core[Math.floor(core.length / 2)] + 6);
    const scale = DETAIL_GRID / Math.max(source.naturalWidth, source.naturalHeight);
    const left = (DETAIL_GRID - scale * source.naturalWidth) / 2;
    const top = (DETAIL_GRID - scale * source.naturalHeight) / 2;
    const bounds = {left, top, right: DETAIL_GRID - left - 2, bottom: DETAIL_GRID - top - 2};
    const radii = directions.map(([dx, dy]) => edgeRadius(gray, pin, dx, dy, threshold, bounds));
    const measured = radii.filter(radius => radius !== null && radius < 1.9).sort((a, b) => a - b);
    if (measured.length < .7 * RAY_COUNT) return null;
    const typical = measured[Math.floor(.5 * measured.length)];
    const smooth = directions.map((_, index) => angularSmoothing.reduce((sum, weight, step) => {
      const other = radii[(index + step - 10 + RAY_COUNT) % RAY_COUNT];
      return sum + weight * (other ?? typical);
    }, 0) / smoothingMass);
    const maximum = Math.max(...smooth);
    const peak = smooth.indexOf(maximum);
    const normal = [...smooth].sort((a, b) => a - b)[Math.floor(.75 * RAY_COUNT)];
    if (maximum - normal < .065 || radii[peak] === null) return null;
    const before = smooth[(peak + RAY_COUNT - 1) % RAY_COUNT];
    const after = smooth[(peak + 1) % RAY_COUNT];
    const curvature = before - 2 * maximum + after;
    const correction = curvature < -1e-6 ? (before - after) / (2 * curvature) : 0;
    return (peak + correction) * TAU / RAY_COUNT;
  }

  function uprightTransform(axis) {
    // The model's image frame is vertical. Either end of this measured axis
    // can point down, so select the shorter rotation without changing the sign
    // of the final mask direction in the source coordinate system.
    const angle = Math.PI / 2 - axis;
    return .5 * Math.atan2(Math.sin(2 * angle), Math.cos(2 * angle));
  }

  function reproject(layer, angle, source) {
    const {mask, size} = layer;
    const side = Math.max(source.naturalWidth, source.naturalHeight);
    const dx = source.naturalWidth / side, dy = source.naturalHeight / side;
    const midpoint = size / 2, cos = Math.cos(angle), sin = Math.sin(angle);
    const restored = new Uint8Array(mask.length);
    for (let y = 0; y < size; y++) {
      const cy = (y + .5 - midpoint) * dy;
      for (let x = 0; x < size; x++) {
        const cx = (x + .5 - midpoint) * dx;
        const u = Math.floor(midpoint + cos * cx - sin * cy);
        const v = Math.floor(midpoint + sin * cx + cos * cy);
        if (u >= 0 && u < size && v >= 0 && v < size) restored[y * size + x] = mask[v * size + u];
      }
    }
    return {...layer, mask: restored};
  }

  window.grayOrientation = {
    align(source) {
      const axis = axisFromImage(source);
      if (axis === null) return null;
      const angle = uprightTransform(axis);
      const side = Math.min(1024, Math.max(source.naturalWidth, source.naturalHeight));
      return {angle, image: workingView(source, angle, side), restore: layer => reproject(layer, angle, source)};
    },
  };
})();
