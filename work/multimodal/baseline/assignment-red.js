(() => {
  "use strict";

  function centeredIndices(length, other) {
    return Int32Array.from({length}, (_, i) => Math.floor((i + .5) * other / length));
  }

  function neighbors(index, side, visit) {
    const x = index % side;
    if (x) visit(index - 1);
    if (x + 1 < side) visit(index + 1);
    if (index >= side) visit(index - side);
    if (index + side < side * side) visit(index + side);
  }

  function localMean(gray, side) {
    return Float32Array.from(gray, (value, index) => {
      let total = value * 2;
      let count = 2;
      neighbors(index, side, adjacent => { total += gray[adjacent]; count++; });
      return total / count;
    });
  }

  function sizeAndCenter(mask, gray, side) {
    let area = 0, sumX = 0, sumY = 0, dark = 0;
    for (let i = 0; i < mask.length; i++) {
      if (!mask[i]) continue;
      area++;
      sumX += i % side;
      sumY += Math.floor(i / side);
      dark += Number(gray[i] < .18);
    }
    if (area < mask.length * .02 || area > mask.length * .30 || dark < area * .78) return null;
    return {x: sumX / area, y: sumY / area, radius: Math.sqrt(area / Math.PI)};
  }

  function supportedComponent(seed, gray, center, side) {
    const pending = seed.slice();
    let best = [];
    for (let i = 0; i < pending.length; i++) {
      if (!pending[i]) continue;
      pending[i] = 0;
      const component = [i];
      for (let offset = 0; offset < component.length; offset++) {
        neighbors(component[offset], side, adjacent => {
          if (!pending[adjacent]) return;
          pending[adjacent] = 0;
          component.push(adjacent);
        });
      }
      if (component.length > best.length) best = component;
    }
    if (best.length < seed.length * .045 || best.length > seed.length * .54) return null;

    const sectors = new Uint8Array(48);
    let mass = 0;
    let inner = 0;
    for (const i of best) {
      const dx = i % side - center.x, dy = Math.floor(i / side) - center.y;
      const angle = (Math.atan2(dy, dx) / (2 * Math.PI) + 1) % 1;
      sectors[Math.floor(angle * sectors.length)] = 1;
      mass += gray[i];
      inner += Number(Math.hypot(dx, dy) < .87 * center.radius);
    }
    const coverage = sectors.reduce((sum, value) => sum + value, 0) / sectors.length;
    const intensity = mass / best.length;
    if (coverage < .55 || intensity < .32 || inner > best.length * .01) return null;
    return {points: best, coverage, intensity};
  }

  // When the old ROI cannot be fitted to a crop, keep a coherent high-confidence
  // network region and follow its nearby visible boundary on the source copy.
  function recover(gray, side, raw, rawSide, cyan) {
    if (raw?.length !== rawSide ** 2 || cyan?.mask?.length !== cyan?.size ** 2) return null;
    const shade = localMean(gray, side);
    const mapCyan = centeredIndices(side, cyan.size);
    const core = Uint8Array.from(gray, (_, i) => cyan.mask[mapCyan[Math.floor(i / side)] * cyan.size + mapCyan[i % side]]);
    const center = sizeAndCenter(core, shade, side);
    if (!center || gray.reduce((sum, value) => sum + Number(value < .09), 0) < gray.length * .24) return null;

    const mapRaw = centeredIndices(side, rawSide);
    const high = Uint8Array.from(gray, (_, i) => Number(!core[i] && shade[i] >= .18 &&
      raw[mapRaw[Math.floor(i / side)] * rawSide + mapRaw[i % side]] >= .80));
    const supported = window.excludeExteriorWhite({mask: high, size: side}, gray, side).mask;
    const evidence = supportedComponent(supported, shade, center, side);
    if (!evidence) return null;

    // The source padding can lower probability near a crop boundary. Grow only
    // through a short connected bright path. Original dark gaps remain barriers.
    const threshold = Math.max(.19, evidence.intensity * .34);
    const allowed = Uint8Array.from(gray, (value, i) => Number(!core[i] && value >= .12 && shade[i] >= threshold));
    const visible = window.excludeExteriorWhite({mask: allowed, size: side}, gray, side).mask;
    const mask = new Uint8Array(gray.length);
    let edge = evidence.points;
    for (const i of edge) mask[i] = 1;
    for (let step = 0; step < Math.ceil(center.radius * .40) && edge.length; step++) {
      const next = [];
      for (const i of edge) {
        neighbors(i, side, adjacent => {
          if (mask[adjacent] || !visible[adjacent]) return;
          mask[adjacent] = 1;
          next.push(adjacent);
        });
      }
      edge = next;
    }
    return {size: side, mask, status: "provisional", diagnostics: {
      reason: "crop_annulus_support", angularCoverage: evidence.coverage,
    }};
  }

  window.assignmentRedCrop = {
    recover,
    fromImage(image, packet, cyan) {
      if (packet.quality?.roi !== null) return null;
      const side = Math.min(550, Math.max(image.naturalWidth, image.naturalHeight));
      const decoded = window.grayUpliftPreprocess.readImage(image);
      const gray = window.grayUpliftPreprocess.normalized(decoded, side);
      return recover(gray, side, packet.rawProbabilities?.[0], packet.size, cyan);
    },
  };
})();
