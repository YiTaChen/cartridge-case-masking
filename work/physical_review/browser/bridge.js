(() => {
  "use strict";

  const layers = [
    ["red", "breech_face"], ["green", "aperture_shear"],
    ["cyan", "firing_pin_impression"], ["drag", "firing_pin_drag"],
  ];

  function binary(values, size, cutoff) {
    if (!Number.isInteger(size) || size < 1 || size > 2048 || values?.length !== size * size) {
      throw new Error("物理複核收到尺寸不符的遮罩。");
    }
    return Uint8Array.from(values, value => Number(Number.isFinite(value) && value >= cutoff));
  }

  function legacyLayers(packet, threshold) {
    return Object.fromEntries(layers.map(([name, key], index) => {
      const native = index === 0 ? packet.breechDetail : null;
      const size = native?.size || packet.size;
      const mask = binary(native?.mask || packet.probabilities[index], size, threshold(key));
      return [name, {size, mask, status: mask.some(Boolean) ? "predicted" : "empty"}];
    }));
  }

  function valid(layer) {
    return Number.isInteger(layer?.size) && layer.size >= 1 && layer.size <= 2048 &&
      ArrayBuffer.isView(layer.mask) && layer.mask.length === layer.size * layer.size &&
      layer.mask.every(value => value === 0 || value === 1) &&
      typeof layer.status === "string" && layer.status.trim().length > 0 && layer.status.length <= 100;
  }

  function copyLayers(parts) {
    return Object.fromEntries(layers.map(([name]) => {
      const layer = parts?.[name];
      if (!valid(layer)) throw new Error("物理複核缺少上版遮罩︱" + name);
      return [name, {...layer, mask: Uint8Array.from(layer.mask)}];
    }));
  }

  function coordinate(grid, size) {
    return Int32Array.from({length:size}, (_, pixel) =>
      Math.min(grid - 1, Math.floor((pixel + .5) * grid / size)));
  }

  function compare(old, current) {
    const {size, mask} = current;
    const map = coordinate(old.size, size);
    let before = 0, after = 0, added = 0, removed = 0;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const prior = old.mask[map[y] * old.size + map[x]];
        const now = mask[y * size + x];
        before += prior;
        after += now;
        added += Number(now && !prior);
        removed += Number(prior && !now);
      }
    }
    return {size, before, after, added, removed};
  }

  function isGrayscale(image) {
    if (!image?.naturalWidth || !image?.naturalHeight) return false;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 48;
    const ctx = canvas.getContext("2d", {willReadFrequently:true});
    ctx.fillStyle = "#fff";
    ctx.fillRect(0,0,48,48);
    ctx.drawImage(image,0,0,48,48);
    const rgba = ctx.getImageData(0,0,48,48).data;
    let colored = 0;
    for (let i = 0; i < rgba.length; i += 4) {
      const maximum = Math.max(rgba[i],rgba[i + 1],rgba[i + 2]);
      const minimum = Math.min(rgba[i],rgba[i + 1],rgba[i + 2]);
      colored += Number(maximum - minimum > 8);
    }
    return colored <= Math.floor(48 * 48 * .02);
  }

  async function run(image, previous, optical, options) {
    if (typeof window.applyPhysicalReview !== "function") throw new Error("找不到物理複核程式。");
    if (!isGrayscale(image)) throw new Error("物理複核目前適用於灰階原圖。");
    const legacy = copyLayers(previous.legacy);
    const candidate = copyLayers(optical);
    const packet = {quality: structuredClone(previous.quality || {})};
    const reviewed = await window.applyPhysicalReview({image, legacy, candidate, packet}, options);
    if (reviewed === null || !reviewed || typeof reviewed !== "object" ||
        (reviewed.notes != null && !Array.isArray(reviewed.notes))) throw new Error("物理複核回傳格式不符。");
    const blankGreen = previous.legacy.green.size;
    const defaults = {
      red: previous.legacy.red,
      green: {size: blankGreen, mask: new Uint8Array(blankGreen * blankGreen), status:"review"},
      cyan: optical.cyan,
      drag: optical.drag,
    };
    const output = {};
    const pixelChanges = {};
    const notes = (reviewed.notes || []).filter(value => typeof value === "string" && value.trim()).slice(0,24);
    for (const [key] of layers) {
      const updated = reviewed[key] ?? defaults[key];
      if (!valid(updated)) throw new Error("物理複核輸出不合法︱" + key);
      output[key] = {...updated, mask: Uint8Array.from(updated.mask)};
      pixelChanges[key] = compare(key === "red" ? previous.legacy.red : optical[key], output[key]);
    }
    if (!reviewed.green) notes.push("未取得通過的局部綠色候選，保留待複核。");
    return {layers: output, notes, pixelChanges, review: reviewed.review || null};
  }

  window.physicalReview = {legacyLayers, isGrayscale, run};
})();
