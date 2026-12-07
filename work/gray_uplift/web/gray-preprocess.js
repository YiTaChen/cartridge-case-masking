(() => {
  "use strict";

  const fixedPointShift = 22;
  const fixedPoint = 1 << fixedPointShift;
  const limit = 16 * 1024 * 1024;
  const tables = new Map();

  // Separable, antialiased triangle resampling follows Pillow's 8-bit bilinear quantization.
  // https://github.com/python-pillow/Pillow/blob/main/src/libImaging/Resample.c
  function table(inputSize, outputSize) {
    const key = inputSize + ":" + outputSize;
    if (tables.has(key)) return tables.get(key);
    const scale = inputSize / outputSize;
    const radius = Math.max(1, scale);
    const rows = Array.from({length: outputSize}, (_, target) => {
      const center = (target + .5) * scale;
      const begin = Math.max(0, Math.trunc(center - radius + .5));
      const end = Math.min(inputSize, Math.trunc(center + radius + .5));
      const weight = Array.from({length: end - begin}, (_, index) =>
        Math.max(0, 1 - Math.abs((begin + index - center + .5) / radius)));
      const mass = weight.reduce((sum, value) => sum + value, 0);
      return {begin, kernel: Int32Array.from(weight, value => Math.round(fixedPoint * value / mass))};
    });
    tables.set(key, rows);
    if (tables.size > 20) tables.delete(tables.keys().next().value);
    return rows;
  }

  function gray8(rgba) {
    const result = new Uint8Array(rgba.length / 4);
    for (let i = 0; i < result.length; i++) {
      const p = i * 4;
      result[i] = (19595 * rgba[p] + 38470 * rgba[p + 1] + 7471 * rgba[p + 2] + 32768) >> 16;
    }
    return result;
  }

  function saturate(accumulator) {
    return Math.max(0, Math.min(255, accumulator >> fixedPointShift));
  }

  function horizontal(source, width, height, size) {
    if (width === size) return source;
    const filter = table(width, size);
    const rows = new Uint8Array(size * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < size; x++) {
        const {begin, kernel} = filter[x];
        const index = y * width + begin;
        let total = fixedPoint / 2;
        for (let i = 0; i < kernel.length; i++) total += source[index + i] * kernel[i];
        rows[y * size + x] = saturate(total);
      }
    }
    return rows;
  }

  function vertical(data, height, size) {
    if (height === size) return data;
    const filter = table(height, size);
    const result = new Uint8Array(size * size);
    for (let y = 0; y < size; y++) {
      const {begin, kernel} = filter[y];
      for (let x = 0; x < size; x++) {
        let total = fixedPoint / 2;
        for (let i = 0; i < kernel.length; i++) total += data[(begin + i) * size + x] * kernel[i];
        result[y * size + x] = saturate(total);
      }
    }
    return result;
  }

  function readImage(image) {
    const width = image.naturalWidth, height = image.naturalHeight;
    if (!width || !height || width * height > limit) throw new Error("灰階試驗目前支援最多 1,677 萬像素原圖。");
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", {willReadFrequently: true});
    context.fillStyle = "#fff";
    context.fillRect(0, 0, width, height);
    context.drawImage(image, 0, 0);
    return {data: gray8(context.getImageData(0, 0, width, height).data), width, height};
  }

  function normalized(source, size) {
    const {data, width, height} = source;
    if (!Number.isInteger(size) || size <= 0) throw new Error("灰階模型尺寸不符。");
    const resized = vertical(horizontal(data, width, height, size), height, size);
    return Float32Array.from(resized, pixel => pixel / 255);
  }

  window.grayUpliftPreprocess = {readImage, normalized};
})();
