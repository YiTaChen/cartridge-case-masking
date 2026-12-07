(() => {
  "use strict";

  const CLASSES = new Set(["red", "green", "cyan", "drag"]);
  const MODES = new Set(["none", "largest", "largest_filled"]);
  const manifests = new Map();
  const callbacks = new Map();

  function decode(encoded) {
    if (typeof Uint8Array.fromBase64 === "function") return Uint8Array.fromBase64(encoded);
    const decoded = atob(encoded);
    return Uint8Array.from(decoded, character => character.charCodeAt(0));
  }

  window.grayUpliftRegister = (key, value) => {
    const listener = callbacks.get(key);
    if (listener) listener(value);
  };

  function script(url, key) {
    return new Promise((resolve, reject) => {
      const node = document.createElement("script");
      function finish() {
        node.remove();
        if (key) callbacks.delete(key);
      }
      if (key) callbacks.set(key, value => { finish(); resolve(value); });
      node.src = url;
      node.onload = () => {
        if (!key) { finish(); resolve(null); }
        else if (callbacks.has(key)) { finish(); reject(new Error("本機灰階模型檔未回應。")); }
      };
      node.onerror = () => { finish(); reject(new Error("找不到本機灰階模型檔。")); };
      document.head.append(node);
    });
  }

  function neighbor(x, y, size) {
    return x >= 0 && x < size && y >= 0 && y < size;
  }

  function biggest(mask, size) {
    const work = mask.slice();
    const queue = new Int32Array(work.length);
    let best = new Int32Array(0);
    for (let index = 0; index < work.length; index++) {
      if (!work[index]) continue;
      let count = 1;
      work[index] = 0;
      queue[0] = index;
      for (let front = 0; front < count; front++) {
        const point = queue[front];
        const row = Math.floor(point / size), col = point % size;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (!neighbor(col + dx, row + dy, size)) continue;
            const next = point + dy * size + dx;
            if (!work[next]) continue;
            work[next] = 0;
            queue[count++] = next;
          }
        }
      }
      if (count > best.length) best = queue.slice(0, count);
    }
    const selected = new Uint8Array(mask.length);
    for (const set of best) selected[set] = 1;
    return selected;
  }

  function fillHoles(mask, size) {
    const outside = new Uint8Array(mask.length);
    const queue = new Int32Array(mask.length);
    let count = 0;
    function enqueue(index) {
      if (outside[index] || mask[index]) return;
      outside[index] = 1;
      queue[count++] = index;
    }
    for (let line = 0; line < size; line++) {
      enqueue(line);
      enqueue((size - 1) * size + line);
      enqueue(line * size);
      enqueue(line * size + size - 1);
    }
    for (let front = 0; front < count; front++) {
      const point = queue[front];
      const col = point % size;
      const row = Math.floor(point / size);
      if (col > 0) enqueue(point - 1);
      if (col < size - 1) enqueue(point + 1);
      if (row > 0) enqueue(point - size);
      if (row < size - 1) enqueue(point + size);
    }
    return Uint8Array.from(outside, value => 1 - value);
  }

  function diskPass(mask, size, radius, dilate) {
    const offsets = [];
    for (let y = -radius; y <= radius; y++) {
      for (let x = -radius; x <= radius; x++) {
        if (x * x + y * y <= radius * radius) offsets.push([x,y]);
      }
    }
    const result = new Uint8Array(mask.length);
    const match = Number(dilate);
    for (let pixel = 0; pixel < mask.length; pixel++) {
      const x = pixel % size, y = Math.floor(pixel / size);
      result[pixel] = 1 - match;
      for (const [dx,dy] of offsets) {
        const value = neighbor(x + dx, y + dy, size) ? mask[pixel + dy * size + dx] : 0;
        if (value !== match) continue;
        result[pixel] = match;
        break;
      }
    }
    return result;
  }

  function maskAt(probabilities, size, {channel, cutoff, mode = "none", blend_base: weight = 0, spatial, radius}, baseline) {
    const grid = size * size;
    const base = channel * grid;
    let field = new Uint8Array(grid);
    const shouldBlend = weight > 0 && baseline?.mask?.some(Boolean);
    const map = shouldBlend ? pillowNearest(baseline.size, size) : null;
    for (let i = 0; i < grid; i++) {
      let probability = probabilities[base + i];
      if (map) {
        const old = baseline.mask[map[Math.floor(i / size)] * baseline.size + map[i % size]];
        probability = Math.fround(Math.fround(1 - weight) * probability) + weight * old;
      }
      field[i] = Number(probability >= cutoff);
    }
    if (spatial) {
      const close = spatial === "close";
      field = diskPass(diskPass(field, size, radius, close), size, radius, !close);
    }
    if (mode !== "none") field = biggest(field, size);
    if (mode === "largest_filled") field = fillHoles(field, size);
    return field;
  }

  // Pillow NEAREST accumulates the fixed coordinate increment rather than recomputing each center.
  function pillowNearest(inputSize, outputSize) {
    const scale = inputSize / outputSize;
    let center = scale / 2;
    return Int32Array.from({length: outputSize}, () => {
      const pixel = Math.min(inputSize - 1, Math.floor(center));
      center += scale;
      return pixel;
    });
  }

  function flippedIndex(pixel, size, horizontal, vertical) {
    const col = pixel % size;
    const row = Math.floor(pixel / size);
    return (vertical ? size - 1 - row : row) * size + (horizontal ? size - 1 - col : col);
  }

  function addSigmoids(result, logits, size, horizontal, vertical) {
    const grid = size * size;
    for (let pixel = 0; pixel < grid; pixel++) {
      const back = flippedIndex(pixel, size, horizontal, vertical);
      for (let channel = 0; channel < 4; channel++) {
        const offset = channel * grid;
        const probability = Math.fround(1 / (1 + Math.exp(-logits[offset + back])));
        result[offset + pixel] += probability;
      }
    }
  }

  function validManifest(specification) {
    if (!specification?.version || !Array.isArray(specification.models) || !specification.models.length || !specification.layers) {
      throw new Error("灰階試驗模型資訊未完整。");
    }
    const models = new Map(specification.models.map(model => [model.id, model]));
    if (models.size !== specification.models.length) throw new Error("灰階模型代號重複。");
    for (const model of models.values()) {
      const size = model.inputShape?.[2];
      const reference = [1, 1, size, size].join();
      const preprocessing = model.preprocess;
      if (!model.asset || !model.inputName || !model.outputName || !Number.isInteger(size) ||
          size < 1 || size > 1024 || model.inputShape.join() !== reference ||
          model.outputShape?.join() !== [1, 4, size, size].join() ||
          preprocessing?.resize !== "pillow-bilinear-8bit" || preprocessing.alpha !== "#fff" ||
          preprocessing.grayscale !== "rec601" || preprocessing.normalization !== "zero-one") {
        throw new Error("灰階模型輸入或輸出格式不符。");
      }
    }
    for (const [key, layer] of Object.entries(specification.layers)) {
      const weight = layer.blend_base ?? 0;
      const spatial = layer.spatial;
      const validSpatial = !spatial || ((spatial === "open" || spatial === "close") &&
        Number.isInteger(layer.radius) && layer.radius >= 1 && layer.radius <= 3);
      if (!CLASSES.has(key) || !models.has(layer.modelId) || !Number.isInteger(layer.channel) ||
          layer.channel < 0 || layer.channel > 3 || !Number.isFinite(layer.cutoff) ||
          layer.cutoff <= 0 || layer.cutoff >= 1 || !MODES.has(layer.mode || "none") ||
          typeof (layer.tta ?? false) !== "boolean" || !Number.isFinite(weight) || weight < 0 || weight >= 1 ||
          (weight && key !== "cyan" && key !== "drag") || !validSpatial || layer.auxModelId || layer.auxWeight) {
        throw new Error("灰階遮罩類別或門檻格式不符。");
      }
    }
    return models;
  }

  async function create(specification, folder) {
    const modelSpecs = validManifest(specification);
    await script(folder + "/ort.wasm.min.js");
    const bytes = await script(folder + "/ort-offline-bytes.js", "ort");
    const ort = window.ort;
    if (!ort?.InferenceSession || !bytes?.wasm || !bytes?.module) throw new Error("本機灰階執行環境未完整。");
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    const moduleUrl = URL.createObjectURL(new Blob([decode(bytes.module)], {type: "text/javascript"}));
    ort.env.wasm.wasmPaths = {mjs: moduleUrl};
    ort.env.wasm.wasmBinary = decode(bytes.wasm);
    const sessions = new Map();

    function session(id) {
      if (!sessions.has(id)) {
        const spec = modelSpecs.get(id);
        const pending = script(folder + "/" + spec.asset, id).then(encoded =>
          ort.InferenceSession.create(decode(encoded), {executionProviders: ["wasm"], graphOptimizationLevel: "all"}));
        sessions.set(id, pending);
      }
      return sessions.get(id);
    }

    async function predict(image, baseline) {
      const source = window.grayUpliftPreprocess.readImage(image);
      const cache = new Map();
      const result = {};
      for (const [key, layer] of Object.entries(specification.layers)) {
        const {id, inputShape, inputName, outputShape, outputName} = modelSpecs.get(layer.modelId);
        const size = inputShape[2];
        const keyOfOutputs = id + (layer.tta ? ":reflections" : ":plain");
        if (!cache.has(keyOfOutputs)) {
          const values = window.grayUpliftPreprocess.normalized(source, size);
          const model = await session(id);
          const outputs = new Float32Array(4 * size * size);
          const views = layer.tta ? [[false,false],[false,true],[true,false],[true,true]] : [[false,false]];
          for (const [horizontal, vertical] of views) {
            const input = horizontal || vertical ? Float32Array.from(values, (_, pixel) =>
              values[flippedIndex(pixel, size, horizontal, vertical)]) : values;
            const tensor = new ort.Tensor("float32", input, inputShape);
            const output = (await model.run({[inputName]: tensor}))[outputName];
            if (!output || output.dims.join() !== outputShape.join()) throw new Error("灰階模型輸出尺寸不符。");
            addSigmoids(outputs, output.data, size, horizontal, vertical);
          }
          if (layer.tta) for (let pixel = 0; pixel < outputs.length; pixel++) outputs[pixel] /= views.length;
          cache.set(keyOfOutputs, outputs);
        }
        const field = maskAt(cache.get(keyOfOutputs), size, layer, baseline?.[key]);
        result[key] = {size, mask: field, status: field.some(Boolean) ? "predicted" : "empty"};
      }
      return result;
    }
    return {predict};
  }

  window.grayUplift = {
    predict(image, baseline) {
      const {grayUpliftManifest: config, grayUpliftFolder: folder} = window;
      if (!config || !folder) return Promise.reject(new Error("本頁未包含灰階試驗模型。"));
      if (!manifests.has(config)) manifests.set(config, create(config, folder));
      return manifests.get(config).then(runtime => runtime.predict(image, baseline));
    },
    maskAt,
  };
})();
