"use strict";

window.MaskEditor = (() => {
  const {t, bind, server} = window.I18n;

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function action(text, secondary = true) {
    const button = localized("button", text, secondary ? "secondary" : "");
    button.type = "button";
    return button;
  }

  function localized(tag, text, className) {
    const node = element(tag, "", className);
    bind(node, text);
    return node;
  }

  function label(text, control) {
    const node = element("label");
    if (text) node.append(localized("span", text));
    node.append(control);
    return node;
  }

  function prepareImage(url, image = new Image()) {
    return new Promise((resolve, reject) => {
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("影像或遮罩載入失敗。"));
      image.src = url;
    });
  }

  async function readMask(url, width, height) {
    const pixels = new Uint8Array(width * height);
    if (!url) return pixels;
    const image = await prepareImage(url);
    if (image.naturalWidth !== width || image.naturalHeight !== height) {
      throw new Error("遮罩尺寸與原圖不一致。");
    }
    const source = element("canvas");
    source.width = width;
    source.height = height;
    const context = source.getContext("2d", {willReadFrequently: true});
    context.drawImage(image, 0, 0);
    const raster = context.getImageData(0, 0, width, height).data;
    source.width = source.height = 0;
    let max = 0;
    let transparent = false;
    for (let offset = 0; offset < raster.length; offset += 4) {
      if (!raster[offset + 3]) transparent = true;
      else max = Math.max(max, raster[offset], raster[offset + 1], raster[offset + 2]);
    }
    const alphaOnly = transparent && max === 0;
    const threshold = max <= 1 ? 0 : 127;
    for (let offset = 0; offset < raster.length; offset += 4) {
      if (raster[offset + 3] && (alphaOnly ||
        Math.max(raster[offset], raster[offset + 1], raster[offset + 2]) > threshold)) {
        pixels[offset / 4] = 1;
      }
    }
    return pixels;
  }

  function packageMask(pixels, width, height) {
    const bitmap = element("canvas");
    bitmap.width = width;
    bitmap.height = height;
    const context = bitmap.getContext("2d", {alpha: false});
    const frame = context.createImageData(width, height);
    for (let i = 0; i < pixels.length; i++) {
      const byte = pixels[i] * 255;
      const j = i * 4;
      frame.data[j] = byte;
      frame.data[j + 1] = byte;
      frame.data[j + 2] = byte;
      frame.data[j + 3] = 255;
    }
    context.putImageData(frame, 0, 0);
    const encoded = bitmap.toDataURL("image/png");
    bitmap.width = bitmap.height = 0;
    if (!encoded.startsWith("data:image/png;base64,")) throw new Error("無法編碼此尺寸的遮罩。");
    return encoded.slice("data:image/png;base64,".length);
  }

  function mount(container, config) {
    const layers = new Map(config.layers.map(layer => [layer.key, layer]));
    let active = layers.has(config.layer) ? config.layer : layers.keys().next().value;
    let width = config.width;
    let height = config.height;
    let snapshot = null;
    let bitmaps = new Map();
    let busy = true;
    let destroyed = false;
    let ready = false;
    let showingPrediction = false;
    let erasing = false;
    let cursor = null;
    let keyboardCursor = null;
    let pointer = null;
    let pointerPosition = null;
    let didEdit = false;
    let statusMessage = "";
    let statusFallback = "";

    const root = element("section", "", "mask-editor");
    const title = localized("h2", "調整預測遮罩");
    const caseName = element("p", "", "mask-editor-case");
    caseName.hidden = !config.title;
    const header = element("header", "", "mask-editor-header");
    const heading = element("div", "", "mask-editor-heading");
    const workspace = element("div", "", "mask-editor-workspace");
    const inspector = element("div", "", "mask-editor-inspector");
    const surface = element("div", "", "mask-editor-surface");
    const toolbar = element("div", "", "mask-editor-controls");
    const commands = element("div", "", "mask-editor-commands");
    const choose = element("select");
    for (const {key, label: caption} of layers.values()) {
      const option = localized("option", caption);
      option.value = key;
      choose.append(option);
    }
    choose.value = active;
    const brush = action("筆刷");
    const eraser = action("橡皮擦");
    const toolGroup = element("div", "", "mask-editor-tools");
    toolGroup.setAttribute("role", "group");
    toolGroup.append(brush, eraser);
    brush.setAttribute("aria-pressed", "true");
    eraser.setAttribute("aria-pressed", "false");

    const size = element("input");
    size.type = "range";
    size.min = "1";
    size.max = "200";
    size.value = "20";
    const sizeValue = element("span", "20 px", "mask-editor-size-value");
    const sizeTitle = element("span");
    sizeTitle.append(localized("span", "筆刷直徑"), " ", sizeValue);
    const sizeLabel = label("", size);
    sizeLabel.prepend(sizeTitle);

    const zoom = element("select");
    for (const [value, caption] of [["fit", "配合視窗"], ["100", "原尺寸（100%）"], ["200", "200%"]]) {
      const option = localized("option", caption);
      option.value = value;
      zoom.append(option);
    }
    const compare = element("input");
    compare.type = "checkbox";
    const compareLabel = element("label", "", "mask-editor-checkbox");
    compareLabel.append(compare, localized("span", "顯示原始預測"));
    const save = action("儲存遮罩", false);
    const resetLayer = action("還原此圖層");
    const resetAll = action("還原全部為預測");
    const retry = action("重新載入遮罩");
    retry.hidden = true;
    const exports = element("div", "", "mask-editor-downloads");
    const predictedExport = localized("a", "下載預測遮罩");
    const editedExport = element("a");
    predictedExport.hidden = editedExport.hidden = true;
    exports.append(predictedExport, editedExport);

    const hint = localized("p", "拖曳修改選取的圖層。鍵盤可用方向鍵移動，空白鍵套用工具。", "mask-editor-hint");
    const status = element("p", "", "mask-editor-status");
    status.setAttribute("role", "status");
    const mode = element("p", "", "mask-editor-mode");
    mode.setAttribute("role", "status");
    const viewport = element("div", "", "mask-editor-viewport");
    const stage = element("div", "", "mask-editor-stage");
    const raster = element("img", "", "mask-editor-image");
    raster.alt = "";
    raster.draggable = false;
    const overlay = element("canvas", "", "mask-editor-overlay");
    overlay.tabIndex = 0;
    const outline = element("span", "", "mask-editor-cursor");
    outline.setAttribute("aria-hidden", "true");
    outline.hidden = true;
    stage.append(raster, overlay, outline);
    viewport.append(stage);
    viewport.hidden = true;
    const drawing = element("div", "", "mask-editor-drawing");
    drawing.append(localized("p", "繪製工具", "mask-editor-tool-label"), toolGroup, sizeLabel);
    const view = element("div", "", "mask-editor-view");
    view.append(label("縮放", zoom), compareLabel);
    toolbar.append(label("編輯圖層", choose), drawing, view);
    const resets = element("div", "", "mask-editor-resets");
    resets.append(resetLayer, resetAll);
    commands.append(save, resets, retry, exports);
    heading.append(title, caseName);
    const feedback = element("div", "", "mask-editor-feedback");
    feedback.append(mode, status);
    header.append(heading, feedback);
    inspector.append(toolbar);
    surface.append(viewport, hint);
    workspace.append(inspector, surface, commands);
    root.append(header, workspace);
    container.replaceChildren(root);

    function message(text, failure = false, fallback = "") {
      statusMessage = text;
      statusFallback = fallback;
      renderMessage();
      status.classList.toggle("mask-editor-error", failure);
    }

    function renderMessage() {
      status.textContent = statusFallback ? server(statusMessage, statusFallback) : t(statusMessage);
      updateStatusVisibility();
    }

    function updateStatusVisibility() {
      status.hidden = statusMessage === "調整尚未儲存。" && !showingPrediction && bitmaps.has(active);
    }

    function updateBrushSizeLabel() {
      size.setAttribute("aria-valuetext", t(size.value === "1" ? "1 像素" : "{size} 像素", {size:size.value}));
    }

    function localize() {
      caseName.textContent = typeof config.title === "function" ? config.title() : config.title || "";
      root.setAttribute("aria-label", t("遮罩編輯器"));
      toolGroup.setAttribute("aria-label", t("繪製工具"));
      size.setAttribute("aria-label", t("筆刷直徑"));
      updateBrushSizeLabel();
      overlay.setAttribute("aria-label", t("原圖與目前選取的遮罩圖層"));
      renderMessage();
      sync();
    }

    function getSavedEdits() {
      return snapshot?.edited || {};
    }

    function edition() {
      if (showingPrediction) return "正在查看原始預測";
      if (bitmaps.has(active)) return "此圖層有未儲存調整";
      return getSavedEdits()[active] ? "正在編輯已儲存的調整" : "正在編輯預測遮罩";
    }

    function sync() {
      choose.disabled = busy || !ready;
      choose.title = t(layers.get(active)?.label);
      zoom.disabled = !ready;
      compare.disabled = busy || !ready;
      brush.disabled = eraser.disabled = size.disabled = busy || showingPrediction || !ready;
      save.disabled = busy || !ready;
      resetLayer.disabled = busy || !ready || (!bitmaps.has(active) && !getSavedEdits()[active]);
      resetAll.disabled = busy || !ready || (!bitmaps.size && !Object.keys(getSavedEdits()).length);
      stage.classList.toggle("mask-editor-paintable", !busy && ready && !showingPrediction);
      overlay.setAttribute("aria-disabled", String(busy || !ready || showingPrediction));
      const stateText = ready ? t(edition()) : "";
      if (mode.textContent !== stateText) mode.textContent = stateText;
      mode.classList.toggle("mask-editor-unsaved", !showingPrediction && bitmaps.has(active));
      updateStatusVisibility();
      brush.setAttribute("aria-pressed", String(!erasing));
      eraser.setAttribute("aria-pressed", String(erasing));
      const url = snapshot?.exportUrl || config.exportUrl;
      const predictedLink = typeof url === "object" ? url?.predicted : "";
      const editedLink = typeof url === "string" ? url : url?.edited;
      const stored = Boolean(snapshot?.updatedAt || snapshot?.revision);
      predictedExport.hidden = !predictedLink || !stored;
      editedExport.hidden = !editedLink || !stored;
      if (predictedLink) predictedExport.href = predictedLink;
      if (editedLink) editedExport.href = editedLink;
      editedExport.textContent = t(Object.values(getSavedEdits()).some(Boolean)
        ? "下載已儲存調整" : "下載目前遮罩");
    }

    function renderPatch(left, top, rectWidth, rectHeight) {
      if (!cursor) return;
      const context = overlay.getContext("2d");
      const frame = context.createImageData(rectWidth, rectHeight);
      const color = layers.get(active)?.color || [52, 197, 140];
      for (let row = 0; row < rectHeight; row++) {
        for (let column = 0; column < rectWidth; column++) {
          if (!cursor.pixels[(top + row) * width + left + column]) continue;
          const i = (row * rectWidth + column) * 4;
          frame.data[i] = color[0];
          frame.data[i + 1] = color[1];
          frame.data[i + 2] = color[2];
          frame.data[i + 3] = 153;
        }
      }
      context.putImageData(frame, left, top);
    }

    async function showLayer() {
      const layer = layers.get(active);
      const predicted = snapshot?.predicted?.[active] || layer.maskUrl;
      const draft = bitmaps.get(active);
      const source = showingPrediction || bitmaps.has(active)
        ? predicted : getSavedEdits()[active] || predicted;
      const pixels = !showingPrediction && draft
        ? draft : await readMask(source, width, height);
      if (destroyed) return;
      cursor = {pixels};
      overlay.getContext("2d").clearRect(0, 0, width, height);
      const tileHeight = Math.max(1, Math.round(170000 / width));
      for (let top = 0; top < height; top += tileHeight) {
        renderPatch(0, top, width, Math.min(tileHeight, height - top));
      }
    }

    function releasePointer() {
      const id = pointer;
      pointer = null;
      pointerPosition = null;
      if (id !== null && overlay.hasPointerCapture(id)) overlay.releasePointerCapture(id);
    }

    async function run(operation, errorFallback = "無法完成遮罩操作。") {
      if (destroyed) return;
      releasePointer();
      busy = true;
      sync();
      try {
        await operation();
      } catch (error) {
        if (destroyed) return;
        message(error.message || errorFallback, true, errorFallback);
        if (!ready) retry.hidden = false;
      } finally {
        if (!destroyed) {
          busy = false;
          sync();
        }
      }
    }

    function updateSnapshot(value) {
      snapshot = value || null;
      config.onChange?.(snapshot);
    }

    async function initialize() {
      retry.hidden = true;
      await run(async () => {
        message("正在讀取原尺寸遮罩…");
        const [image, latest] = await Promise.all([prepareImage(config.imageUrl, raster), config.load()]);
        if (destroyed) return;
        width = config.width || image.naturalWidth;
        height = config.height || image.naturalHeight;
        if (width !== image.naturalWidth || height !== image.naturalHeight) {
          throw new Error("原圖和遮罩的尺寸不一致。");
        }
        overlay.width = width;
        overlay.height = height;
        stage.style.setProperty("--mask-editor-native-width", width + "px");
        stage.style.setProperty("--mask-editor-aspect", width + " / " + height);
        stage.style.setProperty("--mask-editor-ratio", width / height);
        updateSnapshot(latest);
        await showLayer();
        if (destroyed) return;
        ready = true;
        viewport.hidden = false;
        message(Object.values(getSavedEdits()).some(Boolean) ? "已載入儲存的調整。" : "");
      });
    }

    function position(event) {
      const box = overlay.getBoundingClientRect();
      const scaleX = width / box.width;
      const scaleY = height / box.height;
      return {
        x: Math.floor((event.clientX - box.left) * scaleX),
        y: Math.floor((event.clientY - box.top) * scaleY)
      };
    }

    function showCursor(point) {
      if (!ready || busy || showingPrediction) return;
      const diameter = Number(size.value);
      outline.style.left = ((point.x + .5) / width * 100) + "%";
      outline.style.top = ((point.y + .5) / height * 100) + "%";
      outline.style.width = (diameter / width * 100) + "%";
      outline.style.height = (diameter / height * 100) + "%";
      outline.hidden = false;
    }

    function mark(from, to) {
      if (!cursor || busy || !ready || showingPrediction) return;
      const radius = Number(size.value) / 2;
      const left = Math.max(0, Math.floor(Math.min(from.x, to.x) - radius));
      const top = Math.max(0, Math.floor(Math.min(from.y, to.y) - radius));
      const right = Math.min(width - 1, Math.ceil(Math.max(from.x, to.x) + radius));
      const bottom = Math.min(height - 1, Math.ceil(Math.max(from.y, to.y) + radius));
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const norm = dx * dx + dy * dy;
      const r2 = radius * radius;
      const value = erasing ? 0 : 1;
      let changed = false;
      for (let y = top; y <= bottom; y++) {
        for (let x = left; x <= right; x++) {
          const ox = x - from.x;
          const oy = y - from.y;
          const offset = norm ? Math.min(1, Math.max(0, (ox * dx + oy * dy) / norm)) : 0;
          const distance = (ox - dx * offset) ** 2 + (oy - dy * offset) ** 2;
          const i = y * width + x;
          if (distance >= r2 || cursor.pixels[i] === value) continue;
          cursor.pixels[i] = value;
          changed = true;
        }
      }
      if (!changed) return;
      renderPatch(left, top, right - left + 1, bottom - top + 1);
      bitmaps.set(active, cursor.pixels);
      if (!didEdit || status.classList.contains("mask-editor-error")) {
        message("調整尚未儲存。");
        didEdit = true;
      }
      sync();
    }

    function requestLayer(layer, showPrediction) {
      outline.hidden = true;
      const previousLayer = active;
      const previousView = showingPrediction;
      active = layer;
      showingPrediction = showPrediction;
      void run(async () => {
        try {
          await showLayer();
        } catch (error) {
          active = previousLayer;
          showingPrediction = previousView;
          choose.value = active;
          compare.checked = showingPrediction;
          throw error;
        }
      });
    }

    choose.addEventListener("change", () => {
      requestLayer(choose.value, showingPrediction);
    });
    compare.addEventListener("change", () => {
      requestLayer(active, compare.checked);
    });
    zoom.addEventListener("change", () => {
      stage.dataset.zoom = zoom.value;
      outline.hidden = true;
    });
    size.addEventListener("input", () => {
      sizeValue.textContent = size.value + " px";
      updateBrushSizeLabel();
      if (pointerPosition || keyboardCursor) showCursor(pointerPosition || keyboardCursor);
    });
    brush.addEventListener("click", () => { erasing = false; sync(); });
    eraser.addEventListener("click", () => { erasing = true; sync(); });
    overlay.addEventListener("pointerdown", event => {
      if (event.button || pointer !== null || busy || showingPrediction || !ready) return;
      event.preventDefault();
      overlay.focus({preventScroll: true});
      pointer = event.pointerId;
      pointerPosition = position(event);
      overlay.setPointerCapture(pointer);
      showCursor(pointerPosition);
      mark(pointerPosition, pointerPosition);
    });
    overlay.addEventListener("pointermove", event => {
      if (pointer !== null && pointer !== event.pointerId) return;
      const next = position(event);
      if (pointer === event.pointerId) mark(pointerPosition, next);
      pointerPosition = next;
      showCursor(next);
    });
    overlay.addEventListener("pointerup", event => {
      if (pointer !== event.pointerId) return;
      mark(pointerPosition, position(event));
      releasePointer();
      if (event.pointerType !== "mouse") outline.hidden = true;
    });
    overlay.addEventListener("pointerleave", () => { if (pointer === null) outline.hidden = true; });
    overlay.addEventListener("pointercancel", releasePointer);
    overlay.addEventListener("lostpointercapture", releasePointer);
    overlay.addEventListener("blur", () => { if (pointer === null) outline.hidden = true; });
    overlay.addEventListener("keydown", event => {
      if (busy || showingPrediction || !ready) return;
      const steps = {ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0]};
      const step = steps[event.key];
      if (!step && event.key !== " ") return;
      event.preventDefault();
      keyboardCursor ||= {x: Math.floor(width / 2), y: Math.floor(height / 2)};
      if (step) {
        const count = event.shiftKey ? 10 : 1;
        keyboardCursor.x = Math.min(width - 1, Math.max(0, keyboardCursor.x + count * step[0]));
        keyboardCursor.y = Math.min(height - 1, Math.max(0, keyboardCursor.y + count * step[1]));
      } else {
        mark(keyboardCursor, keyboardCursor);
      }
      showCursor(keyboardCursor);
    });

    function endCompare() {
      compare.checked = showingPrediction = false;
      outline.hidden = true;
    }

    resetLayer.addEventListener("click", () => {
      void run(async () => {
        const previous = bitmaps.get(active);
        const pending = bitmaps.has(active);
        if (getSavedEdits()[active]) bitmaps.set(active, null);
        else bitmaps.delete(active);
        endCompare();
        try {
          await showLayer();
        } catch (error) {
          if (pending) bitmaps.set(active, previous);
          else bitmaps.delete(active);
          throw error;
        }
        didEdit = bitmaps.size > 0;
        message(didEdit ? "已還原此圖層，按「儲存遮罩」套用。" : "已還原此圖層。");
      });
    });

    resetAll.addEventListener("click", () => {
      void run(async () => {
        if (Object.values(getSavedEdits()).some(Boolean)) {
          const restored = await config.reset({revision: snapshot?.revision ?? null});
          if (destroyed) return;
          updateSnapshot(restored);
        }
        bitmaps.clear();
        didEdit = false;
        endCompare();
        await showLayer();
        message("已還原所有圖層的預測。");
      });
    });

    save.addEventListener("click", () => {
      void run(async () => {
        message("正在儲存原尺寸遮罩…");
        const masks = {};
        for (const [key, pixels] of bitmaps) {
          masks[key] = pixels === null ? null : packageMask(pixels, width, height);
        }
        const saved = await config.save({masks, revision: snapshot?.revision ?? null});
        if (destroyed) return;
        bitmaps.clear();
        didEdit = false;
        updateSnapshot(saved);
        await showLayer();
        message(config.savedMessage || "已儲存。可從已儲存檢體清單繼續調整。");
      });
    });

    retry.addEventListener("click", initialize);
    window.addEventListener("languagechange", localize);
    localize();
    void initialize();
    return {
      focus() { choose.focus(); },
      hasUnsaved() { return bitmaps.size > 0; },
      destroy() {
        destroyed = true;
        window.removeEventListener("languagechange", localize);
        releasePointer();
        cursor = null;
        bitmaps.clear();
        overlay.width = overlay.height = 0;
        root.remove();
      }
    };
  }

  return {mount};
})();
