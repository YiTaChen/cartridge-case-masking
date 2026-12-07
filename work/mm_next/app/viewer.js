"use strict";

const {t, server: translateServer} = window.I18n;

// Both result viewers paint the same binary masks in source-image coordinates.
window.MaskOverlay = (() => {
  const layers = {
    red: ["紅 · 槍機端面壓痕", [244, 87, 100]],
    green: ["綠 · 擊針孔剪切痕", [52, 197, 140]],
    cyan: ["青 · 擊針壓痕", [52, 186, 219]],
    drag: ["藍 · 擊針拖痕", [101, 131, 249]],
    purple: ["紫 · 獨立擊針剪切痕", [184, 103, 234]]
  };
  Object.defineProperty(layers, "blue", {value: layers.drag});
  const keys = Object.keys(layers);
  const colors = keys.map(key => layers[key][1]);
  const palettes = Array.from({length: 1 << keys.length}, (_, bits) =>
    colors.filter((color, i) => bits & (1 << i)));

  function swatch(key) {
    const chip = document.createElement("i");
    chip.className = "swatch-" + key;
    chip.setAttribute("aria-hidden", "true");
    return chip;
  }

  function legend(container, visibleKeys) {
    container.replaceChildren();
    if (visibleKeys.length < 2) return;
    const note = document.createElement("span");
    note.append(swatch("overlap"), t("斜紋表示遮罩重疊"));
    container.append(note);
  }

  function checkboxes(fieldset, onChange) {
    const options = document.createElement("div");
    options.className = "mask-options";
    fieldset.append(options);
    const inputs = new Map();
    let available = keys;
    let wanted = new Set(keys);
    let labels = {};

    function addOption(key, title) {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "checkbox";
      input.value = key;
      label.append(input);
      if (key === "all") {
        input.dataset.maskAll = "";
      } else {
        input.dataset.mask = key;
        label.append(swatch(key));
      }
      const caption = document.createElement("span");
      caption.textContent = t(title);
      label.append(caption);
      options.append(label);
      return {input, label, caption};
    }

    const {input: master, caption: masterCaption} = addOption("all", "全選");
    for (const key of keys) inputs.set(key, addOption(key, layers[key][0]));

    function localize() {
      masterCaption.textContent = t("全選");
      for (const [key, {caption}] of inputs) caption.textContent = t(labels[key] || layers[key][0]);
    }

    function selected() {
      return available.filter(key => wanted.has(key));
    }

    function sync() {
      for (const [key, {input, label}] of inputs) {
        const enabled = available.includes(key);
        label.hidden = !enabled;
        input.disabled = !enabled;
        input.checked = enabled && wanted.has(key);
      }
      const count = selected().length;
      master.disabled = !available.length;
      master.checked = count > 0 && count === available.length;
      master.indeterminate = count > 0 && count < available.length;
    }

    options.addEventListener("change", ({target}) => {
      if (target === master) {
        wanted = new Set(master.checked ? keys : []);
      } else if (available.includes(target.dataset.mask)) {
        if (target.checked) wanted.add(target.value);
        else wanted.delete(target.value);
      } else {
        return;
      }
      sync();
      onChange();
    });
    sync();

    return {
      configure(visibleKeys, overrides = {}) {
        available = keys.filter(key => visibleKeys.includes(key));
        labels = overrides;
        localize();
        sync();
      },
      localize,
      setSelection(value) {
        const requested = (value || "all").split(",").map(key => key === "blue" ? "drag" : key);
        const valid = keys.filter(key => requested.includes(key));
        if (value === "none") wanted = new Set();
        else wanted = new Set(valid.length ? valid : keys);
        sync();
      },
      selected,
      preference() {
        if (wanted.size === keys.length) return "all";
        return keys.filter(key => wanted.has(key)).join(",") || "none";
      }
    };
  }

  function raster(mask, width, height) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", {willReadFrequently: true});
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(mask, 0, 0, width, height);
    return ctx.getImageData(0, 0, width, height).data;
  }

  function readForeground(rgba, membership, bit) {
    let highest = 0;
    let transparent = false;
    for (let i = 0; i < rgba.length; i += 4) {
      if (rgba[i + 3] === 0) transparent = true;
      else highest = Math.max(highest, rgba[i], rgba[i + 1], rgba[i + 2]);
    }
    // Stored PNGs may encode membership in luminance (0/1 or 0/255) or in alpha.
    const alphaOnly = transparent && highest === 0;
    const threshold = highest <= 1 ? 0 : 127;
    let found = false;
    for (let i = 0; i < rgba.length; i += 4) {
      if (rgba[i + 3] > 0 && (alphaOnly || Math.max(rgba[i], rgba[i + 1], rgba[i + 2]) > threshold)) {
        if (!membership) return true;
        membership[i / 4] |= bit;
        found = true;
      }
    }
    return found;
  }

  function paintDirection(ctx, width, height, direction) {
    if (!direction) return false;
    const {origin, tip, circleRadius} = direction;
    const validPoint = point => Array.isArray(point) && point.length === 2 &&
      point.every(value => Number.isFinite(value) && value >= 0 && value <= 1);
    if (!validPoint(origin) || !validPoint(tip) ||
        !Number.isFinite(circleRadius) || circleRadius <= 0 || circleRadius >= .5) return false;

    const [x, y] = [origin[0] * width, origin[1] * height];
    const [endX, endY] = [tip[0] * width, tip[1] * height];
    const distance = Math.hypot(endX - x, endY - y);
    if (distance < 2) return false;
    const short = Math.min(width, height);
    const radius = circleRadius * short;
    const stroke = Math.max(1.6, Math.min(short * .011, radius * .30));
    const dx = (endX - x) / distance;
    const dy = (endY - y) / distance;
    const head = Math.min(distance * .28, Math.max(4 * stroke, radius * .33));
    const half = head * .55;
    const backX = endX - head * dx;
    const backY = endY - head * dy;

    ctx.save();
    ctx.strokeStyle = ctx.fillStyle = "#1a26db";
    ctx.lineWidth = stroke;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(backX, backY);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(endX, endY);
    ctx.lineTo(backX - dy * half, backY + dx * half);
    ctx.lineTo(backX + dy * half, backY - dx * half);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
    return true;
  }

  function draw(original, masks, direction, arrowOnly = false) {
    const canvas = document.createElement("canvas");
    const width = canvas.width = original.naturalWidth || original.width;
    const height = canvas.height = original.naturalHeight || original.height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(original, 0, 0, width, height);
    canvas.emptyLayers = [];
    if (!masks.length) return canvas;
    const membership = new Uint8Array(width * height);
    for (const {key, mask, pixels} of masks) {
      const index = keys.indexOf(key === "blue" ? "drag" : key);
      if (index < 0) throw new Error("無法辨識遮罩類別");
      const fill = arrowOnly && keys[index] === "drag" ? null : membership;
      const visible = readForeground(raster(mask, width, height), fill, 1 << index);
      if (!visible && !(pixels > 0)) {
        const nativeWidth = mask.naturalWidth || mask.width;
        const nativeHeight = mask.naturalHeight || mask.height;
        if (pixels === 0 || (nativeWidth === width && nativeHeight === height) ||
            !readForeground(raster(mask, nativeWidth, nativeHeight))) canvas.emptyLayers.push(key);
      }
    }
    const rgba = ctx.getImageData(0, 0, width, height);
    const output = rgba.data;
    const stripeWidth = Math.max(2, Math.round(Math.max(width, height) / 120));
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const p = y * width + x;
        const palette = palettes[membership[p]];
        if (!palette.length) continue;
        const color = palette[Math.floor((x + y) / stripeWidth) % palette.length];
        for (let c = 0; c < 3; c++) {
          output[p * 4 + c] = Math.round(.42 * output[p * 4 + c] + .58 * color[c]);
        }
      }
    }
    ctx.putImageData(rgba, 0, 0);
    if (masks.some(({key, pixels}) => (key === "drag" || key === "blue") &&
        pixels !== 0 && !canvas.emptyLayers.includes(key)) && paintDirection(ctx, width, height, direction)) {
      canvas.dataset.dragDirection = "";
    }
    return canvas;
  }
  return {layers, draw, legend, checkboxes};
})();

// Match the source image before overlaying any manual annotation. The paired
// photo route projects its results onto the primary (side-light) photograph.
window.ComparisonReference = (() => {
  let index;
  function compatible(key, kind, route, redProfile) {
    const photograph = route === "photo" || route === "photo_pair";
    if (kind === "photo-roi") return photograph;
    if (kind === "ames-ring") {
      return route === "height" || (route.startsWith("ames_") && redProfile !== "local");
    }
    if (photograph && (key === "red" || key === "cyan")) return false;
    if (key === "red" && (route === "height" || (route.startsWith("ames_") && redProfile !== "local"))) return false;
    return true;
  }
  async function forInput(primary, route, redProfile) {
    index ??= fetch("/examples/human-index.json").then(response => {
      if (!response.ok) throw new Error("人工標記索引無法讀取");
      return response.json();
    }).catch(error => { index = null; throw error; });
    const [known, digest] = await Promise.all([index,
      primary.arrayBuffer().then(data => crypto.subtle.digest("SHA-256", data))]);
    const hash = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
    const registered = known[hash] || {};
    const layers = Object.fromEntries(Object.entries(registered).filter(([key, item]) =>
      compatible(key, item.kind, route, redProfile)));
    const note = Object.keys(registered).length && !Object.keys(layers).length ?
      "這張圖的人工標記採用不同的區域定義。" : "";
    return {layers, note};
  }
  return {forInput};
})();

const get = id => document.getElementById(id);
const form = get("form");
const kind = get("kind");
const file = get("image");
const partner = get("partner");
const uploadFields = [
  {input: file, tile: get("test-drop"), selection: get("image-selection"), feedback: get("image-drop-error")},
  {input: partner, tile: get("partner-box"), selection: get("partner-selection"), feedback: get("partner-drop-error")}
];
const button = get("submit");
const sampleButton = get("sample-run");
const layerChecks = window.MaskOverlay.checkboxes(get("layer"), () => {
  if (result) render();
});
const amesRed = get("ames-red");
const supportedImages = ".png,.jpg,.jpeg,.tiff,.tif,.webp,.bmp";
const supportedFiles = supportedImages + ",.x3p,.zip";
const routeLabels = new Map([...kind.options].filter(option => option.value !== "auto")
  .map(option => [option.value, option]));
const routeLabel = route => routeLabels.get(route)?.textContent || "";
const kindPicker = get("kind-picker");
const kindPickerToggle = get("kind-picker-toggle");
const kindPickerOptions = get("kind-picker-options");
const routeExampleNotes = {
  height: "原生高度量測檔",
  ames_height: "Ames 相容量測檔",
  height_palette: "顏色表示高度",
  photo_pair: "同一枚檢體的兩張照片",
  synthetic_single_low_fp: "與單張仿真使用同樣的輸入",
  synthetic_multilight: "六張影像與照明設定"
};
const detections = new WeakMap();
const maximum = 35 * 1024 * 1024;
const methods = {specialized: "圖種專用", gray: "既有灰階", fusion: "邊界融合"};
const help = {
  auto: "選取檔案後會自動辨識與分析。若無法確定，請選擇圖種。",
  assignment_gray: "使用作業灰階模型辨識各層局部痕跡。",
  height: "通用高度方法依有效量測網格尋找環帶與局部候選。",
  ames_height: "適用 Ames 量測樣式。紅色可選官方環帶或局部研究候選，其他色層依個別證據標示。",
  relief_gray: "一般浮雕可提供外觀候選，照明與來源會影響輪廓。",
  ames_relief: "適用 Ames 樣式斜光浮雕，直接從圖中可見輪廓辨識。",
  height_palette: "未知色階無法還原高度。可查看灰階分支，專用分支保留未評估。",
  photo: "請選擇拍攝光源。紅、青為照片中的粗區域，局部痕跡單獨標示。",
  photo_pair: "使用同一枚、同一側的側光與環光原始照片。配準證據不足時保留單張側光結果。",
  synthetic_single: "適用受控仿真圖樣。仿真標註與真實樣本的證據範圍不同。",
  synthetic_single_low_fp: "使用單張仿真灰階。這是側重降低藍色誤報的試驗選項。",
  synthetic_multilight: "ZIP 需包含 lighting.json 與六張已配準的同尺寸仿真影像。"
};
const states = {
  review: "待複核", candidate: "候選", predicted: "候選", provisional: "待複核候選",
  empty: "空罩", unassessed: "未評估", unsupported: "未評估", not_supported: "未評估", unavailable: "分支未回傳",
  annular_breech_face_roi_candidate: "分析環帶 ROI", review_insufficient_annular_support: "環帶待複核",
  research_candidate: "研究候選",
  central_recess_candidate: "中央凹區候選", provisional_local_rim_striation: "局部孔緣候選",
  provisional_directional_recess_lobe: "局部凹帶候選", insufficient_native_evidence: "證據不足",
  independent_identity_unvalidated: "未評估",
  "no-grayscale-confirmation": "灰階無候選", "disagreement-review": "兩分支分歧",
  "specialized-selected": "沿用專用", "insufficient-specialized-evidence": "專用證據不足",
  "independent-only": "只檢查專用", "evidence-near-specialized-edge": "融合專用邊界附近證據",
  "kept-specialized-components": "沿用專用輪廓", "low-specialized-support": "專用信心不足"
};
let result;
let selectedKind = kind.value;
let activeDetection;
let predictionRunning = false;
let predictionStatus = "";
let examples = [];
let previewMasks;
let renderRevision = 0;

function resolvedRoute() {
  if (kind.value !== "auto") return kind.value;
  const selected = file.files[0];
  return selected ? detections.get(selected)?.prediction?.kind || null : null;
}

function isAmes(route) {
  return route?.startsWith("ames_");
}

function usableFile(candidate) {
  return candidate && candidate.size > 0 && candidate.size <= maximum;
}

function canAnalyze(route) {
  return route && usableFile(file.files[0]) && (route !== "photo_pair" || usableFile(partner.files[0]));
}

function showRedHelp() {
  get("red-help").hidden = !isAmes(resolvedRoute()) || amesRed.value !== "local";
}

function updateAnalysisControls() {
  const route = resolvedRoute();
  const paired = route === "photo_pair";
  get("ames-red-box").hidden = !isAmes(route);
  showRedHelp();
  get("light-box").hidden = route !== "photo";
  get("partner-box").hidden = !paired;
  partner.required = paired;
  const choose = kind.value;
  get("file-label").textContent = t(choose === "photo_pair" ? "側光照片" : choose === "synthetic_multilight" ? "六光 ZIP" : "輸入檔案");
  file.accept = choose === "auto" ? supportedFiles : choose.endsWith("height") ? ".x3p"
    : choose === "synthetic_multilight" ? ".zip" : supportedImages;
  for (const {input, selection} of uploadFields) {
    const name = input.files[0]?.name || "";
    selection.textContent = name;
    selection.hidden = !name;
  }
  const routeHelp = [t(help[route || "auto"])];
  if (paired && usableFile(file.files[0]) && !usableFile(partner.files[0])) {
    routeHelp.push(t(partner.files.length ? "檔案須大於 0 且不超過 35 MB。" : "上傳對應的環光照片後會自動分析。"));
  }
  get("route-help").textContent = routeHelp.join(" ");
  button.disabled = predictionRunning || !canAnalyze(route);
  button.hidden = button.disabled;
  kindPickerOptions.disabled = predictionRunning;
}

function actionButton(label, action) {
  const control = document.createElement("button");
  control.type = "button";
  control.className = "secondary";
  control.textContent = label;
  control.addEventListener("click", action);
  return control;
}

function renderKindPicker() {
  const prediction = detections.get(file.files[0])?.prediction;
  const suggestions = kind.value === "auto" && prediction?.kind === null ? prediction.alternatives : [];
  const suggested = new Set(suggestions.map(option => option?.kind).filter(route => routeLabels.has(route)));
  const layout = [document.documentElement.lang, ...suggested].join(" ");
  if (kindPickerOptions.dataset.layout === layout) return;
  kindPickerOptions.dataset.layout = layout;

  const cards = [...new Set([...suggested, ...routeLabels.keys()])].map(route => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "secondary kind-card";
    card.dataset.route = route;
    card.addEventListener("click", () => selectKind(route));

    const preview = document.createElement("img");
    preview.className = "kind-card-preview";
    preview.alt = "";
    preview.src = `/examples/route-${route}.webp`;

    const title = document.createElement("span");
    title.className = "kind-card-name";
    title.textContent = routeLabel(route);
    card.append(preview, title);
    if (routeExampleNotes[route]) {
      const note = document.createElement("span");
      note.className = "kind-card-note";
      note.textContent = t(routeExampleNotes[route]);
      card.append(note);
    }
    if (suggested.has(route)) {
      const badge = document.createElement("span");
      badge.className = "kind-card-suggested";
      badge.textContent = t("建議");
      card.append(badge);
    }
    return card;
  });
  const focusedRoute = kindPickerOptions.contains(document.activeElement) ? document.activeElement.dataset.route : undefined;
  kindPickerOptions.replaceChildren(...cards);
  if (focusedRoute) cards.find(card => card.dataset.route === focusedRoute)?.focus();
}

function showKindPicker(open) {
  if (!open && kindPicker.contains(document.activeElement)) kindPickerToggle.focus();
  kindPicker.hidden = !open;
  kindPickerToggle.setAttribute("aria-expanded", String(open));
  if (open) renderKindPicker();
}

function revealAmbiguousKind(prediction) {
  if (kind.value === "auto" && prediction?.kind === null) showKindPicker(true);
}

kindPickerToggle.addEventListener("click", () => showKindPicker(kindPicker.hidden));
kindPicker.addEventListener("keydown", event => {
  if (event.key !== "Escape") return;
  event.preventDefault();
  showKindPicker(false);
});

function updateDetection() {
  const selected = file.files[0];
  const status = selected && detections.get(selected);
  const auto = kind.value === "auto";
  const box = get("kind-detection");
  const summary = get("kind-detection-summary");
  const reason = get("kind-detection-reason");
  const actions = get("kind-detection-actions");
  if (!kindPicker.hidden) renderKindPicker();
  box.hidden = !selected;
  reason.hidden = true;
  actions.hidden = true;
  actions.replaceChildren();
  if (!selected) {
    summary.textContent = "";
    return;
  }

  if (!usableFile(selected)) {
    box.dataset.state = "manual";
    summary.textContent = t("檔案須大於 0 且不超過 35 MB。");
    return;
  }

  box.dataset.state = auto && status?.prediction && !status.prediction.kind ? "manual" : "";
  if (!auto) {
    summary.textContent = t("目前使用手動選擇的圖種 · {route}", {route: routeLabel(kind.value)});
    if (status?.prediction?.kind) {
      reason.textContent = [
        t("自動判斷建議使用「{route}」。", {route: routeLabel(status.prediction.kind)}),
        status.prediction.reason && translateServer(status.prediction.reason, "已根據輸入檔案特徵完成圖種判定。")
      ].filter(Boolean).join(" ");
      reason.hidden = false;
    } else if (status?.prediction) {
      reason.textContent = status.prediction.reason ? translateServer(status.prediction.reason, "自動判斷尚無明確建議。") : t("自動判斷尚無明確建議。");
      reason.hidden = false;
    } else if (status && !status.error) {
      reason.textContent = t("正在比對自動判斷的建議…");
      reason.hidden = false;
    }
    return;
  }
  if (status?.error) {
    summary.textContent = t("無法自動判斷圖種");
    reason.textContent = translateServer(status.error, "無法辨識這個檔案。請重試或手動選擇圖種。");
    reason.hidden = false;
    if (status.retryable !== false && selected.size > 0 && selected.size <= maximum) {
      actions.append(actionButton(t("重新判斷"), () => refreshInputRoute(true)));
      actions.hidden = false;
    }
    return;
  }
  const result = status?.prediction;
  if (!result) {
    summary.textContent = t("正在判斷圖種…");
    return;
  }
  summary.textContent = result.kind
    ? t("自動判定為「{route}」", {route: routeLabel(result.kind)})
    : t("無法確定圖種，請手動選擇");
  const size = Number.isInteger(result.width) && Number.isInteger(result.height)
    ? result.width + " × " + result.height + " px" : "";
  reason.textContent = [result.reason && translateServer(result.reason, result.kind ? "已根據輸入檔案特徵完成圖種判定。" : "自動判斷尚無明確建議。"), size]
    .filter(Boolean).join(" · ");
  reason.hidden = !reason.textContent;
  if (!result.kind) {
    actions.append(actionButton(t("前往圖種範例"), () => {
      showKindPicker(true);
      kindPickerOptions.querySelector(".kind-card")?.focus();
    }));
    actions.hidden = false;
  }
}

async function detect(selected, state) {
  try {
    const url = "/api/v1/detect?" + new URLSearchParams({name: selected.name});
    const response = await fetch(url, {
      method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: selected,
      signal: state.controller.signal
    });
    if (response.status === 404 || response.status === 415) {
      state.retryable = false;
      throw new Error("這個本機工作階段尚未載入自動判斷。請用新版啟動器重新開啟，或在本頁手動選擇圖種。");
    }
    const data = await response.json().catch(() => null);
    if (!response.ok || !data || !Object.hasOwn(data, "kind")) {
      throw new Error(data?.message || "無法辨識這個檔案。請重試或手動選擇圖種。");
    }
    state.prediction = {
      ...data, kind: routeLabels.has(data.kind) ? data.kind : null,
      alternatives: Array.isArray(data.alternatives) ? data.alternatives : [],
      reason: typeof data.reason === "string" ? data.reason : ""
    };
  } catch (error) {
    if (state.controller.signal.aborted) return;
    state.error = error instanceof TypeError ? "無法連線至本機判斷服務。請重試或手動選擇圖種。" : error.message;
  }
  if (file.files[0] !== selected || detections.get(selected) !== state) return;
  activeDetection = undefined;
  updateAnalysisControls();
  updateDetection();
  revealAmbiguousKind(state.prediction);
  if (kind.value === "auto") analyzeSelected();
}

function refreshInputRoute(retry = false) {
  const selected = file.files[0];
  if (activeDetection && (retry || activeDetection !== selected)) {
    detections.get(activeDetection).controller.abort();
    detections.delete(activeDetection);
    activeDetection = undefined;
  }
  if (kind.value === "auto" && usableFile(selected) && (retry || !detections.has(selected))) {
    const state = {controller: new AbortController()};
    activeDetection = selected;
    detections.set(selected, state);
    void detect(selected, state);
  }
  updateAnalysisControls();
  updateDetection();
}

function selectKind(next) {
  const selected = file.files[0];
  const route = next === "auto" ? detections.get(selected)?.prediction?.kind : next;
  const reuseResult = result && result.kind === route;
  if (predictionRunning || (selected && !reuseResult && !window.TestWorkspace.canReplacePrediction())) {
    kind.value = selectedKind;
    return;
  }
  kind.value = selectedKind = next;
  showKindPicker(false);
  if (selected && !reuseResult) {
    window.TestWorkspace.clearPrediction();
    window.AnalysisWorkspace.clearPrediction();
  }
  refreshInputRoute();
  revealAmbiguousKind(detections.get(selected)?.prediction);
  if (!reuseResult) analyzeSelected();
}

kind.addEventListener("change", () => selectKind(kind.value));
for (const {input, tile, feedback} of uploadFields) {
  const locked = () => input.disabled || tile.hidden || window.TestWorkspace?.uploadLocked;
  input.addEventListener("change", () => {
    feedback.textContent = "";
  });
  tile.addEventListener("dragover", event => {
    if (!event.dataTransfer?.types.includes("Files")) return;
    event.preventDefault();
    const available = !locked();
    tile.classList.toggle("is-dragging", available);
    event.dataTransfer.dropEffect = available ? "copy" : "none";
  });
  tile.addEventListener("dragleave", event => {
    if (!tile.contains(event.relatedTarget)) tile.classList.remove("is-dragging");
  });
  tile.addEventListener("drop", event => {
    tile.classList.remove("is-dragging");
    if (!event.dataTransfer?.types.includes("Files")) return;
    event.preventDefault();
    if (locked()) return;
    const dropped = event.dataTransfer.files;
    if (dropped.length !== 1) {
      feedback.textContent = t("請一次拖入一個檔案。");
      return;
    }
    input.files = dropped;
    input.dispatchEvent(new Event("change", {bubbles: true}));
  });
}
amesRed.addEventListener("change", showRedHelp);
refreshInputRoute();

// The same-origin result archive is written by serve.collect into a seekable buffer.
// Each ZIP member consequently has its compressed size in its local header.
async function readResultMasks(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("無法讀取本次分析的遮罩 ZIP。");
  const bytes = await response.arrayBuffer();
  const header = new DataView(bytes);
  const masks = new Map();
  const decoder = new TextDecoder();
  let offset = 0;
  while (offset + 30 <= bytes.byteLength && header.getUint32(offset, true) === 0x04034b50) {
    const flags = header.getUint16(offset + 6, true);
    const method = header.getUint16(offset + 8, true);
    const compressed = header.getUint32(offset + 18, true);
    const size = header.getUint32(offset + 22, true);
    const nameStart = offset + 30;
    const nameEnd = nameStart + header.getUint16(offset + 26, true);
    const start = nameEnd + header.getUint16(offset + 28, true);
    const end = start + compressed;
    if ((flags & 9) || end > bytes.byteLength) throw new Error("遮罩 ZIP 格式有誤。");
    const name = decoder.decode(new Uint8Array(bytes, nameStart, nameEnd - nameStart));
    if (/^(specialized|gray|fusion)\/(red|cyan|green|drag|purple)\.png$/.test(name)) {
      if (masks.has(name) || ![0, 8].includes(method) || size > 32 * 1024 * 1024) {
        throw new Error("遮罩 ZIP 圖層格式有誤。");
      }
      masks.set(name, {data: new Uint8Array(bytes, start, compressed), method, size});
    }
    offset = end;
  }
  if (offset + 4 > bytes.byteLength || header.getUint32(offset, true) !== 0x02014b50) {
    throw new Error("遮罩 ZIP 不完整。");
  }
  return masks;
}

async function readMaskPreview(entry, original, dimensions) {
  if (!entry) throw new Error("結果缺少已記錄的遮罩 PNG。");
  let blob = new Blob([entry.data], {type: "image/png"});
  if (entry.method === 8) {
    blob = await new Response(blob.stream().pipeThrough(new DecompressionStream("deflate-raw"))).blob();
  }
  if (blob.size !== entry.size) throw new Error("遮罩 PNG 長度有誤。");
  const bitmap = await createImageBitmap(blob);
  try {
    if (bitmap.width !== dimensions[0] || bitmap.height !== dimensions[1]) throw new Error("遮罩與原圖尺寸不符。");
    const preview = document.createElement("canvas");
    preview.width = original.naturalWidth;
    preview.height = original.naturalHeight;
    const context = preview.getContext("2d");
    context.imageSmoothingEnabled = false;
    context.drawImage(bitmap, 0, 0, preview.width, preview.height);
    return preview;
  } finally {
    bitmap.close();
  }
}

function createPreviewSource(packet) {
  const original = new Image();
  original.src = "data:image/webp;base64," + packet.images.original;
  const ready = original.decode();
  let archive;
  const masks = new Map();
  const humanMasks = new Map();
  async function loadHuman(key) {
    const {url} = packet.human.layers[key];
    if (!humanMasks.has(url)) {
      const image = new Image();
      image.src = url;
      const decoded = Promise.all([ready, image.decode()]).then(() => image);
      humanMasks.set(url, decoded.catch(error => {
        humanMasks.delete(url);
        throw error;
      }));
    }
    return {key, mask: await humanMasks.get(url)};
  }
  async function load(method, key) {
    const path = method + "/" + key + ".png";
    if (!masks.has(path)) {
      archive ??= readResultMasks(packet.download).catch(error => {
        archive = null;
        throw error;
      });
      const decoded = Promise.all([ready, archive]).then(([, entries]) =>
        readMaskPreview(entries.get(path), original, packet.dimensions));
      masks.set(path, decoded.catch(error => {
        masks.delete(path);
        throw error;
      }));
    }
    return {key, mask: await masks.get(path), pixels: packet.layers[key][method].pixels};
  }
  return {original, load, loadHuman};
}

function colorNames(keys) {
  const names = keys.map(key => t(window.MaskOverlay.layers[key][0].split(" · ")[0]));
  return new Intl.ListFormat(document.documentElement.lang || "zh-Hant").format(names);
}

function joinSentences(parts) {
  const separator = document.documentElement.lang.startsWith("zh") ? "。" : ". ";
  return parts.length ? parts.join(separator) + separator.trimEnd() : "";
}

function methodCoverage(packet, method, selected) {
  const positive = [], empty = [], missing = [], unassessed = [], review = [];
  for (const key of selected) {
    const info = packet.layers[key]?.[method];
    const pixels = info?.pixels;
    if (["unassessed", "unsupported", "not_supported", "independent_identity_unvalidated"].includes(info?.status)) {
      unassessed.push(key);
    } else if (!(pixels > 0) && info?.status?.startsWith("review")) {
      review.push(key);
    } else if (pixels == null) missing.push(key);
    else if (pixels === 0) empty.push(key);
    else positive.push(key);
  }
  const parts = [];
  if (positive.length) parts.push(t("{colors}有遮罩", {colors: colorNames(positive)}));
  if (empty.length) parts.push(t("{colors}為空罩", {colors: colorNames(empty)}));
  if (review.length) parts.push(t("{colors}待複核", {colors: colorNames(review)}));
  if (unassessed.length) parts.push(t("{colors}未評估", {colors: colorNames(unassessed)}));
  if (missing.length) parts.push(t("{colors}未提供遮罩", {colors: colorNames(missing)}));
  return {positive, label: joinSentences(parts)};
}

function analysisLayerNames(packet) {
  const names = {};
  if (packet.layers.red?.scope?.includes("環帶")) names.red = "紅 · 端面分析環帶（ROI）";
  if (packet.layers.red?.scope?.includes("照片端面粗")) names.red = "紅 · 端面粗區域（ROI）";
  if (packet.layers.cyan?.scope?.includes("照片擊針區粗")) names.cyan = "青 · 擊針粗區域（ROI）";
  return names;
}

function localizedScope(scope) {
  const paired = " · 同枚配準";
  if (scope.endsWith(paired)) {
    return t("{scope} · 同枚配準", {scope: translateServer(scope.slice(0, -paired.length), "所選遮罩的分析範圍。")});
  }
  return translateServer(scope, "所選遮罩的分析範圍。");
}

function resultImage(encoded, title, dimensions) {
  const image = document.createElement("img");
  image.alt = title;
  image.src = "data:image/webp;base64," + encoded;
  [image.width, image.height] = dimensions;
  return image;
}

async function paintMethod(source, packet, method, positive, placeholder, revision, title, single) {
  try {
    const masks = [];
    for (const key of positive) {
      if (revision !== renderRevision) return;
      masks.push(await source.load(method, key));
    }
    if (revision !== renderRevision) return;
    const arrowOnly = method !== "gray" && packet.dragDirectionAnchor === "purple";
    const canvas = window.MaskOverlay.draw(source.original, masks, packet.dragDirection?.[method], arrowOnly);
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "dragDirection" in canvas.dataset ? title + " · " + t("擊針拖痕方向") : title);
    placeholder.replaceWith(canvas);
  } catch {
    if (revision !== renderRevision) return;
    const fallback = single?.[method]?.image;
    if (fallback) placeholder.replaceWith(resultImage(fallback, title, packet.dimensions));
    else placeholder.textContent = t("疊圖載入失敗，可切換單層檢視。");
  }
}

function resultCard(key, title) {
  const figure = document.createElement("figure");
  figure.dataset.panel = key;
  const caption = document.createElement("figcaption");
  const heading = document.createElement("strong");
  heading.textContent = title;
  caption.append(heading);
  const frame = document.createElement("div");
  frame.className = "library-frame raster-frame";
  frame.style.setProperty("--raster-ratio", result.dimensions.join(" / "));
  const note = document.createElement("p");
  note.className = "column-source";
  figure.append(caption, frame, note);
  return {figure, frame, note};
}

function sourceCard(key, title, image) {
  const card = resultCard(key, title);
  card.frame.append(resultImage(image, title, result.dimensions));
  return card.figure;
}

function methodCard(key, title, method, selected, revision) {
  const {figure, frame, note} = resultCard(key, title);
  const coverage = methodCoverage(result, method, selected);
  const bundle = selected.length === 1 ? result.layers[selected[0]] : null;
  const info = bundle?.[method];
  const parts = [];
  if (key === "current") parts.push(t(method === "gray" ? "既有灰階候選" : "圖種專用模型"));
  if (info) {
    const status = states[info.status] ? t(states[info.status]) : (coverage.positive.length ? t("候選") : coverage.label);
    parts.push(info.pixels == null ? status : status + " · " + info.pixels.toLocaleString(document.documentElement.lang || "zh-Hant") + " px");
  } else if (coverage.label) {
    parts.push(coverage.label);
  }
  if (coverage.positive.includes("drag") && result.dragDirection && !result.dragDirection[method]) {
    parts.push(t("拖痕方向待複核"));
  }
  if (method !== "gray" && result.dragDirectionAnchor === "purple" && coverage.positive.includes("purple")) {
    parts.push(t("紫色是中央凹區外觀，剪切成因待複核。"));
  }
  note.textContent = parts.join(" · ");
  if (!coverage.positive.length) {
    frame.append(resultImage(result.images.original, t("{title} · 來源影像", {title}), result.dimensions));
  } else {
    const placeholder = document.createElement("span");
    placeholder.textContent = t("正在疊合遮罩…");
    frame.append(placeholder);
    previewMasks ??= createPreviewSource(result);
    paintMethod(previewMasks, result, method, coverage.positive, placeholder, revision, title, bundle);
  }
  return figure;
}

async function paintHuman(source, entries, keys, missing, frame, note, revision) {
  const outcomes = await Promise.allSettled(keys.map(key => source.loadHuman(key)));
  if (revision !== renderRevision) return;
  const ready = [];
  const failed = [];
  outcomes.forEach((outcome, index) => {
    if (outcome.status === "fulfilled") ready.push(outcome.value);
    else failed.push(keys[index]);
  });
  const parts = [];
  if (ready.length) {
    const canvas = window.MaskOverlay.draw(source.original, ready);
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", t("人工標記"));
    frame.replaceChildren(canvas);
    for (const {key} of ready) {
      let label = translateServer(entries[key].label || "人工標記", "人工標記");
      if (canvas.emptyLayers.includes(key)) label = t("{label}（空遮罩）", {label});
      parts.push(colorNames([key]) + " · " + label);
    }
  }
  if (failed.length) parts.push(t("{colors}的人工標記圖檔讀取失敗", {colors: colorNames(failed)}));
  if (missing.length) parts.push(t("{colors}未提供人工標記", {colors: colorNames(missing)}));
  note.textContent = joinSentences(parts);
}

function humanCard(selected, revision) {
  const {figure, frame, note} = resultCard("reference", t("人工標記"));
  frame.append(resultImage(result.images.original, t("人工標記底圖"), result.dimensions));
  if (!selected.length) return figure;
  const {layers, note: referenceNote} = result.human;
  const known = selected.filter(key => layers[key]?.url);
  if (!known.length) {
    note.textContent = Object.keys(layers).length ? t("所選圖層未提供人工標記。") :
      translateServer(referenceNote || "此圖未提供可對位的人工標記。", "此圖未提供可對位的人工標記。");
    return figure;
  }
  note.textContent = t("正在載入人工標記…");
  previewMasks ??= createPreviewSource(result);
  const missing = selected.filter(key => !layers[key]?.url);
  paintHuman(previewMasks, layers, known, missing, frame, note, revision).catch(() => {
    if (revision === renderRevision) note.textContent = t("無法顯示所選的人工標記。");
  });
  return figure;
}

function renderOtherMethods() {
  const cards = get("analysis-other-cards");
  if (!result || !get("analysis-other").open) {
    cards.replaceChildren();
    return;
  }
  const selected = layerChecks.selected();
  const others = Object.keys(methods).filter(method => method !== result.primaryMethod);
  cards.replaceChildren(sourceCard("grayInput", t("灰階副本"), result.images.grayInput),
    ...others.map(method => methodCard(method, t(methods[method]), method, selected, renderRevision)));
}
get("analysis-other").addEventListener("toggle", renderOtherMethods);

function render() {
  const revision = ++renderRevision;
  const selected = layerChecks.selected();
  const bundle = selected.length === 1 ? result.layers[selected[0]] : null;
  const legend = get("analysis-legend");
  legend.hidden = selected.length < 2;
  if (!legend.hidden) window.MaskOverlay.legend(legend, selected);
  get("cards").replaceChildren(sourceCard("original", t("原圖"), result.images.original),
    humanCard(selected, revision), methodCard("current", t("程式預測"), result.primaryMethod, selected, revision));
  renderOtherMethods();
  get("scope").textContent = selected.length
    ? (bundle?.scope ? localizedScope(bundle.scope) : "")
    : t("目前未勾選遮罩。");
  const warning = get("layer-warning");
  const layerWarning = selected.includes("green") && result.layers.green?.warning;
  warning.hidden = !layerWarning;
  warning.textContent = layerWarning ? t("{warning}。覆蓋角 {coverage}°，可評 {evaluable}°。", {
    warning: translateServer(layerWarning.message, "需要複核遮罩"),
    coverage: layerWarning.coverageDegrees,
    evaluable: layerWarning.evaluableDegrees
  }) : "";
  const trial = selected.includes("drag") ? result.singleBlueTrial : null;
  const trialNote = get("blue-trial");
  trialNote.hidden = !trial;
  trialNote.textContent = trial ? t("獨立仿真盲測 {positives} 枚陽性、{negatives} 枚陰性。藍色平均 Dice {dice}%。陰性 ≥8 px 誤報由 {before} 降至 {after} 枚。", {
    positives: trial.positiveCount, negatives: trial.negativeCount,
    dice: (trial.trialDice * 100).toLocaleString(document.documentElement.lang || "zh-Hant", {minimumFractionDigits: 2, maximumFractionDigits: 2}),
    before: trial.primaryFalse8, after: trial.trialFalse8
  }) : "";
  const relation = bundle?.fusion?.agreement;
  get("verdict").textContent = relation == null ? "" : t("專用與灰階遮罩 Dice 一致度 {value}。", {
    value: relation.toLocaleString(document.documentElement.lang || "zh-Hant", {minimumFractionDigits: 3, maximumFractionDigits: 3})
  });
}

function pairBody(primary, ring) {
  const header = new DataView(new ArrayBuffer(8));
  header.setUint32(0, primary.size);
  header.setUint32(4, ring.size);
  return new Blob([header.buffer, primary, ring]);
}

async function submit(primary, ring, route, illumination, redProfile, credit, name = primary?.name) {
  if (!primary || (route === "photo_pair" && !ring)) throw new Error("請提供所需檔案。");
  if (!primary.size || primary.size > maximum || (ring && (!ring.size || ring.size > maximum))) {
    throw new Error("每份輸入須小於 35 MB。");
  }
  const human = Promise.resolve().then(() =>
    window.ComparisonReference.forInput(primary, route, redProfile, ring, illumination))
    .catch(() => ({layers: {}, note: "人工標記索引讀取失敗。"}));
  const body = route === "photo_pair" ? pairBody(primary, ring) : primary;
  const params = new URLSearchParams({kind:route, light:illumination, red:redProfile, name:name || "input", test:"1"});
  if (ring && route === "photo_pair") params.set("partnerName", ring.name || "ring-photo");
  const response = await fetch("/analyze?" + params, {
    method: "POST", headers: {"Content-Type": "application/octet-stream"}, body
  });
  const attempt = await response.json();
  if (!response.ok) throw new Error(attempt.message || "執行失敗。");
  return {
    ...attempt, human: await human,
    primaryMethod: ["height_palette", "assignment_gray"].includes(route) ? "gray" : "specialized", credit
  };
}

function updatePredictionHeading() {
  const pair = result.pair ? " · " + t(result.pair.used ? "已使用同枚配準" : "採單張側光") : "";
  get("result-route").textContent = translateServer(result.route, "影像分析") + " · " + result.dimensions.join(" × ") + " px" + pair;
  get("result-credit").textContent = result.credit ? translateServer(result.credit, "隨附範例") : "";
  get("result-credit").hidden = !result.credit;
}

function showPrediction(packet) {
  result = packet;
  renderRevision++;
  if (!packet) {
    get("results").hidden = true;
    return;
  }
  previewMasks = null;
  get("download").href = result.download;
  updatePredictionHeading();
  layerChecks.configure([...Object.keys(result.layers), ...Object.keys(result.human.layers)], analysisLayerNames(result));
  layerChecks.setSelection("all");
  get("results").hidden = false;
  render();
}

function updatePredictionStatus() {
  get("status").textContent = predictionStatus ? translateServer(predictionStatus, "執行失敗。") : "";
}

function setPredictionStatus(message) {
  predictionStatus = message;
  updatePredictionStatus();
}

async function run(action) {
  if (predictionRunning || !window.TestWorkspace.canReplacePrediction()) return;
  predictionRunning = true;
  const controls = [sampleButton, kind, file, partner, get("light"), amesRed];
  for (const control of controls) control.disabled = true;
  updateAnalysisControls();
  form.setAttribute("aria-busy", "true");
  showPrediction(null);
  window.TestWorkspace.clearPrediction();
  setPredictionStatus("正在執行圖種專用與灰階分支。");
  try {
    const packet = await action();
    showPrediction(packet);
    window.TestWorkspace.receivePrediction(packet);
    setPredictionStatus("分析完成。可檢查、下載或儲存結果。");
  } catch (error) {
    setPredictionStatus(error instanceof TypeError ? "無法連線至本機分析服務。請稍後再試。" : error.message);
  } finally {
    predictionRunning = false;
    for (const control of controls) control.disabled = false;
    updateAnalysisControls();
    form.setAttribute("aria-busy", "false");
  }
}

window.AnalysisWorkspace = {
  inputChanged() {
    showKindPicker(false);
    refreshInputRoute();
    analyzeSelected();
  },
  clearPrediction() {
    setPredictionStatus("");
    showPrediction(null);
  },
  selectedLayer() {
    const selected = layerChecks.selected();
    return selected.length === 1 ? selected[0] : undefined;
  },
};

function analyzeSelected() {
  const route = resolvedRoute();
  if (!canAnalyze(route)) return;
  const primary = file.files[0];
  const pair = route === "photo_pair" ? partner.files[0] : null;
  const illumination = route === "photo" ? get("light").value : "unknown";
  const redProfile = isAmes(route) ? amesRed.value : "official";
  void run(() => submit(primary, pair, route, illumination, redProfile));
}

form.addEventListener("submit", event => event.preventDefault());
button.addEventListener("click", analyzeSelected);

async function exampleAsset(name) {
  const request = await fetch("/examples/" + encodeURIComponent(name));
  if (!request.ok) throw new Error("此範例未隨目前版本提供。");
  const data = await request.blob();
  return new File([data], name, {type:data.type});
}

sampleButton.addEventListener("click", () => {
  const active = examples[Number(get("sample").value)];
  if (!active) return;
  run(async () => {
    showKindPicker(false);
    file.value = "";
    partner.value = "";
    window.TestWorkspace.nameExample(active.file);
    refreshInputRoute();
    const [image, ring] = await Promise.all([exampleAsset(active.file), active.partner ? exampleAsset(active.partner) : null]);
    return submit(image, ring, active.kind, active.light || "unknown", active.red || "official", active.credit);
  });
});
function localizeExamples() {
  const select = get("sample");
  const selected = select.value;
  select.replaceChildren(...examples.map((item, index) => new Option(translateServer(item.label, "隨附範例"), index)));
  if (selected !== "") select.value = selected;
}

window.addEventListener("languagechange", () => {
  updateAnalysisControls();
  updateDetection();
  updatePredictionStatus();
  localizeExamples();
  for (const {feedback} of uploadFields) {
    if (feedback.textContent) feedback.textContent = t("請一次拖入一個檔案。");
  }
  layerChecks.localize();
  if (result) {
    updatePredictionHeading();
    render();
  }
});

fetch("/examples").then(response => response.json()).then(items => {
  if (!items.length) return;
  examples = items;
  localizeExamples();
  get("sample-box").hidden = false;
}).catch(() => {});
