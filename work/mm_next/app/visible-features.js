"use strict";

// A separate 2D image workflow. No project mask names or prediction state are used.
window.VisibleFeatures = (() => {
  const {t} = window.I18n;
  const get = id => document.getElementById("visible-" + id);
  const dialog = get("dialog");
  const picker = get("file");
  const stage = get("stage");
  const stack = get("stack");
  const base = get("base");
  const controls = get("layers");
  const opacity = get("opacity");
  const native = get("native");
  const names = {dark: "局部暗區", bright: "局部亮區", texture: "密集紋理"};
  let request;
  let sourcePath;

  function clear() {
    request?.abort();
    request = null;
    get("results").hidden = true;
    controls.replaceChildren();
    stack.replaceChildren(base);
    base.width = base.height = 0;
    native.checked = false;
    stage.classList.remove("native-size");
    opacity.value = 60;
    setOpacity();
  }

  function setOpacity() {
    stack.style.setProperty("--visible-opacity", opacity.valueAsNumber / 100);
  }

  function addLayer(key, {pixels, pngBase64}, filename) {
    const title = t(names[key]);
    const url = "data:image/png;base64," + pngBase64;
    const overlay = document.createElement("div");
    overlay.className = "visible-mask " + key;
    overlay.style.maskImage = 'url("' + url + '")';
    stack.append(overlay);

    const row = document.createElement("div");
    row.className = "visible-layer " + key;
    const label = document.createElement("label");
    label.className = "visible-switch";
    const toggle = document.createElement("input");
    toggle.type = "checkbox";
    toggle.id = "visible-" + key;
    toggle.checked = true;
    toggle.addEventListener("change", () => { overlay.hidden = !toggle.checked; });
    const detail = document.createElement("span");
    const count = document.createElement("small");
    count.textContent = pixels.toLocaleString(window.I18n.locale) + " px";
    detail.append(title, count);
    label.append(toggle, detail);
    const download = document.createElement("a");
    download.id = toggle.id + "-png";
    download.href = url;
    download.download = filename.replace(/\.[^.]+$/, "") + "-" + key + ".png";
    download.textContent = "PNG ↓";
    download.setAttribute("aria-label", t("下載 {layer} PNG", {layer: title}));
    row.append(label, download);
    controls.append(row);
  }

  async function loadLibraryImage(path, signal) {
    const response = await fetch(path, {signal});
    if (!response.ok) throw new Error("Image unavailable");
    return response.blob();
  }

  async function segment(filename, file, path) {
    clear();
    sourcePath = path;
    request = new AbortController();
    const {signal} = request;
    const status = get("status");
    status.textContent = t("正在分割明暗與紋理…");
    get("source").textContent = filename;
    if (!dialog.open) dialog.showModal();
    try {
      const blob = file || await loadLibraryImage(path, signal);
      if (signal.aborted) return;
      if (!blob.size || blob.size > 35 * 1024 * 1024) {
        status.textContent = t("檔案須大於 0 且不超過 35 MB。");
        return;
      }
      const response = await fetch("/api/v1/visible-features", {
        method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: blob, signal
      });
      if (signal.aborted) return;
      if (!response.ok) {
        status.textContent = t(response.status === 429 ? "本機服務忙碌中，請稍後再試。" :
          response.status === 422 ? "請選擇單張 PNG、JPEG、WebP、BMP 或 TIFF，短邊至少 32 像素，總像素不超過 1,600 萬。" :
          "無法分割影像，請確認檔案與本機服務。");
        return;
      }
      const {width, height, layers} = await response.json();
      if (signal.aborted) return;
      // Some browsers cannot decode TIFF. Keep the mask downloads in that case.
      const bitmap = await createImageBitmap(blob).catch(() => null);
      try {
        if (signal.aborted || !dialog.open) return;
        base.width = width;
        base.height = height;
        const aligned = bitmap && bitmap.width === width && bitmap.height === height;
        if (aligned) base.getContext("2d").drawImage(bitmap, 0, 0);
        status.textContent = aligned ? "" : t("瀏覽器無法顯示原圖，僅顯示遮罩。仍可下載各層 PNG。");
        get("source").textContent = filename + " · " + width + " × " + height + " px";
        stack.style.setProperty("--visible-ratio", width / height);
        stack.style.setProperty("--visible-width", width + "px");
        for (const key of Object.keys(names)) addLayer(key, layers[key], filename);
        get("results").hidden = false;
      } finally {
        bitmap?.close();
      }
    } catch {
      if (!signal.aborted) status.textContent = t("無法分割影像，請確認檔案與本機服務。");
    }
  }

  get("close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => { if (!dialog.open) clear(); });
  opacity.addEventListener("input", setOpacity);
  native.addEventListener("change", () => stage.classList.toggle("native-size", native.checked));
  get("upload").addEventListener("click", () => picker.click());
  picker.addEventListener("change", () => {
    const file = picker.files[0];
    picker.value = "";
    if (file) void segment(file.name, file);
  });

  const library = get("library");
  let currentPath;
  return {
    selectLibrary(path, filename) {
      if (path === currentPath) return;
      currentPath = path;
      if (dialog.open && sourcePath && sourcePath !== path) dialog.close();
      library.disabled = !path;
      library.onclick = path ? () => segment(filename, null, path) : null;
    }
  };
})();
