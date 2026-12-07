"use strict";

window.TestWorkspace = (() => {
  const i18n = window.I18n;
  const {t, server} = i18n;
  const el = id => document.getElementById(id);
  const image = el("image");
  const partner = el("partner");
  const nameInput = el("test-name");
  const save = el("test-save");
  const feedback = el("test-save-status");
  const list = el("test-saved-case");
  const open = el("test-open-saved");
  const historyStatus = el("test-saved-status");
  const detail = el("test-saved-preview");
  const initial = new URLSearchParams(location.search);
  const maskLabels = window.MaskOverlay.layers;
  let active = false;
  let testInputs;
  let analysisInputs;
  let draft = null;
  let saved = null;
  let saving = false;
  let selectedPrimary = null;
  let selectedPartner = null;
  let namedFor = null;
  let currentSaved = initial.get("testCase");
  let displayedEntry;
  let availableTests;
  let feedbackMessage = {text:""};
  let historyMessage = {text:""};
  let listRequest = 0;
  let detailRequest = 0;

  function renderMessage(node, {text, vars, fallback}) {
    node.textContent = fallback ? server(text, fallback) : t(text, vars);
  }

  function say(text, vars, fallback) {
    feedbackMessage = {text, vars, fallback};
    renderMessage(feedback, feedbackMessage);
    feedback.hidden = !active || !feedback.textContent;
  }

  function sayHistory(text, fallback) {
    historyMessage = {text, fallback};
    renderMessage(historyStatus, historyMessage);
  }

  function sync() {
    const pendingName = nameInput.value.trim();
    const sameSavedName = saved?.name === pendingName;
    save.hidden = !active || !draft;
    save.disabled = saving || !draft || sameSavedName || !pendingName;
    save.textContent = t(saved ? (sameSavedName ? "已儲存" : "另存測試結果") : "儲存測試結果");
    if (active) el("edit-predicted").hidden = !saved;
    nameInput.disabled = saving;
    feedback.hidden = !active || !feedback.textContent;
  }

  function canReplacePrediction() {
    if (saving) return false;
    return !draft || !!saved || confirm(t("這次的測試結果尚未儲存。要捨棄並開始新的測試嗎？"));
  }

  function clearPrediction() {
    draft = null;
    saved = null;
    say("");
    sync();
  }

  function assign(input, picked) {
    const files = new DataTransfer();
    if (picked) files.items.add(picked);
    input.files = files.files;
  }

  function formInputs() {
    return {
      kind: el("kind").value, light: el("light").value, red: el("ames-red").value,
      primary: image.files[0], partner: partner.files[0]
    };
  }

  function restoreInputs(state) {
    el("kind").value = state.kind;
    el("light").value = state.light;
    el("ames-red").value = state.red;
    assign(image, state.primary);
    assign(partner, state.partner);
    window.AnalysisWorkspace.refreshInput();
  }

  function makeName(file) {
    const stem = file.name.replace(/\.[^.]+$/, "");
    return stem.slice(0, nameInput.maxLength > 0 ? nameInput.maxLength : 80);
  }

  function changeFile(input) {
    if (!active) return;
    const old = input === image ? selectedPrimary : selectedPartner;
    const picked = input.files[0] || null;
    if (picked === old) return;
    if (!canReplacePrediction()) {
      assign(input, old);
      return;
    }
    clearPrediction();
    window.AnalysisWorkspace.clearTestPrediction();
    if (input === image) {
      selectedPrimary = picked;
      if (namedFor || !nameInput.value) nameInput.value = picked ? makeName(picked) : "";
      namedFor = picked;
    } else {
      selectedPartner = picked;
    }
  }

  async function request(url, body) {
    const response = await fetch(url, body ? {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
    } : undefined);
    if (!response.ok) {
      const payload = await response.json().catch(() => null);
      throw new Error(payload?.message || "這次無法讀取或儲存測試資料。");
    }
    return response.json();
  }

  function resultURL(name) {
    return "/test-results/" + encodeURIComponent(name);
  }

  function timeLabel(value) {
    return new Date(value).toLocaleString(i18n.locale, {dateStyle:"short",timeStyle:"short"});
  }

  function currentUrl(name) {
    if (!active) return;
    const url = new URL(location.href);
    url.searchParams.set("mode", "test");
    url.searchParams.set("testCase", name);
    history.replaceState(null, "", url);
  }

  function node(tag, text, name) {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (name) element.className = name;
    return element;
  }

  function link(label, href, fileName) {
    const result = node("a", label);
    result.href = href;
    if (fileName) result.download = fileName;
    return result;
  }

  function baseName(path, fallback) {
    return typeof path === "string" && path ? path.split("/").pop() : fallback;
  }

  function figure(label, url, dimensions) {
    const frame = node("div", "", "library-frame raster-frame");
    frame.style.setProperty("--raster-ratio", dimensions.join(" / "));
    const img = node("img");
    img.src = url;
    img.alt = label;
    [img.width, img.height] = dimensions;
    frame.append(img);
    const card = node("figure");
    card.append(node("figcaption", label), frame);
    return card;
  }

  function show(entry) {
    currentSaved = entry.name;
    currentUrl(entry.name);
    if ([...list.options].some(option => option.value === entry.name)) list.value = entry.name;
    open.disabled = !list.value;
    displayedEntry = entry;
    renderPreview(entry);
    sayHistory("");
  }

  function renderPreview(entry) {
    detail.replaceChildren();
    const urls = entry.urls;
    const actions = node("div", "", "test-saved-toolbar");
    actions.append(
      link(t("編輯遮罩"), urls.editor || "/?" + new URLSearchParams({editTest:entry.name})),
      link(t("下載測試 ZIP"), urls.download, entry.name + ".zip"),
      link(t("下載全部遮罩疊圖"), urls.combined, baseName(entry.combined, "all-masks.png"))
    );
    const images = node("div", "", "test-saved-grid");
    const dimensions = [entry.width, entry.height];
    images.append(figure(t("原圖"), urls.display, dimensions), figure(t("全部遮罩疊圖"), urls.combined, dimensions));
    const downloads = node("div", "", "test-masks");
    for (const [index, url] of (Array.isArray(urls.originals) ? urls.originals : Object.values(urls.originals || {})).entries()) {
      downloads.append(link(t(index ? "下載配對原檔" : "下載原檔"), url,
        baseName(entry.originals?.[index], index ? "partner-file" : "original-file")));
    }
    for (const [key, url] of Object.entries(urls.masks || {})) {
      const layer = t(maskLabels[key]?.[0] || key);
      downloads.append(link(t("下載 {layer} PNG", {layer}), url, baseName(entry.masks?.[key], key + ".png")));
    }
    detail.append(
      node("h3", entry.name),
      node("p", [server(entry.route, "測試結果"), dimensions.join(" × ") + " px", timeLabel(entry.updatedAt)].join(" · "), "scope"),
      actions, images, downloads
    );
    if (!Object.keys(urls.masks || {}).length) detail.append(node("p", t("此次未產生可儲存的遮罩。"), "scope"));
    detail.hidden = false;
  }

  async function reopen(name) {
    if (!name) return;
    const requestId = ++detailRequest;
    sayHistory("正在載入已儲存的測試…");
    try {
      const entry = await request(resultURL(name));
      if (requestId === detailRequest && active) show(entry);
    } catch (error) {
      if (requestId !== detailRequest || !active) return;
      detail.hidden = true;
      sayHistory(error.message, "無法開啟已儲存的測試。");
    }
  }

  async function refresh() {
    const requestId = ++listRequest;
    try {
      const entries = await request("/test-results");
      if (requestId !== listRequest) return;
      availableTests = entries;
      renderHistoryList(currentSaved);
      if (!entries.length) sayHistory("儲存測試後，可從這裡重開。");
      else if (!currentSaved) sayHistory("");
    } catch (error) {
      if (requestId === listRequest && active) sayHistory(error.message, "無法讀取已儲存的測試清單。");
    }
  }

  function renderHistoryList(preferred) {
    if (!availableTests) return;
    const placeholder = new Option(t(availableTests.length ? "選擇測試" : "尚無已儲存的測試"), "");
    const options = availableTests.map(entry => new Option(entry.name + " · " + timeLabel(entry.updatedAt), entry.name));
    list.replaceChildren(placeholder, ...options);
    list.disabled = !availableTests.length;
    if (availableTests.some(entry => entry.name === preferred)) list.value = preferred;
    open.disabled = !list.value;
  }

  function localize() {
    el("submit").textContent = t(active ? "執行測試" : "執行比較");
    renderMessage(feedback, feedbackMessage);
    renderMessage(historyStatus, historyMessage);
    renderHistoryList(list.value);
    if (displayedEntry && !detail.hidden) renderPreview(displayedEntry);
    sync();
  }

  image.addEventListener("change", () => changeFile(image));
  partner.addEventListener("change", () => changeFile(partner));
  nameInput.addEventListener("input", sync);
  list.addEventListener("change", () => { open.disabled = !list.value; });
  open.addEventListener("click", () => void reopen(list.value));

  save.addEventListener("click", async () => {
    const name = nameInput.value.trim();
    if (saving || !draft || saved?.name === name) return;
    if (!name) {
      nameInput.focus();
      return;
    }
    const token = draft;
    saving = true;
    sync();
    say("正在儲存原檔、遮罩和疊圖…");
    try {
      const entry = await request("/test-results", {name, token});
      saved = entry;
      nameInput.value = entry.name;
      say("已儲存至 {path}", {path:"result/" + entry.name + "/"});
      detailRequest++;
      if (active) show(entry);
      else currentSaved = entry.name;
      void refresh();
    } catch (error) {
      say(error.message, undefined, "無法儲存這次的測試。");
      if (active) {
        nameInput.focus();
        nameInput.select();
      }
    } finally {
      saving = false;
      sync();
    }
  });

  window.addEventListener("beforeunload", event => {
    if (!draft || saved) return;
    event.preventDefault();
    event.returnValue = "";
  });
  window.addEventListener("languagechange", localize);

  return {
    setTesting(testing) {
      const changed = active !== testing;
      if (changed && testing) {
        analysisInputs = formInputs();
        testInputs ??= {...analysisInputs, kind:"auto", light:"unknown", red:"official", primary:null, partner:null};
        restoreInputs(testInputs);
        selectedPrimary = image.files[0] || null;
        selectedPartner = partner.files[0] || null;
      } else if (changed) {
        testInputs = formInputs();
        restoreInputs(analysisInputs);
      }
      active = testing;
      window.AnalysisWorkspace.setTesting(testing);
      el("test-fields").hidden = !testing;
      el("test-history").hidden = !testing;
      el("sample-box").hidden = testing || !el("sample").options.length;
      el("submit").textContent = t(testing ? "執行測試" : "執行比較");
      sync();
      if (!testing || !changed) return;
      void refresh();
      if (currentSaved) void reopen(currentSaved);
    },
    receivePrediction(packet) {
      draft = packet.testDraft || null;
      saved = null;
      say(draft ? "" : "無法建立本次的測試儲存資料。請重新執行。");
      sync();
    },
    openSavedEditor() {
      if (saved) location.href = saved.urls.editor || "/?" + new URLSearchParams({editTest:saved.name});
    },
    canReplacePrediction,
    clearPrediction,
    get uploadLocked() { return active && saving; }
  };
})();
