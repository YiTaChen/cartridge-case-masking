"use strict";

window.TestWorkspace = (() => {
  const i18n = window.I18n;
  const {t, server} = i18n;
  const el = id => document.getElementById(id);
  const image = el("image");
  const partner = el("partner");
  const nameInput = el("test-name");
  const save = el("test-save");
  const edit = el("edit-predicted");
  const feedback = el("test-save-status");
  const list = el("test-saved-case");
  const open = el("test-open-saved");
  const historyStatus = el("test-saved-status");
  const detail = el("test-saved-preview");
  const initial = new URLSearchParams(location.search);
  const maskLabels = window.MaskOverlay.layers;
  let savedVisible = false;
  let draft = null;
  let saved = null;
  let saving = false;
  let selectedPrimary = null;
  let selectedPartner = null;
  let namedFor = false;
  let currentSaved = initial.get("testCase") || initial.get("editTest");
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
    feedback.hidden = !feedback.textContent;
  }

  function sayHistory(text, fallback) {
    historyMessage = {text, fallback};
    renderMessage(historyStatus, historyMessage);
  }

  function sync() {
    const pendingName = nameInput.value.trim();
    const sameSavedName = saved?.name === pendingName;
    save.hidden = !draft;
    save.disabled = saving || !draft || sameSavedName || !pendingName;
    save.textContent = t(saved ? (sameSavedName ? "已儲存" : "另存結果") : "儲存結果");
    edit.hidden = !draft;
    edit.disabled = saving || !pendingName;
    edit.textContent = t(sameSavedName ? "編輯已儲存遮罩" : "儲存並編輯");
    nameInput.disabled = saving;
    feedback.hidden = !feedback.textContent;
  }

  function canReplacePrediction() {
    if (saving) return false;
    return !draft || !!saved || confirm(t("目前的分析結果尚未儲存。要捨棄並開始新的分析嗎？"));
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

  function makeName(filename) {
    const stem = filename.replace(/\.[^.]+$/, "");
    return stem.slice(0, nameInput.maxLength > 0 ? nameInput.maxLength : 80);
  }

  function changeFile(input) {
    const old = input === image ? selectedPrimary : selectedPartner;
    const picked = input.files[0] || null;
    if (picked === old) return;
    if (input.disabled || !canReplacePrediction()) {
      assign(input, old);
      return;
    }
    clearPrediction();
    window.AnalysisWorkspace.clearPrediction();
    if (input === image) {
      selectedPrimary = picked;
      if (namedFor || !nameInput.value) nameInput.value = picked ? makeName(picked.name) : "";
      namedFor = Boolean(picked);
    } else {
      selectedPartner = picked;
    }
    sync();
    window.AnalysisWorkspace.inputChanged();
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

  function show(entry, updateLocation) {
    currentSaved = entry.name;
    if (updateLocation) window.WorkspaceNavigation.show("saved", {selection:{testCase:entry.name}});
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
    const editResult = link(t("編輯遮罩"), urls.editor || "/?" + new URLSearchParams({editTest:entry.name}));
    editResult.addEventListener("click", event => {
      if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      void window.MaskWorkspace.open({id:entry.name}, {source:"test"});
    });
    actions.append(
      editResult,
      link(t("下載結果 ZIP"), urls.download, entry.name + ".zip"),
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
      node("p", [server(entry.route, "分析結果"), dimensions.join(" × ") + " px", timeLabel(entry.updatedAt)].join(" · "), "scope"),
      actions, images, downloads
    );
    if (!Object.keys(urls.masks || {}).length) detail.append(node("p", t("此次未產生可儲存的遮罩。"), "scope"));
    detail.hidden = false;
  }

  async function reopen(name, updateLocation = true) {
    if (!name) return;
    const requestId = ++detailRequest;
    sayHistory("正在載入已儲存的結果…");
    try {
      const entry = await request(resultURL(name));
      if (requestId === detailRequest && savedVisible) show(entry, updateLocation);
    } catch (error) {
      if (requestId !== detailRequest || !savedVisible) return;
      detail.hidden = true;
      sayHistory(error.message, "無法開啟已儲存的結果。");
    }
  }

  async function refresh() {
    const requestId = ++listRequest;
    try {
      const entries = await request("/test-results");
      if (requestId !== listRequest) return;
      availableTests = entries;
      renderHistoryList(currentSaved);
      if (!entries.length) sayHistory("儲存分析結果後，可從這裡重開。");
      else if (!currentSaved) sayHistory("");
    } catch (error) {
      if (requestId === listRequest && savedVisible) sayHistory(error.message, "無法讀取已儲存的結果清單。");
    }
  }

  function renderHistoryList(preferred) {
    if (!availableTests) return;
    const placeholder = new Option(t(availableTests.length ? "選擇結果" : "尚無已儲存的結果"), "");
    const options = availableTests.map(entry => new Option(entry.name + " · " + timeLabel(entry.updatedAt), entry.name));
    list.replaceChildren(placeholder, ...options);
    list.disabled = !availableTests.length;
    if (availableTests.some(entry => entry.name === preferred)) list.value = preferred;
    open.disabled = !list.value;
  }

  function localize() {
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
  open.addEventListener("click", () => {
    if (list.value) showSaved(list.value);
  });

  function showSaved(name, scroll = false) {
    window.MaskWorkspace.showPreview();
    window.WorkspaceNavigation.show("saved", {selection:{testCase:name}});
    void reopen(name, false);
    if (scroll) el("test-history-title").scrollIntoView({block:"start"});
  }

  async function persist() {
    const name = nameInput.value.trim();
    if (saving || !draft) return null;
    if (saved?.name === name) return saved;
    if (!name) {
      nameInput.focus();
      return null;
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
      currentSaved = entry.name;
      if (savedVisible) {
        detailRequest++;
        show(entry, false);
        void refresh();
      }
      return entry;
    } catch (error) {
      say(error.message, undefined, "無法儲存這次的分析結果。");
      if (!el("analysis-panel").hidden) {
        nameInput.focus();
        nameInput.select();
      }
      return null;
    } finally {
      saving = false;
      sync();
    }
  }

  save.addEventListener("click", () => void persist());
  edit.addEventListener("click", async () => {
    const layer = window.AnalysisWorkspace.selectedLayer();
    const entry = await persist();
    if (entry && !el("analysis-panel").hidden) {
      void window.MaskWorkspace.open({id:entry.name}, {source:"test", layer});
    }
  });

  window.addEventListener("beforeunload", event => {
    if (!draft || saved) return;
    event.preventDefault();
    event.returnValue = "";
  });
  window.addEventListener("languagechange", localize);

  return {
    setSavedVisible(visible) {
      if (savedVisible === visible) return;
      savedVisible = visible;
      if (!visible) {
        detailRequest++;
        return;
      }
      void refresh();
      if (currentSaved) void reopen(currentSaved,false);
    },
    nameExample(filename) {
      selectedPrimary = null;
      selectedPartner = null;
      nameInput.value = makeName(filename);
      namedFor = true;
      sync();
    },
    receivePrediction(packet) {
      draft = packet.testDraft || null;
      saved = null;
      say(draft ? "" : "無法建立儲存資料。請重新執行分析。");
      sync();
    },
    showSaved(name) { showSaved(name, true); },
    refreshSavedPreview(name) {
      if (savedVisible && displayedEntry?.name === name) void reopen(name,false);
    },
    canReplacePrediction,
    clearPrediction,
    get uploadLocked() { return saving; }
  };
})();
