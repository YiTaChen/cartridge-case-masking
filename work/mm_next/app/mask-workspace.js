"use strict";

window.MaskWorkspace = (() => {
  const i18n = window.I18n;
  const {t, server} = i18n;
  const element = id => document.getElementById(id);
  const panel = element("mask-workspace");
  const sessionSelect = element("saved-mask-case");
  const openSaved = element("open-saved-mask");
  const feedback = element("mask-session-status");
  const backToTest = element("back-to-test");
  const holder = element("mask-editor-host");
  const exportsPanel = element("mask-export");
  const split = element("export-mask-split");
  const [predictionZip, editedZip] = ["export-predicted-mask", "export-edited-mask"].map(element);
  const initial = new URL(location.href).searchParams;
  let editor;
  let active;
  let activeTest;
  let snapshot;
  let savedEntries;
  let feedbackMessage = "";
  let feedbackFallback = "";
  let requestVersion = 0;
  let listVersion = 0;

  async function api(path, data) {
    const request = data == null ? undefined : {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
    };
    const response = await fetch(path, request);
    const body = await response.json();
    if (!response.ok) throw new Error(body.message || "遮罩操作失敗。");
    return body;
  }

  function show() {
    for (const mode of ["analysis", "library"]) {
      element(mode + "-panel").hidden = true;
      element(mode + "-mode").setAttribute("aria-pressed", "false");
    }
    element("test-mode").setAttribute("aria-pressed", "false");
    panel.hidden = false;
    element("mask-mode").setAttribute("aria-pressed", "true");
  }

  function hide() {
    panel.hidden = true;
    element("mask-mode").setAttribute("aria-pressed", "false");
    const url = new URL(location.href);
    if (url.searchParams.get("mode") === "edit") url.searchParams.delete("mode");
    for (const key of ["savedMask", "editView", "editGray", "editLayer", "editTest"]) url.searchParams.delete(key);
    history.replaceState(null, "", url);
  }

  async function refreshSaved() {
    const version = ++listVersion;
    try {
      const saved = await api("/mask-edits");
      if (version !== listVersion) return;
      savedEntries = saved;
      renderSaved(active?.id || sessionSelect.value);
    } catch {
      if (version !== listVersion) return;
      say("已儲存檢體清單暫時無法讀取。");
    }
  }

  function renderSaved(preferred) {
    if (!savedEntries) return;
    const options = [new Option(t(savedEntries.length ? "選擇檢體" : "尚無已儲存檢體"), "")];
    for (const item of savedEntries) {
      const suffix = t(item.edited.length ? "有調整" : "已儲存預測");
      const date = new Date(item.updatedAt).toLocaleString(i18n.locale, {dateStyle:"short", timeStyle:"short"});
      options.push(new Option([item.name,server(item.scope, "檢體"),suffix,date].join(" · "), item.id));
    }
    sessionSelect.replaceChildren(...options);
    if (savedEntries.some(item => item.id === preferred)) sessionSelect.value = preferred;
    sessionSelect.disabled = !savedEntries.length;
    openSaved.disabled = !sessionSelect.value;
  }

  function renderFeedback() {
    feedback.textContent = feedbackFallback ? server(feedbackMessage, feedbackFallback) : t(feedbackMessage);
  }

  function say(message, fallback = "") {
    feedbackMessage = message;
    feedbackFallback = fallback;
    renderFeedback();
  }

  function updateExport() {
    exportsPanel.hidden = Boolean(activeTest) || !snapshot?.saved;
    if (activeTest) return;
    if (!snapshot?.saved) return;
    for (const [link, version] of [[predictionZip,"predicted"],[editedZip,"edited"]]) {
      link.href = "/mask-edits/" + snapshot.id + "/export?" + new URLSearchParams({version, split:split.value});
    }
    editedZip.hidden = !Object.keys(snapshot.edited).length;
  }

  function updateUrl() {
    const url = new URL(location.href);
    url.searchParams.set("mode", "edit");
    if (activeTest) {
      url.searchParams.set("editTest", activeTest);
      for (const key of ["savedMask","editView","editGray","testCase"]) url.searchParams.delete(key);
    } else if (snapshot?.saved) {
      url.searchParams.set("savedMask", snapshot.id);
      url.searchParams.delete("editView");
      url.searchParams.delete("editGray");
      url.searchParams.delete("editTest");
    } else {
      url.searchParams.delete("savedMask");
      url.searchParams.delete("editTest");
    }
    history.replaceState(null, "", url);
  }

  function createEditor(path, state, layer, labels, testName) {
    editor?.destroy();
    holder.replaceChildren();
    active = state;
    activeTest = testName;
    snapshot = state;
    backToTest.hidden = !testName;
    if (testName) backToTest.href = "/?" + new URLSearchParams({mode:"test", testCase:testName});
    updateUrl();
    updateExport();
    say("");
    const layers = Object.keys(window.MaskOverlay.layers).map(key => {
      const [label, color] = window.MaskOverlay.layers[key];
      return {key, color, label: labels?.[key] || label, maskUrl: state.predicted[key]};
    });
    let firstLoad = true;
    editor = window.MaskEditor.mount(holder, {
      title: () => state.name + " · " + server(state.scope, "檢體"), imageUrl: state.imageUrl,
      width: state.width, height: state.height, layers, layer,
      savedMessage: testName ? "已儲存調整並更新全部遮罩疊圖。" : undefined,
      load() {
        if (firstLoad) { firstLoad = false; return Promise.resolve(state); }
        return api(path);
      },
      save(payload) { return api(path, {action:"save", ...payload}); },
      reset(payload) {
        if (Object.keys(snapshot.edited).length && !confirm(t("移除這個檢體已儲存的所有調整，並恢復原始預測？"))) {
          throw new Error("已取消還原。");
        }
        return api(path, {action:"reset", ...payload});
      },
      onChange(updated) {
        snapshot = updated;
        updateExport();
        if (!panel.hidden) updateUrl();
        void refreshSaved();
      }
    });
    editor.focus();
  }

  async function open(session, {layer, labels, source, reopen = false} = {}) {
    if (!reopen && !source && active?.id === session?.id && editor) {
      show();
      updateUrl();
      editor.focus();
      return;
    }
    if (editor?.hasUnsaved() && !confirm(t("目前有尚未儲存的筆刷調整，確定切換檢體？"))) return;
    show();
    say("正在載入檢體與原尺寸遮罩…");
    const version = ++requestVersion;
    try {
      const testName = source === "test" ? session.id : null;
      const item = source && !testName ? await api("/mask-edits/import", {source,viewId:session.id}) : session;
      const query = item.token ? "?" + new URLSearchParams({token:item.token}) : "";
      const path = testName ? "/test-results/" + encodeURIComponent(testName) + "/edit" :
        "/mask-edits/" + encodeURIComponent(item.id) + query;
      const state = await api(path);
      if (version !== requestVersion || panel.hidden) return;
      createEditor(path, state, layer, labels, testName);
    } catch (error) {
      if (version === requestVersion) say(error.message, "無法載入檢體與遮罩。");
    }
    void refreshSaved();
  }

  element("mask-mode").addEventListener("click", () => {
    show();
    updateUrl();
    void refreshSaved();
  });
  for (const mode of ["library", "analysis", "test"]) element(mode + "-mode").addEventListener("click", hide);
  openSaved.addEventListener("click", () => {
    if (sessionSelect.value) void open({id:sessionSelect.value},{reopen:true});
  });
  sessionSelect.addEventListener("change", () => { openSaved.disabled = !sessionSelect.value; });
  split.addEventListener("change", updateExport);
  window.addEventListener("languagechange", () => {
    renderSaved(sessionSelect.value);
    renderFeedback();
  });
  window.addEventListener("beforeunload", event => {
    if (!editor?.hasUnsaved()) return;
    event.preventDefault();
    event.returnValue = "";
  });

  window.addEventListener("DOMContentLoaded", () => {
    if (initial.get("editTest")) void open({id:initial.get("editTest")},{source:"test", layer:initial.get("editLayer")});
    else if (initial.get("savedMask")) void open({id:initial.get("savedMask")},{layer:initial.get("editLayer")});
    else if (initial.get("editView")) void open({id:initial.get("editView")},{source:"external", layer:initial.get("editLayer")});
    else if (initial.get("editGray")) void open({id:initial.get("editGray")},{source:"gray", layer:initial.get("editLayer")});
    else if (initial.get("mode") === "edit") { show(); void refreshSaved(); }
  });
  return {open};
})();
