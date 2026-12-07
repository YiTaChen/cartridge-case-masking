"use strict";

window.MaskWorkspace = (() => {
  const i18n = window.I18n;
  const {t, server} = i18n;
  const element = id => document.getElementById(id);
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
  let sourceLink;
  let snapshot;
  let savedEntries;
  let feedbackMessage = "";
  let feedbackFallback = "";
  let requestVersion = 0;
  let listVersion = 0;
  let visible = false;
  let editorVisible = false;

  async function api(path, data) {
    const request = data == null ? undefined : {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
    };
    const response = await fetch(path, request);
    const body = await response.json();
    if (!response.ok) throw new Error(body.message || "遮罩操作失敗。");
    return body;
  }

  function setVisible(next) {
    if (visible === next) return;
    visible = next;
    if (visible) void refreshSaved();
    else requestVersion++;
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
    exportsPanel.hidden = !editorVisible || !snapshot?.saved;
    if (exportsPanel.hidden) return;
    const base = activeTest ? "/test-results/" + encodeURIComponent(activeTest) : "/mask-edits/" + snapshot.id;
    for (const [link, version] of [[predictionZip,"predicted"],[editedZip,"edited"]]) {
      link.href = base + "/export?" + new URLSearchParams({version, split:split.value});
    }
    editedZip.hidden = !Object.keys(snapshot.edited).length;
  }

  function setEditorVisible(next) {
    editorVisible = next;
    holder.hidden = !next;
    backToTest.hidden = !next || !activeTest;
    updateExport();
  }

  function updateUrl() {
    const selection = activeTest ? {editTest:activeTest} :
      snapshot?.saved ? {savedMask:snapshot.id} : sourceLink;
    window.WorkspaceNavigation.show("saved", {selection});
  }

  function createEditor(path, state, layer, labels, testName, imported) {
    editor?.destroy();
    holder.replaceChildren();
    active = state;
    activeTest = testName;
    sourceLink = imported;
    snapshot = state;
    if (testName) backToTest.href = "/?" + new URLSearchParams({mode:"saved", testCase:testName});
    setEditorVisible(true);
    updateUrl();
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
        if (visible) {
          if (editorVisible) updateUrl();
          if (testName) window.TestWorkspace.refreshSavedPreview(testName);
          else void refreshSaved();
        }
      }
    });
    editor.focus();
  }

  async function open(session, {layer, labels, source, reopen = false} = {}) {
    const testName = source === "test" ? session.id : null;
    const sameCase = testName ? activeTest === testName : !source && active?.id === session.id;
    if (!reopen && sameCase && editor) {
      setEditorVisible(true);
      updateUrl();
      editor.focus();
      return;
    }
    if (editor?.hasUnsaved() && !confirm(t("目前有尚未儲存的筆刷調整，確定切換檢體？"))) return;
    window.WorkspaceNavigation.show("saved", {updateUrl:false});
    say("正在載入檢體與原尺寸遮罩…");
    const version = ++requestVersion;
    try {
      const item = source && !testName ? await api("/mask-edits/import", {source,viewId:session.id}) : session;
      const imported = source === "gray" ? {editGray:session.id} :
        source === "external" ? {editView:session.id} : {};
      if (layer) imported.editLayer = layer;
      const query = item.token ? "?" + new URLSearchParams({token:item.token}) : "";
      const path = testName ? "/test-results/" + encodeURIComponent(testName) + "/edit" :
        "/mask-edits/" + encodeURIComponent(item.id) + query;
      const state = await api(path);
      if (version !== requestVersion || !visible) return;
      createEditor(path, state, layer, labels, testName, imported);
    } catch (error) {
      if (version === requestVersion) say(error.message, "無法載入檢體與遮罩。");
    }
  }

  backToTest.addEventListener("click", event => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || !activeTest) return;
    event.preventDefault();
    window.TestWorkspace.showSaved(activeTest);
  });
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
  });
  return {
    open,
    setVisible,
    showPreview() {
      requestVersion++;
      setEditorVisible(false);
      say("");
    }
  };
})();
