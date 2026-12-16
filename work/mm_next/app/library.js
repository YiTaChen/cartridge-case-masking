"use strict";

(() => {
  const {t} = window.I18n;
  const el = name => document.getElementById(name);
  const group = el("library-group");
  const specimen = el("library-case");
  const query = el("library-search");
  const view = el("library-view");
  const layer = el("library-layer");
  const detail = el("library-detail");
  const cards = el("library-cards");
  const other = el("library-other");
  const otherCards = el("library-other-cards");
  const status = el("library-status");
  const retry = el("library-retry");
  const review = el("library-unreferenced");
  const widerButton = el("library-wider-view");
  const packs = {gray: "作業灰階", cross: "跨圖種"};
  const {layers, draw, legend} = window.MaskOverlay;
  const masks = window.MaskOverlay.checkboxes(layer, renderSelection);
  // Reuse the originals and binary masks while toggling layers of the same view.
  const images = new Map();
  const directions = new Map();
  const initial = new URLSearchParams(location.search);
  review.checked = initial.get("review") === "unreferenced";
  const collator = new Intl.Collator("zh-Hant", {numeric: true});
  const sourceName = row => metadataLabel(row.viewLabel || row.view || packs[row.pack]) +
    (row.frame ? " · " + t("原圖 {number}", {number: row.frame}) : "");
  const viewKey = row => row.viewKey;
  const groupKey = row => row.pack + "/" + row.group;
  const official = row => row.predictionView === true || row.pack === "gray" || row.view === "ames-current-all";
  const viewPriority = row => official(row) ? (row.predictionProfile === "trial" ? 1 : 0) : 2;
  const needsReview = row => official(row) && !row.human && Boolean(row.current) && row.currentPixels > 0;
  const isAnnular = row => row.view.startsWith("ames-") || (row.layer === "red" &&
    (row.currentLabel?.includes("環帶") || row.referenceLabel === "官方端面分析環帶"));
  function metadataLabel(value) {
    if (!value || window.I18n.locale === "zh-Hant") return value;
    const exact = t(value);
    if (exact !== value) return exact;
    const group = /^作業灰階 · ([A-Z]) 組$/.exec(value);
    if (group) return t("作業灰階 · {group} 組", {group: group[1]});
    if (value.endsWith("（空遮罩）")) {
      return t("{label}（空遮罩）", {label: metadataLabel(value.slice(0, -5))});
    }
    if (value.includes(" · ")) return value.split(" · ").map(metadataLabel).join(" · ");
    const turn = /^換光 \+(\d+(?:\.\d+)?)°$/.exec(value);
    if (turn) return t("換光 +{degrees}°", {degrees: turn[1]});
    const rotated = /^光向偏轉 (\d+(?:\.\d+)?)°$/.exec(value);
    if (rotated) return t("光向偏轉 {degrees}°", {degrees: rotated[1]});
    return exact;
  }

  function metadataNote(value) {
    if (!value || window.I18n.locale === "zh-Hant") return value;
    const exact = t(value);
    if (exact !== value) return exact;
    return value.match(/[^。]+。?/gu)?.map(fragment => {
      const source = fragment.trim();
      const score = /^對位一致分數 ([\d.]+)。$/.exec(source);
      if (score) return t("對位一致分數 {score}。", {score: score[1]});
      return t(source);
    }).join(" ") || value;
  }
  function layerLabel(row) {
    if (row.group === "cross-photo" && row.layer === "red") return "紅 · 端面粗區域（ROI）";
    if (row.group === "cross-photo" && row.layer === "cyan") return "青 · 擊針粗區域（ROI）";
    if (row.layer === "red" && isAnnular(row)) return "紅 · 端面分析環帶（ROI）";
    return layers[row.layer]?.[0] || row.layer;
  }

  // Ames FiX3P annotations describe a manually outlined analysis region. They are
  // comparable to the annular ROI only; generated simulation masks are kept separate.
  function attachHumanReferences(rows) {
    const matches = new Map();
    function sourceKey(row) {
      return JSON.stringify([row.pack, row.group, row.case, row.input, row.layer, layerLabel(row)]);
    }
    function humanReference(row) {
      return row.reference && (/公開人工|2D\s*人(?:工|標)|Dundee 人工/.test(row.referenceLabel) ||
        (row.layer === "red" && isAnnular(row) && /(?:Ames 官方端面環帶 ROI|官方端面分析環帶|Ames 人工端面分析環帶)/.test(row.referenceLabel)));
    }
    for (const row of rows) {
      if (!humanReference(row)) continue;
      const key = sourceKey(row);
      if (!matches.has(key)) matches.set(key, new Map());
      matches.get(key).set(row.reference, row);
    }
    for (const row of rows) {
      const candidates = matches.get(sourceKey(row));
      const rejected = /不符|不一致|未通過|尺寸.{0,4}不同/.test(row.referenceLabel);
      let source;
      if (humanReference(row)) source = row;
      else if (!rejected && candidates?.size === 1) source = candidates.values().next().value;
      row.human = source?.reference || null;
      row.humanLabel = source?.layer === "red" && isAnnular(source) ? "Ames 人工端面分析環帶（ROI）" :
        source?.referenceLabel || (rejected ? row.referenceLabel :
        candidates?.size > 1 ? "同圖人工標記不一致，待複核" : "未提供可對位的人工標記");
    }
  }
  const groupNames = new Map();
  let entries = [];
  let available = [];
  let missing = [];
  let loading = false;
  let loaded = false;
  let libraryMode = true;
  let revision = 0;
  let pendingOther = [];
  other.addEventListener("toggle", () => {
    if (other.open) for (const paint of pendingOther.splice(0)) paint();
  });

  const workspaces = {
    library: ["library-mode", "library-panel"],
    upload: ["analysis-mode", "analysis-panel"],
    saved: ["mask-mode", "mask-workspace"]
  };
  const savedParams = ["testCase", "savedMask", "editTest", "editGray", "editView", "editLayer"];

  function setMode(mode, {updateUrl = true, selection = {}} = {}) {
    libraryMode = mode === "library";
    for (const [name, [button, panel]] of Object.entries(workspaces)) {
      const visible = mode === name;
      el(button).setAttribute("aria-pressed", String(visible));
      el(panel).hidden = !visible;
    }
    if (updateUrl) {
      const url = new URL(location.href);
      if (libraryMode) url.searchParams.delete("mode");
      else url.searchParams.set("mode", mode);
      for (const key of savedParams) url.searchParams.delete(key);
      for (const [key, value] of Object.entries(selection)) url.searchParams.set(key, value);
      history.replaceState(null, "", url);
    }
    const saved = mode === "saved";
    window.TestWorkspace.setSavedVisible(saved);
    window.MaskWorkspace.setVisible(saved);
  }
  window.WorkspaceNavigation = {show:setMode};
  for (const [mode, [button]] of Object.entries(workspaces)) {
    el(button).addEventListener("click", () => {
      setMode(mode);
      window.scrollTo(0, 0);
    });
  }
  const initialMode = initial.get("mode");
  const openingSaved = ["testCase","savedMask","editView","editGray","editTest"].some(key => initial.has(key));
  setMode(openingSaved || initialMode === "edit" || initialMode === "saved" ? "saved" :
    ["upload","analyze","test"].includes(initialMode) ? "upload" : "library", {updateUrl:false});

  function choose(select, choices, preferred) {
    const options = [...choices].map(([value, label]) => new Option(label, value));
    select.replaceChildren(...options);
    if (options.some(option => option.value === preferred)) select.value = preferred;
    select.disabled = options.length === 0;
  }

  function loadImage(url) {
    if (images.has(url)) return images.get(url);
    const image = new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error(t("讀取圖檔失敗")));
      img.src = url;
    });
    images.set(url, image);
    image.catch(() => { if (images.get(url) === image) images.delete(url); });
    return image;
  }

  function asset(row, name) {
    return "/library/" + row.pack + "/" + encodeURIComponent(name);
  }

  function loadDragDirection(rows, column) {
    if (column !== "current" && column !== "previous") return null;
    const drag = rows.find(row => row.layer === "drag" && row[column] && row.input);
    if (!drag) return null;
    const cyan = entries.find(row => row.layer === "cyan" && row.case === drag.case &&
      row.viewKey === drag.viewKey && row.input === drag.input && row[column]);
    if (!cyan) return null;
    const fields = new URLSearchParams({pack: drag.pack, input: drag.input, drag: drag[column], cyan: cyan[column]});
    const url = "/api/v1/library-drag-direction?" + fields;
    if (!directions.has(url)) {
      directions.set(url, fetch(url).then(response => {
        if (!response.ok) throw new Error(String(response.status));
        return response.json();
      }).catch(() => {
        directions.delete(url);
        return null;
      }));
    }
    return directions.get(url);
  }

  function message(frame, text) {
    const node = document.createElement("span");
    node.textContent = text;
    frame.replaceChildren(node);
  }

  function officialFor(rows, source) {
    if (!source || official(source)) return;
    const matches = rows.filter(row => official(row) && row.case === source.case &&
      row.pack === source.pack && row.group === source.group && row.input === source.input);
    return matches.find(row => row.studyViews?.includes(source.view)) ||
      matches.find(row => !row.studyViews?.length);
  }

  function currentReason(row) {
    const status = row?.currentStatus || "";
    if (status === "unassessed" || (!status && row?.currentLabel?.includes("未評估"))) return "未評估";
    if (status.startsWith("insufficient_")) return "證據不足";
    if (status === "review" || status.startsWith("review_") || (!status && row?.currentLabel?.includes("待複核"))) return "待複核";
    if (status === "independent_identity_unvalidated") return "尚未驗證";
    return "";
  }

  function columnLabel(row, column) {
    const label = row?.[column + "Label"];
    const reason = column === "current" && currentReason(row);
    if (!reason || label?.includes(reason)) return label;
    return !label || !row.current ? reason : label + " · " + reason;
  }

  function layerDetails(figure, rows, column, selected, failed, empty) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    const list = document.createElement("ul");
    const counts = {shown: 0, empty: 0, missing: 0, review: 0, unvalidated: 0, insufficient: 0, unassessed: 0, failed: 0};
    for (const key of selected) {
      const row = rows.find(item => item.layer === key);
      let label = columnLabel(row, column) || "此檢視未提供";
      const reason = column === "current" && !row?.current && currentReason(row);
      if (failed.has(key)) {
        label += " · 圖檔讀取失敗";
        counts.failed++;
      } else if (reason === "未評估") {
        counts.unassessed++;
      } else if (reason === "待複核") {
        counts.review++;
      } else if (reason === "尚未驗證") {
        counts.unvalidated++;
      } else if (reason === "證據不足") {
        counts.insufficient++;
      } else if (!row?.[column]) {
        counts.missing++;
      } else if (empty.has(key) || label.includes("空遮罩") || label.includes("此層為空")) {
        if (!label.includes("空")) label += " · 空遮罩";
        counts.empty++;
      } else {
        counts.shown++;
      }
      const item = document.createElement("li");
      item.textContent = t(row ? layerLabel(row) : layers[key][0]) + " · " + metadataLabel(label);
      list.append(item);
    }
    const parts = [t("{count} 層著色", {count: counts.shown})];
    if (counts.empty) parts.push(t("{count} 層空罩", {count: counts.empty}));
    if (counts.missing) parts.push(t(column === "human" ? "{count} 層無人工標記" : "{count} 層未提供", {count: counts.missing}));
    if (counts.unassessed) parts.push(t("{count} 層未評估", {count: counts.unassessed}));
    if (counts.review) parts.push(t("{count} 層待複核", {count: counts.review}));
    if (counts.unvalidated) parts.push(t("{count} 層尚未驗證", {count: counts.unvalidated}));
    if (counts.insufficient) parts.push(t("{count} 層證據不足", {count: counts.insufficient}));
    if (counts.failed) parts.push(t("{count} 層讀取失敗", {count: counts.failed}));
    summary.textContent = parts.join(" · ");
    details.append(summary, list);
    figure.append(details);
  }

  async function drawColumn(figure, frame, rows, key, original, selected, version) {
    const sources = key === "input" ? [] : rows.filter(item => item[key]);
    try {
      const masks = sources.map(item => loadImage(asset(item, item[key])));
      const [base, results, directionResult] = await Promise.all([
        original, Promise.allSettled(masks), loadDragDirection(sources, key)
      ]);
      if (version !== revision) return;
      const ready = [];
      const failed = new Set();
      results.forEach((outcome, index) => {
        const layerKey = sources[index].layer;
        if (outcome.status === "fulfilled") ready.push({key: layerKey, mask: outcome.value});
        else failed.add(layerKey);
      });
      let empty = [];
      if (!base) message(frame, t("未提供原圖"));
      else {
        const picture = key === "input" ? base : draw(base, ready, directionResult?.direction);
        empty = picture.emptyLayers || [];
        picture.setAttribute("role", "img");
        const directionLabel = "dragDirection" in picture.dataset ? " · " + t("擊針拖痕方向") : "";
        picture.setAttribute("aria-label", figure.dataset.imageLabel + directionLabel);
        frame.replaceChildren(picture);
      }
      if (key === "input" || !selected.length) return;
      if (directionResult && !directionResult.direction && ready.some(item => item.key === "drag") && !empty.includes("drag")) {
        const directionNote = document.createElement("p");
        directionNote.className = "column-source";
        directionNote.textContent = t("拖痕方向待複核");
        figure.append(directionNote);
      }
      const single = selected.length === 1 ? rows[0] : null;
      const absent = {human: "勾選圖層沒有可對位的人工標記。", reference: "未提供所選圖層的研究參照。",
        previous: "未提供所選圖層的前版結果。", current: "未提供所選圖層的預測。"};
      const label = columnLabel(single, key);
      const note = label || (!ready.length && absent[key]);
      if (note || (failed.size && !ready.length)) {
        const description = document.createElement("p");
        description.className = "column-source";
        description.textContent = failed.size && !ready.length ? t("遮罩圖檔讀取失敗。") :
          label ? metadataLabel(note) : t(note);
        if (single && empty.length && !note?.includes("空")) description.append(" · " + t("空遮罩"));
        figure.append(description);
      }
      if (selected.length > 1) layerDetails(figure, rows, key, selected, failed, new Set(empty));
      if (key === "current" && (empty.length || sources.length < selected.length)) {
        const hint = document.createElement("p");
        hint.className = "column-source";
        hint.textContent = t("空遮罩或未提供預測，都無法代表人工已確認為空。");
        figure.append(hint);
      }
    } catch {
      if (version === revision) message(frame, t("無法顯示圖檔"));
    }
  }

  let comparisonRequest;
  function showOverlap(rows, version) {
    const panel = el("library-overlap"), list = el("overlap-list");
    comparisonRequest?.abort();
    list.replaceChildren();
    panel.hidden = !rows.length;
    panel.ontoggle = null;
    if (!rows.length) return;
    const row = rows[0];
    const run = async () => {
      if (!panel.open || version !== revision) return;
      panel.ontoggle = null;
      comparisonRequest = new AbortController();
      const {signal} = comparisonRequest;
      const params = new URLSearchParams();
      for (const key of ["pack", "group", "case", "view", "input"]) params.set(key, row[key]);
      list.textContent = t("載入中…");
      try {
        const response = await fetch("/api/v1/library/overlap?" + params, {signal});
        if (!response.ok) throw Error("comparison");
        const result = await response.json();
        if (signal.aborted || version !== revision) return;
        const labels = {manual: "人工標記", synthetic: "仿真真值", agent: "AI 複核",
          projected: "重投影", other: "研究參照", unlisted: "無直接參考"};
        const unavailable = {neither: "雙方未提供", noReference: "無直接參考",
          noPrediction: "無程式輸出", differentShape: "尺寸不符", bothEmpty: "雙方皆空，不計分"};
        list.replaceChildren(...rows.map(entry => {
          const m = result.layers.find(item => item.layer === entry.layer);
          const item = document.createElement("li");
          const parts = [t(layerLabel(entry)), t(labels[m.referenceSource])];
          if ([m.currentFile, m.referenceFile].some(f => f === "invalidFile" || f === "missingFile")) {
            parts.push(t("圖檔讀取失敗"));
          } else if (m.status !== "compared") {
            if (m.status !== "noReference") parts.push(t(unavailable[m.status]));
          } else {
            const {width, height} = m.currentGrid;
            parts.push(width + " × " + height, "Dice " + m.dice.toFixed(4), "IoU " + m.iou.toFixed(4),
              t("僅程式 {n} px", {n: m.predictedOnly}), t("僅參考 {n} px", {n: m.referenceOnly}));
            if (Number.isFinite(m.reportedDice)) parts.push(t("索引 Dice {n}", {n: m.reportedDice.toFixed(4)}));
          }
          item.textContent = parts.join(" · ");
          return item;
        }));
      } catch {
        if (version === revision && !signal.aborted) {
          list.textContent = t("無法讀取比較結果");
          panel.ontoggle = run;
        }
      }
    };
    if (panel.open) void run();
    else panel.ontoggle = run;
  }

  function renderSelection() {
    const version = ++revision;
    cards.replaceChildren();
    pendingOther = [];
    otherCards.replaceChildren();
    other.hidden = true;
    const selected = masks.selected();
    const multiple = selected.length > 1;
    const selection = available.filter(row => viewKey(row) === view.value);
    const row = selection[0];
    window.VisibleFeatures?.selectLibrary(row?.input ? asset(row, row.input) : null, row?.input);
    const selectedLayer = item => selected.includes(item.layer);
    const rows = selection.filter(selectedLayer);
    showOverlap(rows, version);
    const active = rows[0];
    const legendBox = el("library-legend");
    const alternative = officialFor(available, row);
    const predictions = alternative ? available.filter(item => item.viewKey === alternative.viewKey && selectedLayer(item)) : rows;
    const comparisonRows = selected.map(key => rows.find(item => item.layer === key) ||
      predictions.find(item => item.layer === key)).filter(Boolean);
    widerButton.hidden = !alternative;
    widerButton.value = alternative?.viewKey || "";
    legendBox.hidden = !multiple || !row;
    if (!row) return;
    if (multiple) legend(legendBox, selected);
    const sharedNote = selection.every(item => item.note === row.note) ? row.note : "";
    const note = [];
    if (!selected.length) note.push(t("目前未勾選遮罩，僅顯示原圖。"));
    else note.push(metadataNote(multiple ? row.viewNote || sharedNote : active?.note));
    const unreferenced = predictions.filter(needsReview).map(item => t(layerLabel(item)));
    if (unreferenced.length) {
      const names = new Intl.ListFormat(window.I18n.locale, {type: "conjunction"}).format(unreferenced);
      note.push(t("有預測、缺人工標記：{layers}。", {layers: names}));
    }
    const prediction = predictions[0], human = comparisonRows[0];
    if (selected.length === 1 && human?.human && prediction?.reference === human.human &&
        prediction.current && Number.isFinite(prediction.dice)) {
      note.push(t("索引 Dice {n}", {n: prediction.dice.toFixed(4)}));
    }
    el("library-note").textContent = note.filter(Boolean).join(" ");
    el("library-note").hidden = !el("library-note").textContent;
    const original = row.input ? loadImage(asset(row, row.input)) : Promise.resolve(null);
    function addCard(target, panel, key, title, layerRows, info) {
      const figure = document.createElement("figure");
      figure.dataset.imageLabel = t("{specimen} {image}", {specimen: row.case, image: t(title)});
      figure.dataset.panel = panel;
      const caption = document.createElement("figcaption");
      caption.textContent = t(title);
      const frame = document.createElement("div");
      frame.className = "library-frame";
      message(frame, t("載入中…"));
      figure.append(caption, frame);
      if (info) {
        const source = document.createElement("p");
        source.className = "column-source";
        source.textContent = info;
        figure.append(source);
      }
      target.append(figure);
      const paint = () => drawColumn(figure, frame, layerRows, key, original, selected, version);
      if (target === cards || other.open) paint();
      else pendingOther.push(paint);
    }
    addCard(cards, "original", "input", "原圖", []);
    addCard(cards, "reference", "human", "人工標記", comparisonRows);
    addCard(cards, "current", "current", "程式預測", predictions);
    const editable = alternative || row;
    const editorQuery = editable.pack === "gray" && editable.view === "gray"
      ? {editGray: editable.case}
      : editable.editView && document.querySelector(".external-link")
        ? {editView: editable.editView}
        : null;
    if (editorQuery) {
      const open = document.createElement("a");
      const panel = cards.querySelector('[data-panel="current"]');
      const layer = masks.selected().length === 1 ? masks.selected()[0] : null;
      if (layer) editorQuery.editLayer = layer;
      open.href = "/?" + new URLSearchParams(editorQuery);
      open.target = "_blank";
      open.rel = "noopener";
      open.className = "edit-prediction-link";
      open.textContent = t("編輯／開啟已儲存的遮罩");
      open.addEventListener("click", event => {
        if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        const source = editorQuery.editGray ? "gray" : "external";
        void window.MaskWorkspace.open({id:editorQuery.editGray || editorQuery.editView},
          {source, layer:selected.length === 1 ? selected[0] : undefined});
      });
      panel.append(open);
    }

    const research = comparisonRows.filter(item => item.reference && item.reference !== item.human);
    if (research.length) {
      const truth = research.every(item => item.referenceLabel.includes("仿真"));
      const title = truth ? "仿真真值" : "研究參照";
      const score = selected.length === 1 && prediction?.current &&
        research[0].reference === prediction.reference && Number.isFinite(prediction.dice)
        ? t("索引 Dice {n}", {n: prediction.dice.toFixed(4)}) : "";
      addCard(otherCards, "research", "reference", title, research, score);
    }
    if (rows.some(item => item.previous)) {
      addCard(otherCards, "previous", "previous", "前版結果", rows);
    }
    if (alternative && rows.some(item => item.current && !predictions.some(p => p.layer === item.layer && p.current === item.current))) {
      addCard(otherCards, "study", "current", "研究版本預測", rows, sourceName(row));
    }
    other.hidden = !otherCards.childElementCount && widerButton.hidden;
    if (libraryMode) {
      const url = new URL(location.href);
      url.searchParams.set("library", row.pack);
      url.searchParams.set("case", row.case);
      url.searchParams.set("layer", masks.preference());
      url.searchParams.set("view", row.view);
      if (row.frame) url.searchParams.set("frame", row.input);
      else url.searchParams.delete("frame");
      url.searchParams.set("group", group.value || "all");
      history.replaceState(null, "", url);
    }
  }

  function refreshLayers(keepImages = false) {
    if (!keepImages) images.clear();
    const rows = available.filter(row => viewKey(row) === view.value);
    const choices = new Map();
    for (const row of rows) choices.set(row.layer, t(layerLabel(row)));
    const alternative = officialFor(available, rows[0]);
    if (alternative) {
      for (const row of available.filter(item => item.viewKey === alternative.viewKey)) {
        if (!choices.has(row.layer)) choices.set(row.layer, t("{label}（現行模型）", {label: t(layerLabel(row))}));
      }
    }
    masks.configure([...choices.keys()], Object.fromEntries(choices));
    renderSelection();
  }

  function refreshViews(preferredView, keepImages = false) {
    available = entries.filter(row => row.case === specimen.value && (!group.value || groupKey(row) === group.value) &&
      (!review.checked || needsReview(row)));
    available.sort((a, b) => viewPriority(a) - viewPriority(b));
    const choices = new Map(available.map(row => {
      const source = sourceName(row);
      const collection = metadataLabel(groupNames.get(groupKey(row)));
      return [viewKey(row), !group.value && collection && collection !== source ? collection + " · " + source : source];
    }));
    choose(view, choices, preferredView);
    refreshLayers(keepImages);
  }

  function refreshCases(preferredCase = specimen.value, preferredView = view.value, keepImages = false) {
    const search = query.value.trim().toLowerCase();
    const ids = new Set();
    const matches = entries.filter(row => (!group.value || groupKey(row) === group.value) &&
      row.case.toLowerCase().includes(search) && (!review.checked || needsReview(row)));
    for (const row of matches) ids.add(row.case);
    choose(specimen, [...ids].sort(collator.compare).map(id => [id, id]), preferredCase);
    const noMatches = review.checked ? "目前條件下沒有未標且有預測的圖層。可切換資料群組或取消篩選。" : "找不到符合的檢體，請更改編號或資料群組。";
    const matched = group.value ? "此群組符合 {count} 個檢體。" : "全部資料符合 {count} 個檢體。";
    const reviewCount = ids.size && review.checked ? t("共 {count} 個缺人工標記的預測圖層。", {count: matches.length}) : "";
    const names = new Intl.ListFormat(window.I18n.locale, {type: "conjunction"}).format(missing.map(t));
    const failure = missing.length ? t("{collections}清單未能載入。", {collections: names}) : "";
    status.textContent = [ids.size ? t(matched, {count: ids.size}) : t(noMatches), reviewCount, failure].filter(Boolean).join(" ");
    detail.hidden = !ids.size;
    refreshViews(preferredView, keepImages);
  }

  function localizeGroups() {
    group.querySelector('option[value=""]').textContent = t("全部資料");
    group.querySelectorAll("optgroup").forEach(node => {
      node.label = t(packs[node.dataset.pack]);
      for (const option of node.children) option.textContent = metadataLabel(groupNames.get(option.value));
    });
  }

  async function loadCatalog() {
    loading = true;
    retry.hidden = true;
    status.textContent = t("正在載入檔案清單…");
    const results = await Promise.allSettled(Object.keys(packs).map(async pack => {
      const response = await fetch(`/library/${pack}/index.json`);
      if (!response.ok) throw new Error(`${response.status}`);
      const catalog = await response.json();
      if (!Array.isArray(catalog.entries) || !Array.isArray(catalog.groups)) throw new Error(t("清單格式錯誤"));
      return {pack, ...catalog};
    }));
    const previousGroup = group.value;
    const previousCase = specimen.value;
    const previousView = view.value;
    entries = [];
    groupNames.clear();
    group.replaceChildren(new Option(t("全部資料"), ""));
    missing = [];
    results.forEach((result, index) => {
      if (result.status === "rejected") {
        missing.push(Object.values(packs)[index]);
        return;
      }
      const {pack, groups, entries: rows} = result.value;
      const options = document.createElement("optgroup");
      options.dataset.pack = pack;
      for (const item of groups) {
        const key = pack + "/" + item.id;
        groupNames.set(key, item.label);
        options.append(new Option(item.label, key));
      }
      group.append(options);
      const inputsByView = new Map();
      for (const row of rows) {
        const id = JSON.stringify([row.group, row.case, row.view]);
        if (!inputsByView.has(id)) inputsByView.set(id, new Set());
        inputsByView.get(id).add(row.input);
      }
      for (const row of rows) {
        const inputs = inputsByView.get(JSON.stringify([row.group, row.case, row.view]));
        const key = [pack, row.group, row.view];
        if (inputs.size > 1) key.push(row.input);
        const frame = inputs.size > 1 ? [...inputs].indexOf(row.input) + 1 : 0;
        entries.push({...row, pack, frame, viewKey: JSON.stringify(key)});
      }
    });
    localizeGroups();
    attachHumanReferences(entries);
    loading = false;
    group.disabled = query.disabled = review.disabled = !entries.length;
    retry.hidden = !missing.length;
    if (loaded) {
      group.value = groupNames.has(previousGroup) ? previousGroup : "";
      refreshCases(previousCase, previousView);
      return;
    }
    const wanted = initial.get("case");
    const pack = initial.get("library");
    const groupParam = initial.get("group");
    const validGroup = groupNames.has(groupParam) ? groupParam : "";
    const scope = entries.filter(row => (!pack || row.pack === pack) && (!validGroup || groupKey(row) === validGroup) && (!wanted || row.case === wanted));
    const candidates = review.checked ? scope.filter(needsReview) : scope;
    const matchesView = row => (!initial.has("view") || row.view === initial.get("view")) &&
      (!initial.has("frame") || row.input === initial.get("frame"));
    let requestedView = candidates.filter(matchesView);
    if (review.checked && initial.has("view") && !requestedView.length) {
      const target = officialFor(scope, scope.find(matchesView));
      if (target) requestedView = candidates.filter(row => row.viewKey === target.viewKey && row.case === target.case);
    }
    masks.setSelection(initial.get("layer") || "all");
    const preference = masks.preference();
    const requested = preference === "all" || preference === "none" ? requestedView :
      requestedView.filter(row => preference.split(",").includes(row.layer));
    const openingCase = !wanted && !pack && !validGroup && !initial.has("view") && !review.checked
      ? requested.find(row => row.pack === "gray" && row.case === "K295xY3") ||
        requested.find(row => row.case === "K030iK2" && row.view === "ames-height-demo") : null;
    const preferred = openingCase || requested.find(row => viewPriority(row) === 0 && row.current) || requested.find(official) || requested[0] ||
      requestedView[0] || candidates.find(official) || candidates[0];
    group.value = validGroup || (preferred && pack && groupParam !== "all" ? groupKey(preferred) : "");
    if (wanted && !preferred) query.value = wanted;
    refreshCases(preferred?.case || wanted, preferred && viewKey(preferred));
    if (wanted && !candidates.length && entries.length) status.textContent += " " + t("指定資料中沒有 {id}。", {id: wanted});
    loaded = Boolean(entries.length);
  }

  group.addEventListener("change", () => refreshCases(specimen.value, null));
  specimen.addEventListener("change", () => refreshViews());
  query.addEventListener("input", () => {
    if (query.value.trim()) group.value = "";
    refreshCases(specimen.value, null);
  });
  review.addEventListener("change", () => {
    const url = new URL(location.href);
    if (review.checked) url.searchParams.set("review", "unreferenced");
    else url.searchParams.delete("review");
    history.replaceState(null, "", url);
    const selected = available.find(row => row.viewKey === view.value);
    const target = officialFor(available, selected) || selected;
    refreshCases(specimen.value, target?.viewKey);
  });
  view.addEventListener("change", () => refreshLayers());
  widerButton.addEventListener("click", () => {
    view.value = widerButton.value;
    refreshLayers();
  });
  retry.addEventListener("click", loadCatalog);
  window.addEventListener("languagechange", () => {
    if (loading) {
      status.textContent = t("正在載入檔案清單…");
      return;
    }
    localizeGroups();
    refreshCases(specimen.value, view.value, true);
  });
  loadCatalog();
})();
