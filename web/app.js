(() => {
  const state = {
    tab: "document", // "document" | "text" | "metrics"
    stage: "segmented", // "original" | "grayscale" | "denoised" | "binarized" | "segmented"
    zoom: 1.0,
    rotation: 0,
    previewClean: false,
    selectedFieldIdx: 0, // 0 = first field, -1 = all
    tabData: {
      document: { items: [], activeIdx: 0 },
      text: { items: [], activeIdx: 0 },
    },
    cameraStream: null,
  };

  const els = {
    navPills: document.querySelectorAll(".nav-pill"),
    mainNav: document.getElementById("main-nav"),
    navGlider: document.getElementById("nav-glider"),
    stagePills: document.querySelectorAll(".stage-pill"),
    stageBar: document.getElementById("stage-bar"),
    stageGlider: document.getElementById("stage-glider"),
    launchGate: document.getElementById("launch-gate"),
    gateDropZone: document.getElementById("gate-drop-zone"),
    gateSamplesRow: document.getElementById("gate-samples-row"),
    gateSampleChips: document.querySelectorAll(".sample-orb"),
    gateLoader: document.getElementById("gate-loader"),
    gateLoaderText: document.getElementById("gate-loader-text"),
    batchBar: document.getElementById("batch-bar"),
    batchCountPill: document.getElementById("batch-count-pill"),
    batchPills: document.getElementById("batch-pills"),
    workspaceScan: document.getElementById("workspace-scan"),
    workspaceMetrics: document.getElementById("workspace-metrics"),
    dropZone: document.getElementById("drop-zone"),
    previewViewport: document.getElementById("preview-viewport"),
    previewImage: document.getElementById("preview-image"),
    previewEmpty: document.getElementById("preview-empty"),
    scanLoader: document.getElementById("scan-loader"),
    fileInput: document.getElementById("file-input"),
    sampleSelect: document.getElementById("sample-select"),
    domainSelect: document.getElementById("domain-select"),
    structuredCard: document.getElementById("structured-fields-card"),
    freeformCard: document.getElementById("freeform-text-card"),
    mobileHeaderTitle: document.getElementById("mobile-header-title"),
    btnMobileNew: document.getElementById("btn-mobile-new"),
    freeformTextarea: document.getElementById("freeform-textarea"),
    fieldFilterBar: document.getElementById("field-filter-bar"),
    charTiles: document.getElementById("char-tiles"),
    charCountLabel: document.getElementById("char-count-label"),
    resultSubtitle: document.getElementById("result-subtitle"),
    btnExportJson: document.getElementById("btn-export-json"),
    btnExportCsv: document.getElementById("btn-export-csv"),
    btnToggleClean: document.getElementById("btn-toggle-clean"),
    btnDownloadClean: document.getElementById("btn-download-clean"),
    autoRouteBanner: document.getElementById("auto-route-banner"),
    settingsModal: document.getElementById("settings-modal"),
    modelStatusRow: document.getElementById("model-status-row"),
    metricsSummary: document.getElementById("metrics-summary"),
    reportsGallery: document.getElementById("reports-gallery"),
    syntheticForm: document.getElementById("synthetic-form"),
    cameraModal: document.getElementById("camera-modal"),
    cameraVideo: document.getElementById("camera-video"),
    cameraError: document.getElementById("camera-error"),
  };

  function currentBucket() {
    return state.tab === "text" ? state.tabData.text : state.tabData.document;
  }

  function currentItem() {
    const bucket = currentBucket();
    return bucket.items[bucket.activeIdx] || null;
  }

  function moveGlider(container, activeBtn, glider, animate = true) {
    if (!container || !activeBtn || !glider) return;
    if (!animate) {
      const prevTransition = glider.style.transition;
      glider.style.transition = "none";
      glider.style.width = `${activeBtn.offsetWidth}px`;
      glider.style.transform = `translateX(${activeBtn.offsetLeft}px)`;
      void glider.offsetWidth;
      glider.style.transition = prevTransition;
      return;
    }
    glider.classList.add("is-gliding");
    glider.style.width = `${activeBtn.offsetWidth}px`;
    glider.style.transform = `translateX(${activeBtn.offsetLeft}px)`;
    window.setTimeout(() => glider.classList.remove("is-gliding"), 380);
  }

  function triggerTabReveal(targetEl) {
    if (!targetEl) return;
    targetEl.classList.remove("tab-animate");
    void targetEl.offsetWidth;
    targetEl.classList.add("tab-animate");
  }

  function syncGliders(animate = false) {
    const activeNav = document.querySelector(".nav-pill.active");
    const activeStage = document.querySelector(".stage-pill.active");
    moveGlider(els.mainNav, activeNav, els.navGlider, animate);
    moveGlider(els.stageBar, activeStage, els.stageGlider, animate);
  }

  function getSettings() {
    return {
      denoise_method: document.getElementById("set-denoise-method").value,
      binarize_method: document.getElementById("set-binarize-method").value,
      denoise_strength: Number(document.getElementById("set-denoise-strength").value),
      adaptive_block_size: Number(document.getElementById("set-block-size").value),
      adaptive_c: Number(document.getElementById("set-adaptive-c").value),
      overlay_style: document.getElementById("set-overlay-style").value,
      remove_shadows: document.getElementById("set-shadows").checked,
      deskew: document.getElementById("set-deskew").checked,
      morph_cleanup: document.getElementById("set-morph").checked,
      remove_ruled_lines: document.getElementById("set-ruled").checked,
      split_touching_chars: document.getElementById("set-split").checked,
      merge_broken_vertical: document.getElementById("set-merge").checked,
      prefer_digit_model: document.getElementById("set-digit").checked,
      uppercase_alpha: document.getElementById("set-upper").checked,
      auto_crop_page: document.getElementById("set-autocrop").checked,
      suppress_bleed_through: document.getElementById("set-autocrop").checked,
      use_cursive_ocr: document.getElementById("set-cursive").checked,
    };
  }

  function applyTransform() {
    els.previewViewport.style.transform = `scale(${state.zoom}) rotate(${state.rotation}deg)`;
  }

  function renderPreviewStage() {
    const item = currentItem();
    const res = item ? item.result : null;
    if (!res || !res.stages) {
      els.previewImage.src = "";
      els.previewImage.classList.add("hidden");
      els.previewEmpty.classList.remove("hidden");
      return;
    }
    const src =
      state.previewClean && res.clean_scan
        ? res.clean_scan
        : res.stages[state.stage] || res.stages.segmented;
    els.previewImage.classList.remove("stage-swap");
    void els.previewImage.offsetWidth;
    els.previewImage.src = src;
    els.previewImage.classList.remove("hidden");
    els.previewImage.classList.add("stage-swap");
    els.previewEmpty.classList.add("hidden");
    applyTransform();
  }

  function buildTileElement(item) {
    const unit = document.createElement("div");
    unit.className = "char-unit";
    const pct = Math.round((item.confidence || 0) * 100);
    unit.title = `Predicted "${item.char}" (${pct}%)`;

    const tile = document.createElement("div");
    tile.className = "char-tile";
    tile.textContent = item.char;

    const conf = document.createElement("span");
    conf.className = "char-conf";
    conf.textContent = `${pct}%`;

    unit.appendChild(tile);
    unit.appendChild(conf);
    return unit;
  }

  function renderCharacterTiles() {
    const item = currentItem();
    const res = item ? item.result : null;
    if (!res || !res.fields || res.fields.length === 0) {
      els.charCountLabel.textContent = "0 characters";
      els.fieldFilterBar.innerHTML = "";
      els.charTiles.innerHTML = '<span style="font-size:0.82rem;color:#707584;">No characters segmented yet.</span>';
      return;
    }

    els.charCountLabel.textContent = `${res.meta.total_chars} characters`;
    els.fieldFilterBar.innerHTML = "";

    const makeChip = (label, idx) => {
      const btn = document.createElement("button");
      btn.className = `filter-chip${state.selectedFieldIdx === idx ? " active" : ""}`;
      btn.textContent = label;
      btn.addEventListener("click", () => {
        state.selectedFieldIdx = idx;
        renderStructuredRows();
        renderCharacterTiles();
      });
      return btn;
    };

    res.fields.forEach((fld, idx) => {
      els.fieldFilterBar.appendChild(makeChip(fld.label, idx));
    });
    if (res.fields.length > 1) {
      els.fieldFilterBar.appendChild(makeChip("All", -1));
    }

    const activeFields =
      state.selectedFieldIdx === -1
        ? res.fields
        : [res.fields[Math.min(state.selectedFieldIdx, res.fields.length - 1)]];

    els.charTiles.innerHTML = "";
    activeFields.forEach((fld, fIndex) => {
      const text = fld.text || "";
      let charPtr = 0;
      const chars = fld.characters || [];

      if (text && chars.length > 0) {
        for (const ch of text) {
          if (ch === " ") {
            const sp = document.createElement("div");
            sp.className = "char-space";
            els.charTiles.appendChild(sp);
            continue;
          }
          const chItem = chars[charPtr] || { char: ch, confidence: 0 };
          charPtr += 1;
          els.charTiles.appendChild(buildTileElement(chItem));
        }
      } else {
        chars.forEach((chItem) => {
          els.charTiles.appendChild(buildTileElement(chItem));
        });
      }

      if (fIndex < activeFields.length - 1) {
        const sp = document.createElement("div");
        sp.className = "char-space";
        els.charTiles.appendChild(sp);
      }
    });
    window.requestAnimationFrame(syncAllSlideArrows);
  }

  function renderStructuredRows() {
    const item = currentItem();
    const res = item ? item.result : null;
    if (!res) {
      els.structuredCard.innerHTML = "";
      return;
    }

    els.structuredCard.innerHTML = "";
    res.fields.forEach((fld, idx) => {
      const row = document.createElement("div");
      row.className = `field-row${state.selectedFieldIdx === idx ? " active" : ""}`;

      const keyEl = document.createElement("span");
      keyEl.className = "field-row-key";
      keyEl.textContent = fld.label;

      const valInput = document.createElement("input");
      valInput.className = "field-row-input";
      valInput.value = item.editableData[fld.name] ?? fld.text ?? "";
      valInput.addEventListener("focus", () => {
        if (state.selectedFieldIdx !== idx) {
          state.selectedFieldIdx = idx;
          renderCharacterTiles();
        }
      });
      valInput.addEventListener("input", (e) => {
        item.editableData[fld.name] = e.target.value;
      });

      row.addEventListener("click", () => {
        state.selectedFieldIdx = idx;
        renderStructuredRows();
        renderCharacterTiles();
      });

      row.appendChild(keyEl);
      row.appendChild(valInput);
      els.structuredCard.appendChild(row);
    });
  }

  function renderBatchStrip() {
    const bucket = currentBucket();
    if (bucket.items.length <= 1) {
      els.batchBar.classList.add("hidden");
      return;
    }

    els.batchBar.classList.remove("hidden");
    els.batchCountPill.textContent = `Batch · ${bucket.items.length} files`;
    els.batchPills.innerHTML = "";

    bucket.items.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.className = `batch-pill${idx === bucket.activeIdx ? " active" : ""}`;
      const pct = Math.round((item.result.meta.overall_confidence || 0) * 100);
      btn.textContent = `${idx + 1}. ${item.filename} (${pct}%)`;
      btn.addEventListener("click", () => {
        bucket.activeIdx = idx;
        state.zoom = 1.0;
        state.rotation = 0;
        renderActiveWorkspace();
      });
      els.batchPills.appendChild(btn);
    });
  }

  function renderActiveWorkspace() {
    const bucket = currentBucket();
    const item = currentItem();

    if (state.tab === "metrics") {
      els.launchGate.classList.add("hidden");
      els.batchBar.classList.add("hidden");
      els.workspaceScan.classList.add("hidden");
      els.workspaceMetrics.classList.remove("hidden");
      triggerTabReveal(els.workspaceMetrics);
      loadReports();
      return;
    }

    els.workspaceMetrics.classList.add("hidden");

    const isText = state.tab === "text";

    if (!item) {
      els.workspaceScan.classList.add("hidden");
      els.batchBar.classList.add("hidden");
      els.launchGate.classList.remove("hidden");
      if (els.btnMobileNew) els.btnMobileNew.classList.add("hidden");
      els.gateSampleChips.forEach((chip) => {
        chip.classList.toggle("hidden", isText && chip.dataset.sample !== "sample_clean");
        const nameEl = chip.querySelector(".orb-name");
        if (nameEl) {
          if (isText && chip.dataset.sample === "sample_clean") {
            nameEl.textContent = "Text Sample";
          } else {
            const names = {
              sample_clean: "Clean",
              sample_tilted_shadow: "Tilted",
              sample_noisy_scan: "Noisy",
            };
            nameEl.textContent = names[chip.dataset.sample] || "Sample";
          }
        }
      });
      triggerTabReveal(els.launchGate);
      return;
    }

    els.launchGate.classList.add("hidden");
    const wasHidden = els.workspaceScan.classList.contains("hidden");
    els.workspaceScan.classList.remove("hidden");
    if (wasHidden) {
      triggerTabReveal(els.workspaceScan);
    }
    if (els.btnMobileNew) els.btnMobileNew.classList.remove("hidden");

    const res = item.result;
    const isFreeformResult = res ? res.mode === "freeform" : isText;
    const hasClean = Boolean(res && res.clean_scan);
    if (!hasClean) state.previewClean = false;

    els.sampleSelect.classList.toggle("hidden", isText || Boolean(item.file));
    els.domainSelect.classList.toggle("hidden", !isText);
    els.structuredCard.classList.toggle("hidden", isFreeformResult);
    els.freeformCard.classList.toggle("hidden", !isFreeformResult);
    els.autoRouteBanner.classList.toggle(
      "hidden",
      !(state.tab === "document" && res && res.mode === "freeform")
    );
    els.btnToggleClean.classList.toggle("hidden", !hasClean);
    els.btnToggleClean.classList.toggle("active", state.previewClean);
    els.btnDownloadClean.classList.toggle("hidden", !hasClean);

    const bulkSuffix = bucket.items.length > 1 ? ` (${bucket.items.length})` : "";
    els.btnExportCsv.innerHTML = isFreeformResult
      ? `<svg width="15" height="15" viewBox="0 0 24 24" fill="none"><path d="M12 4V15M12 15L7.5 10.5M12 15L16.5 10.5M4 17V18.5C4 19.6 4.9 20.5 6 20.5H18C19.1 20.5 20 19.6 20 18.5V17" stroke="white" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg> Export TXT${bulkSuffix}`
      : `<svg width="15" height="15" viewBox="0 0 24 24" fill="none"><path d="M12 4V15M12 15L7.5 10.5M12 15L16.5 10.5M4 17V18.5C4 19.6 4.9 20.5 6 20.5H18C19.1 20.5 20 19.6 20 18.5V17" stroke="white" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg> Export CSV${bulkSuffix}`;

    state.selectedFieldIdx = 0;

    if (isFreeformResult) {
      const cropStr = res.meta && res.meta.page_cropped ? "Auto-Cropped · " : "";
      els.resultSubtitle.textContent = `${item.filename} · ${cropStr}${res.fields.length} lines · ${res.meta.total_chars} chars`;
      els.freeformTextarea.value = item.freeformText ?? res.fields.map((f) => f.text).join("\n");
    } else {
      let alignStr = `Skew ${res.meta.skew_angle}°`;
      if (res.doc_type === "brainware_form") {
        alignStr = res.meta.aligned ? "Brainware Cover · Aligned" : alignStr;
      } else if (res.meta.aligned) {
        alignStr = "Aligned (4 fiducials)";
      }
      els.resultSubtitle.textContent = `${item.filename} · ${alignStr} · ${Math.round(res.meta.overall_confidence * 100)}% mean`;
      renderStructuredRows();
    }

    renderBatchStrip();
    renderPreviewStage();
    renderCharacterTiles();
    window.requestAnimationFrame(() => {
      const activeStage = document.querySelector(".stage-pill.active");
      moveGlider(els.stageBar, activeStage, els.stageGlider, false);
      syncAllSlideArrows();
    });
  }

  async function scanSingleRequest({ file = null, sampleKey = "sample_clean", mode = "structured", fieldType = "alphanumeric" }) {
    const fd = new FormData();
    fd.append("mode", mode);
    fd.append("field_type", fieldType);
    fd.append("sample_key", sampleKey);
    fd.append("settings", JSON.stringify(getSettings()));
    if (file) {
      fd.append("file", file);
    }
    const resp = await fetch("/api/scan", { method: "POST", body: fd });
    if (!resp.ok) throw new Error("Scan request failed");
    return resp.json();
  }

  async function processUploadedFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) => f.type.startsWith("image/") || /\.(png|jpe?g)$/i.test(f.name));
    if (files.length === 0) return;

    const targetTab = state.tab === "metrics" ? "document" : state.tab;
    if (state.tab === "metrics") {
      switchTab("document");
    }
    const mode = targetTab === "text" ? "freeform" : "structured";
    const fieldType = targetTab === "text" ? els.domainSelect.value : "alphanumeric";
    const bucket = state.tabData[targetTab];

    const onGate = !els.launchGate.classList.contains("hidden");
    const loaderEl = onGate ? els.gateLoader : els.scanLoader;
    loaderEl.classList.remove("hidden");

    const processed = [];
    try {
      for (let i = 0; i < files.length; i++) {
        if (onGate) {
          els.gateLoaderText.textContent = `Processing ${i + 1} of ${files.length}: ${files[i].name}`;
        }
        const res = await scanSingleRequest({
          file: files[i],
          mode,
          fieldType,
        });
        processed.push({
          filename: files[i].name,
          file: files[i],
          sampleKey: null,
          result: res,
          editableData: { ...res.extracted_data },
          freeformText: res.fields.map((f) => f.text).join("\n"),
        });
      }

      if (processed.length > 0) {
        bucket.items = processed;
        bucket.activeIdx = 0;
        if (targetTab === "text") {
          els.domainSelect.value = fieldType;
        }
        state.zoom = 1.0;
        state.rotation = 0;
        renderActiveWorkspace();
      }
    } catch (err) {
      console.error(err);
    } finally {
      loaderEl.classList.add("hidden");
      els.gateLoaderText.textContent = "Scanning documents...";
    }
  }

  async function runSampleScan(sampleKey) {
    const targetTab = state.tab === "text" ? "text" : "document";
    const mode = targetTab === "text" ? "freeform" : "structured";
    const fieldType = targetTab === "text" ? els.domainSelect.value : "alphanumeric";
    const bucket = state.tabData[targetTab];

    const onGate = !els.launchGate.classList.contains("hidden");
    const loaderEl = onGate ? els.gateLoader : els.scanLoader;
    loaderEl.classList.remove("hidden");
    try {
      const res = await scanSingleRequest({ sampleKey, mode, fieldType });
      bucket.items = [
        {
          filename: `${sampleKey}.png`,
          file: null,
          sampleKey,
          result: res,
          editableData: { ...res.extracted_data },
          freeformText: res.fields.map((f) => f.text).join("\n"),
        },
      ];
      bucket.activeIdx = 0;
      state.zoom = 1.0;
      state.rotation = 0;
      renderActiveWorkspace();
    } catch (err) {
      console.error(err);
    } finally {
      loaderEl.classList.add("hidden");
    }
  }

  async function rescanCurrentBatch() {
    const bucket = currentBucket();
    if (bucket.items.length === 0) return;

    const mode = state.tab === "text" ? "freeform" : "structured";
    const fieldType = state.tab === "text" ? els.domainSelect.value : "alphanumeric";

    els.scanLoader.classList.remove("hidden");
    try {
      for (const item of bucket.items) {
        const res = await scanSingleRequest({
          file: item.file,
          sampleKey: item.sampleKey || els.sampleSelect.value,
          mode,
          fieldType,
        });
        item.result = res;
        item.editableData = { ...res.extracted_data };
        item.freeformText = res.fields.map((f) => f.text).join("\n");
      }
      renderActiveWorkspace();
    } catch (err) {
      console.error(err);
    } finally {
      els.scanLoader.classList.add("hidden");
    }
  }

  async function openCameraModal() {
    els.cameraModal.classList.remove("hidden");
    els.cameraError.classList.add("hidden");
    els.cameraVideo.classList.remove("hidden");
    try {
      state.cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      els.cameraVideo.srcObject = state.cameraStream;
    } catch (err) {
      els.cameraVideo.classList.add("hidden");
      els.cameraError.classList.remove("hidden");
      els.cameraError.textContent = "Camera not accessible. Allow webcam permissions or use Upload / Bulk Upload instead.";
    }
  }

  function closeCameraModal() {
    els.cameraModal.classList.add("hidden");
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    els.cameraVideo.srcObject = null;
  }

  async function loadHealth() {
    try {
      const resp = await fetch("/api/health");
      const data = await resp.json();
      const m = data.models;
      const dTxt = m.digit_loaded
        ? `DigitCNN (MNIST) · ${m.digit_val_acc ? (m.digit_val_acc * 100).toFixed(1) + "%" : "Ready"}`
        : "DigitCNN Missing";
      const cTxt = m.char_loaded
        ? `CharCNN (EMNIST) · ${m.char_val_acc ? (m.char_val_acc * 100).toFixed(1) + "%" : "Ready"}`
        : "CharCNN Missing";
      const tTxt = m.trocr_available
        ? `TrOCR (IAM) · ${m.trocr_loaded ? "Warm" : "Ready"}`
        : "TrOCR Unavailable";
      els.modelStatusRow.innerHTML = `
        <span class="status-chip">${dTxt}</span>
        <span class="status-chip">${cTxt}</span>
        <span class="status-chip">${tTxt}</span>
      `;
    } catch (err) {
      console.error(err);
    }
  }

  async function loadReports() {
    try {
      const resp = await fetch("/api/reports");
      const data = await resp.json();
      els.metricsSummary.innerHTML = "";
      data.metrics.forEach((m) => {
        const box = document.createElement("div");
        box.className = "metric-box";
        box.innerHTML = `
          <div class="metric-box-label">${m.dataset.replace("_", " ")}</div>
          <div class="metric-box-value">${(m.test_accuracy * 100).toFixed(2)}%</div>
          <div class="metric-box-sub">Macro F1 ${(m.macro_f1 * 100).toFixed(2)}% · ${m.num_samples.toLocaleString()} test samples</div>
        `;
        els.metricsSummary.appendChild(box);
      });

      els.reportsGallery.innerHTML = "";
      data.figures.forEach((fig) => {
        const card = document.createElement("figure");
        card.className = "report-fig";
        card.innerHTML = `
          <img src="${fig.url}" alt="${fig.name}" loading="lazy" />
          <figcaption>${fig.name}</figcaption>
        `;
        els.reportsGallery.appendChild(card);
      });
    } catch (err) {
      console.error(err);
    }
  }

  function downloadTextFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function switchTab(nextTab) {
    state.tab = nextTab;
    els.navPills.forEach((p) => p.classList.toggle("active", p.dataset.tab === nextTab));
    const activeNav = document.querySelector(".nav-pill.active");
    if (els.mobileHeaderTitle && activeNav) {
      els.mobileHeaderTitle.textContent = activeNav.textContent.trim();
    }
    if (nextTab === "metrics" && els.btnMobileNew) {
      els.btnMobileNew.classList.add("hidden");
    }
    moveGlider(els.mainNav, activeNav, els.navGlider, true);
    renderActiveWorkspace();
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // Navigation & Stage Pills
  els.navPills.forEach((pill) => {
    pill.addEventListener("click", () => switchTab(pill.dataset.tab));
  });

  els.stagePills.forEach((pill) => {
    pill.addEventListener("click", () => {
      state.stage = pill.dataset.stage;
      state.previewClean = false;
      els.btnToggleClean.classList.remove("active");
      els.stagePills.forEach((p) => p.classList.toggle("active", p.dataset.stage === state.stage));
      moveGlider(els.stageBar, pill, els.stageGlider, true);
      renderPreviewStage();
    });
  });

  els.btnToggleClean.addEventListener("click", () => {
    state.previewClean = !state.previewClean;
    els.btnToggleClean.classList.toggle("active", state.previewClean);
    renderPreviewStage();
  });

  els.btnDownloadClean.addEventListener("click", () => {
    const item = currentItem();
    if (!item || !item.result || !item.result.clean_scan) return;
    const stem = (item.filename || "scan").replace(/\.[^.]+$/, "");
    const a = document.createElement("a");
    a.href = item.result.clean_scan;
    a.download = `${stem}_clean_scan.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  });

  // Launch Gate Actions (2 clean buttons + sample orbs + Ctrl+V paste)
  document.getElementById("btn-gate-scan").addEventListener("click", () => {
    openCameraModal();
  });

  els.gateSampleChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const sampleKey = state.tab === "text" ? "sample_text" : chip.dataset.sample;
      if (sampleKey) {
        if (state.tab !== "text") els.sampleSelect.value = sampleKey;
        runSampleScan(sampleKey);
      }
    });
  });

  document.getElementById("btn-camera-fallback-sample").addEventListener("click", () => {
    closeCameraModal();
    const sampleKey = state.tab === "text" ? "sample_text" : "sample_clean";
    if (state.tab !== "text") els.sampleSelect.value = sampleKey;
    runSampleScan(sampleKey);
  });

  window.addEventListener("paste", (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    const pastedFiles = [];
    for (const it of items) {
      if (it.kind === "file" && it.type.startsWith("image/")) {
        const f = it.getAsFile();
        if (f) pastedFiles.push(f);
      }
    }
    if (pastedFiles.length > 0) {
      processUploadedFiles(pastedFiles);
    }
  });

  document.getElementById("btn-gate-upload").addEventListener("click", () => {
    els.fileInput.value = "";
    els.fileInput.click();
  });

  document.getElementById("btn-new-scan").addEventListener("click", () => {
    const bucket = currentBucket();
    bucket.items = [];
    bucket.activeIdx = 0;
    els.fileInput.value = "";
    renderActiveWorkspace();
  });

  if (els.btnMobileNew) {
    els.btnMobileNew.addEventListener("click", () => {
      const bucket = currentBucket();
      bucket.items = [];
      bucket.activeIdx = 0;
      els.fileInput.value = "";
      renderActiveWorkspace();
    });
  }

  // Batch Prev / Next
  document.getElementById("btn-batch-prev").addEventListener("click", () => {
    const bucket = currentBucket();
    if (bucket.items.length <= 1) return;
    bucket.activeIdx = (bucket.activeIdx - 1 + bucket.items.length) % bucket.items.length;
    renderActiveWorkspace();
  });

  document.getElementById("btn-batch-next").addEventListener("click", () => {
    const bucket = currentBucket();
    if (bucket.items.length <= 1) return;
    bucket.activeIdx = (bucket.activeIdx + 1) % bucket.items.length;
    renderActiveWorkspace();
  });

  // Workspace Toolbar
  document.getElementById("btn-zoom-in").addEventListener("click", () => {
    state.zoom = Math.min(2.5, Number((state.zoom + 0.25).toFixed(2)));
    applyTransform();
  });
  document.getElementById("btn-zoom-out").addEventListener("click", () => {
    state.zoom = Math.max(0.5, Number((state.zoom - 0.25).toFixed(2)));
    applyTransform();
  });
  document.getElementById("btn-zoom-fit").addEventListener("click", () => {
    state.zoom = 1.0;
    state.rotation = 0;
    applyTransform();
  });
  document.getElementById("btn-rotate").addEventListener("click", () => {
    state.rotation = (state.rotation + 90) % 360;
    applyTransform();
  });

  document.getElementById("btn-upload").addEventListener("click", () => {
    els.fileInput.value = "";
    els.fileInput.click();
  });
  document.getElementById("btn-rescan").addEventListener("click", () => rescanCurrentBatch());

  els.fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      processUploadedFiles(e.target.files);
    }
  });

  els.sampleSelect.addEventListener("change", () => runSampleScan(els.sampleSelect.value));
  els.domainSelect.addEventListener("change", () => rescanCurrentBatch());
  els.freeformTextarea.addEventListener("input", (e) => {
    const item = currentItem();
    if (item) item.freeformText = e.target.value;
  });

  // Drag & Drop on both Launch Gate & Workspace Preview
  [els.gateDropZone, els.dropZone].forEach((zone) => {
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("drag-over");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("drag-over");
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        processUploadedFiles(e.dataTransfer.files);
      }
    });
  });

  // Export JSON / CSV / TXT (Single or Full Batch)
  els.btnExportJson.addEventListener("click", () => {
    const bucket = currentBucket();
    if (bucket.items.length === 0) return;

    const item0 = currentItem();
    const isFreeformExport = item0 && item0.result ? item0.result.mode === "freeform" : state.tab === "text";

    if (isFreeformExport) {
      const payload =
        bucket.items.length === 1
          ? { text: bucket.items[0].freeformText, lines: bucket.items[0].result.extracted_data }
          : bucket.items.map((it) => ({ filename: it.filename, text: it.freeformText, lines: it.result.extracted_data }));
      downloadTextFile("text_recognition_result.json", JSON.stringify(payload, null, 2), "application/json");
      return;
    }

    const payload =
      bucket.items.length === 1
        ? bucket.items[0].editableData
        : bucket.items.map((it) => ({ filename: it.filename, ...it.editableData }));
    downloadTextFile("form_recognition_result.json", JSON.stringify(payload, null, 2), "application/json");
  });

  els.btnExportCsv.addEventListener("click", () => {
    const bucket = currentBucket();
    if (bucket.items.length === 0) return;

    const item0 = currentItem();
    const isFreeformExport = item0 && item0.result ? item0.result.mode === "freeform" : state.tab === "text";

    if (isFreeformExport) {
      const txt =
        bucket.items.length === 1
          ? bucket.items[0].freeformText
          : bucket.items.map((it) => `=== ${it.filename} ===\n${it.freeformText}`).join("\n\n");
      downloadTextFile("text_recognition_result.txt", txt, "text/plain");
      return;
    }

    const records =
      bucket.items.length === 1
        ? [bucket.items[0].editableData]
        : bucket.items.map((it) => ({ filename: it.filename, ...it.editableData }));

    const keys = [];
    records.forEach((rec) => {
      Object.keys(rec).forEach((k) => {
        if (!keys.includes(k)) keys.push(k);
      });
    });
    const esc = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;
    const rows = [keys.map(esc).join(",")];
    records.forEach((rec) => rows.push(keys.map((k) => esc(rec[k])).join(",")));
    downloadTextFile("form_recognition_result.csv", `${rows.join("\n")}\n`, "text/csv");
  });

  // Camera Modal bindings
  document.getElementById("btn-close-camera").addEventListener("click", closeCameraModal);
  document.getElementById("btn-cancel-camera").addEventListener("click", closeCameraModal);
  document.getElementById("btn-capture-camera").addEventListener("click", () => {
    if (!state.cameraStream || !els.cameraVideo.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = els.cameraVideo.videoWidth;
    canvas.height = els.cameraVideo.videoHeight;
    canvas.getContext("2d").drawImage(els.cameraVideo, 0, 0);
    canvas.toBlob((blob) => {
      closeCameraModal();
      if (blob) {
        const file = new File([blob], "camera_scan.png", { type: "image/png" });
        processUploadedFiles([file]);
      }
    }, "image/png");
  });

  // Settings modal bindings
  document.getElementById("btn-open-settings").addEventListener("click", () => {
    els.settingsModal.classList.remove("hidden");
  });
  document.getElementById("btn-close-settings").addEventListener("click", () => {
    els.settingsModal.classList.add("hidden");
  });
  els.settingsModal.addEventListener("click", (e) => {
    if (e.target === els.settingsModal) els.settingsModal.classList.add("hidden");
  });
  document.getElementById("btn-apply-settings").addEventListener("click", () => {
    els.settingsModal.classList.add("hidden");
    rescanCurrentBatch();
  });
  document.getElementById("btn-reload-models").addEventListener("click", async () => {
    await fetch("/api/reload-models", { method: "POST" });
    await loadHealth();
  });

  ["set-denoise-strength", "set-block-size", "set-adaptive-c"].forEach((id) => {
    const input = document.getElementById(id);
    const mapLbl = {
      "set-denoise-strength": "lbl-denoise",
      "set-block-size": "lbl-block",
      "set-adaptive-c": "lbl-c",
    };
    input.addEventListener("input", () => {
      document.getElementById(mapLbl[id]).textContent = input.value;
    });
  });

  // Synthetic form submission
  els.syntheticForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(els.syntheticForm);
    const payload = {
      field_values: {
        Name_of_the_Candidate: fd.get("Name_of_the_Candidate"),
        Registration_Number: fd.get("Registration_Number"),
        Roll_Number: fd.get("Roll_Number"),
        Programme: fd.get("Programme"),
        Semester: fd.get("Semester"),
        Gender: fd.get("Gender"),
        Course_Code: fd.get("Course_Code"),
        Course_Name: fd.get("Course_Name"),
      },
      tilt_deg: Number(fd.get("tilt_deg")),
      shadow_strength: Number(fd.get("shadow_strength")),
      noise_sigma: Number(fd.get("noise_sigma")),
      settings: getSettings(),
    };
    const resp = await fetch("/api/scan-synthetic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (resp.ok) {
      const res = await resp.json();
      state.tabData.document.items = [
        {
          filename: "synthetic_scan.png",
          file: null,
          sampleKey: null,
          result: res,
          editableData: { ...res.extracted_data },
          freeformText: "",
        },
      ];
      state.tabData.document.activeIdx = 0;
      switchTab("document");
    }
  });

  window.addEventListener("resize", () => {
    syncGliders(false);
    syncAllSlideArrows();
  });
  window.addEventListener("orientationchange", () => {
    window.setTimeout(() => {
      syncGliders(false);
      syncAllSlideArrows();
    }, 120);
  });
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      syncGliders(false);
      syncAllSlideArrows();
    });
  }
  syncGliders(false);

  function syncArrowsFor(targetId) {
    const strip = document.getElementById(targetId);
    if (!strip) return;
    const prevBtn = document.querySelector(`.slide-arrow[data-target="${targetId}"][data-dir="-1"]`);
    const nextBtn = document.querySelector(`.slide-arrow[data-target="${targetId}"][data-dir="1"]`);
    if (!prevBtn || !nextBtn) return;

    const maxScroll = strip.scrollWidth - strip.clientWidth;
    const hasOverflow = maxScroll > 4;
    prevBtn.classList.toggle("is-hidden", !hasOverflow);
    nextBtn.classList.toggle("is-hidden", !hasOverflow);
    if (hasOverflow) {
      prevBtn.classList.toggle("is-disabled", strip.scrollLeft <= 2);
      nextBtn.classList.toggle("is-disabled", strip.scrollLeft >= maxScroll - 2);
    }
  }

  function syncAllSlideArrows() {
    syncArrowsFor("field-filter-bar");
    syncArrowsFor("char-tiles");
  }

  // Hold-to-drag sliding + wheel horizontal slide (zero visible scrollbars)
  [els.fieldFilterBar, els.charTiles].forEach((strip) => {
    let isDown = false;
    let startX = 0;
    let startScroll = 0;
    let dragged = false;

    strip.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      isDown = true;
      dragged = false;
      startX = e.pageX;
      startScroll = strip.scrollLeft;
      strip.classList.add("is-dragging");
    });

    window.addEventListener("mousemove", (e) => {
      if (!isDown) return;
      const dx = e.pageX - startX;
      if (Math.abs(dx) > 4) dragged = true;
      strip.scrollLeft = startScroll - dx;
      syncArrowsFor(strip.id);
    });

    window.addEventListener("mouseup", () => {
      if (!isDown) return;
      isDown = false;
      strip.classList.remove("is-dragging");
      window.setTimeout(() => {
        dragged = false;
      }, 30);
    });

    strip.addEventListener(
      "click",
      (e) => {
        if (dragged) {
          e.preventDefault();
          e.stopPropagation();
        }
      },
      true
    );

    strip.addEventListener(
      "wheel",
      (e) => {
        if (Math.abs(e.deltaY) > Math.abs(e.deltaX) && strip.scrollWidth > strip.clientWidth) {
          e.preventDefault();
          strip.scrollLeft += e.deltaY;
          syncArrowsFor(strip.id);
        }
      },
      { passive: false }
    );

    strip.addEventListener("scroll", () => syncArrowsFor(strip.id));
  });

  // Apple-style '<' '>' tap & press-and-hold smooth sliding buttons
  document.querySelectorAll(".slide-arrow").forEach((btn) => {
    let holdRaf = null;
    let holdTimer = null;
    let heldLong = false;

    const stepHold = (strip, dir) => {
      strip.scrollLeft += dir * 7;
      syncArrowsFor(strip.id);
      holdRaf = window.requestAnimationFrame(() => stepHold(strip, dir));
    };

    const stopHold = () => {
      window.clearTimeout(holdTimer);
      if (holdRaf) {
        window.cancelAnimationFrame(holdRaf);
        holdRaf = null;
      }
    };

    btn.addEventListener("mousedown", (e) => {
      if (e.button !== 0) return;
      const strip = document.getElementById(btn.dataset.target);
      const dir = Number(btn.dataset.dir);
      heldLong = false;
      holdTimer = window.setTimeout(() => {
        heldLong = true;
        stepHold(strip, dir);
      }, 180);
    });

    btn.addEventListener("mouseup", () => {
      const strip = document.getElementById(btn.dataset.target);
      const dir = Number(btn.dataset.dir);
      stopHold();
      if (!heldLong && strip) {
        strip.scrollBy({ left: dir * 180, behavior: "smooth" });
        window.setTimeout(() => syncArrowsFor(strip.id), 240);
      }
    });

    btn.addEventListener("mouseleave", stopHold);

    // Touch tap / press-and-hold support for mobile devices
    btn.addEventListener("touchstart", (e) => {
      e.preventDefault();
      const strip = document.getElementById(btn.dataset.target);
      const dir = Number(btn.dataset.dir);
      heldLong = false;
      holdTimer = window.setTimeout(() => {
        heldLong = true;
        stepHold(strip, dir);
      }, 180);
    }, { passive: false });

    btn.addEventListener("touchend", () => {
      const strip = document.getElementById(btn.dataset.target);
      const dir = Number(btn.dataset.dir);
      stopHold();
      if (!heldLong && strip) {
        strip.scrollBy({ left: dir * 180, behavior: "smooth" });
        window.setTimeout(() => syncArrowsFor(strip.id), 240);
      }
    });

    btn.addEventListener("touchcancel", stopHold);
  });

  // Initialize cleanly at the Scan / Upload gate
  loadHealth();
  renderActiveWorkspace();
})();
