/* RustyMetal Apple Silicon Leaderboard UI (`rustymetal-lb-v1`).
 * Zero external libraries or CDNs. Strict DOM text insertion (`textContent` / `createElement` ONLY).
 */
(function () {
  "use strict";

  var PAGE_LIMIT = 50;
  var ID_RE = /^[0-9a-f]{16}$/;

  var state = {
    chip: "",
    model: "",
    ram_gb: "",
    tier: "",
    q: "",
    eval_verified: false,
    zero_swap: false,
    best_only: false,
    sort: "decode_tps",
    order: "desc",
    offset: 0,
    openId: "",
    selectedDetail: null
  };

  function byId(id) {
    return document.getElementById(id);
  }

  function clearChildren(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function makeEl(tag, className, text) {
    var el = document.createElement(tag);
    if (className) {
      el.className = className;
    }
    if (text !== undefined && text !== null) {
      el.textContent = String(text);
    }
    return el;
  }

  function fmtNum(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
      return "—";
    }
    return Number(val).toFixed(digits);
  }

  function fmtBytes(bytes) {
    if (!bytes || bytes <= 0) {
      return "—";
    }
    return (Number(bytes) / 1e9).toFixed(2) + " GB";
  }

  function readUrlState() {
    var sp = new URLSearchParams(window.location.search);
    state.chip = sp.get("chip") || "";
    state.model = sp.get("model") || "";
    state.ram_gb = sp.get("ram_gb") || "";
    state.tier = sp.get("tier") || "";
    state.q = sp.get("q") || "";
    state.eval_verified = sp.get("eval_verified") === "1";
    state.zero_swap = sp.get("zero_swap") === "1";
    state.best_only = sp.get("best_only") === "1";
    state.sort = sp.get("sort") || "decode_tps";
    state.order = sp.get("order") === "asc" ? "asc" : "desc";
    var rawOff = parseInt(sp.get("offset") || "0", 10);
    state.offset = Number.isFinite(rawOff) && rawOff >= 0 ? rawOff : 0;
    var rawId = sp.get("id") || "";
    state.openId = ID_RE.test(rawId) ? rawId : "";
    return state.openId;
  }

  function writeUrlState(openId) {
    var sp = new URLSearchParams();
    if (state.chip) { sp.set("chip", state.chip); }
    if (state.model) { sp.set("model", state.model); }
    if (state.ram_gb) { sp.set("ram_gb", state.ram_gb); }
    if (state.tier) { sp.set("tier", state.tier); }
    if (state.q) { sp.set("q", state.q); }
    if (state.eval_verified) { sp.set("eval_verified", "1"); }
    if (state.zero_swap) { sp.set("zero_swap", "1"); }
    if (state.best_only) { sp.set("best_only", "1"); }
    if (state.sort !== "decode_tps") { sp.set("sort", state.sort); }
    if (state.order !== "desc") { sp.set("order", state.order); }
    if (state.offset > 0) { sp.set("offset", String(state.offset)); }
    if (openId && ID_RE.test(openId)) { sp.set("id", openId); }
    var qs = sp.toString();
    var nextUrl = window.location.pathname + (qs ? "?" + qs : "");
    window.history.replaceState(null, "", nextUrl);
  }

  function syncControlsFromState() {
    var pills = document.querySelectorAll(".chip-pills .pill");
    pills.forEach(function (btn) {
      var active = (btn.getAttribute("data-chip") || "") === state.chip;
      btn.classList.toggle("active", active);
    });
    byId("toggle-eval").setAttribute("aria-pressed", state.eval_verified ? "true" : "false");
    byId("toggle-zeroswap").setAttribute("aria-pressed", state.zero_swap ? "true" : "false");
    byId("toggle-best").setAttribute("aria-pressed", state.best_only ? "true" : "false");

    byId("filter-ram").value = state.ram_gb;
    byId("filter-tier").value = state.tier;
    byId("filter-q").value = state.q;
    byId("filter-sort").value = state.sort;
    byId("btn-order").textContent = state.order === "asc" ? "ASC ↑" : "DESC ↓";

    var ths = document.querySelectorAll("th.sortable");
    ths.forEach(function (th) {
      var col = th.getAttribute("data-sort");
      if (col === state.sort) {
        th.setAttribute("aria-sort", state.order === "asc" ? "ascending" : "descending");
      } else {
        th.setAttribute("aria-sort", "none");
      }
    });
  }

  function populateModelDropdown(models) {
    var sel = byId("filter-model");
    var current = state.model;
    clearChildren(sel);
    var allOpt = makeEl("option", "", "All Models");
    allOpt.value = "";
    sel.appendChild(allOpt);
    (models || []).forEach(function (m) {
      var opt = makeEl("option", "", m);
      opt.value = m;
      sel.appendChild(opt);
    });
    sel.value = current;
  }

  function renderKpis(kpis) {
    if (!kpis) { return; }
    byId("kpi-total").textContent = String(kpis.total_submissions || 0);
    byId("kpi-verified").textContent = String(kpis.eval_verified_submissions || 0);
    byId("kpi-fleet").textContent =
      String(kpis.distinct_chips || 0) + " / " + String(kpis.distinct_models || 0);
    byId("kpi-decode").textContent =
      kpis.peak_decode_tps ? fmtNum(kpis.peak_decode_tps, 1) + " tok/s" : "—";
    byId("kpi-prefill").textContent =
      kpis.peak_prefill_tps ? fmtNum(kpis.peak_prefill_tps, 0) + " tok/s" : "—";
    byId("kpi-ratio").textContent =
      kpis.peak_llama_cpp_ratio ? fmtNum(kpis.peak_llama_cpp_ratio, 2) + "×" : "—";
  }

  function renderTable(items, meta) {
    var tbody = byId("lb-tbody");
    clearChildren(tbody);

    if (!items || items.length === 0) {
      var emptyTr = makeEl("tr");
      var emptyTd = makeEl("td", "", "No benchmark runs match the current filters.");
      emptyTd.colSpan = 9;
      emptyTr.appendChild(emptyTd);
      tbody.appendChild(emptyTr);
      byId("page-summary").textContent = "0 results";
      byId("btn-prev").disabled = true;
      byId("btn-next").disabled = true;
      return;
    }

    var maxDecode = 1;
    items.forEach(function (r) {
      if (Number(r.decode_tps) > maxDecode) {
        maxDecode = Number(r.decode_tps);
      }
    });

    items.forEach(function (row, idx) {
      var tr = makeEl("tr");
      tr.tabIndex = 0;
      tr.addEventListener("click", function () {
        openProofModal(row.id, false);
      });
      tr.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          openProofModal(row.id, false);
        }
      });

      var rankTd = makeEl("td", "num", String((meta.offset || 0) + idx + 1));
      rankTd.setAttribute("data-label", "Rank");
      tr.appendChild(rankTd);

      var hwTd = makeEl("td");
      hwTd.setAttribute("data-label", "Silicon & RAM");
      hwTd.appendChild(makeEl("span", "cell-primary", row.chip));
      hwTd.appendChild(
        makeEl("span", "cell-sub", row.ram_gb + " GB · " + row.gpu_cores + " GPU · macOS " + row.macos_version)
      );
      tr.appendChild(hwTd);

      var modTd = makeEl("td");
      modTd.setAttribute("data-label", "Model & Quant");
      modTd.appendChild(makeEl("span", "cell-primary", row.model_name));
      var activeNote = row.active_bytes < row.file_bytes
        ? " (MoE active " + fmtBytes(row.active_bytes) + ")"
        : "";
      modTd.appendChild(
        makeEl("span", "cell-sub", row.quant + " · " + fmtBytes(row.file_bytes) + activeNote)
      );
      tr.appendChild(modTd);

      var decTd = makeEl("td", "num");
      decTd.setAttribute("data-label", "Decode tok/s");
      decTd.appendChild(makeEl("span", "cell-primary", fmtNum(row.decode_tps, 2)));
      var meter = makeEl("div", "bar-meter");
      var fill = makeEl("div", "bar-fill");
      var pct = Math.max(4, Math.min(100, Math.round((Number(row.decode_tps) / maxDecode) * 100)));
      fill.style.width = pct + "%";
      meter.appendChild(fill);
      decTd.appendChild(meter);
      tr.appendChild(decTd);

      var preTd = makeEl("td", "num", fmtNum(row.prefill_tps, 1));
      preTd.setAttribute("data-label", "Prefill tok/s");
      tr.appendChild(preTd);

      var ratTd = makeEl("td", "num");
      ratTd.setAttribute("data-label", "vs llama.cpp");
      if (row.llama_cpp_ratio !== null && row.llama_cpp_ratio !== undefined) {
        var rVal = Number(row.llama_cpp_ratio);
        ratTd.appendChild(
          makeEl("span", rVal >= 1.0 ? "ratio-up" : "ratio-neutral", fmtNum(rVal, 2) + "×")
        );
      } else {
        ratTd.textContent = "—";
      }
      tr.appendChild(ratTd);

      var rssTd = makeEl("td", "num");
      rssTd.setAttribute("data-label", "Footprint");
      rssTd.appendChild(makeEl("span", "cell-primary", fmtNum(Number(row.peak_rss_mb) / 1024.0, 2) + " GB"));
      rssTd.appendChild(makeEl("span", "cell-sub", "ctx " + row.ctx_len));
      tr.appendChild(rssTd);

      var proofTd = makeEl("td");
      proofTd.setAttribute("data-label", "Proof & Tier");
      if (row.eval_verified) {
        proofTd.appendChild(makeEl("span", "badge badge-gold", "◆ EVAL 4/4"));
      }
      if (row.zero_swap) {
        proofTd.appendChild(makeEl("span", "badge badge-ok", "▲ 0-SWAP"));
      }
      var tierLabel = row.provenance_tier === "official_ci"
        ? "OFFICIAL CI"
        : row.provenance_tier === "verified_audit"
          ? "AUDIT"
          : "CLI";
      proofTd.appendChild(
        makeEl("span", row.provenance_tier === "official_ci" ? "badge badge-cyan" : "badge badge-muted", tierLabel)
      );
      tr.appendChild(proofTd);

      var cardTd = makeEl("td");
      cardTd.setAttribute("data-label", "Card");
      var cardBtn = makeEl("button", "btn-ghost", "Card");
      cardBtn.type = "button";
      cardBtn.addEventListener("click", function (ev) {
        ev.stopPropagation();
        openProofModal(row.id, true);
      });
      cardTd.appendChild(cardBtn);
      tr.appendChild(cardTd);

      tbody.appendChild(tr);
    });

    var start = (meta.offset || 0) + 1;
    var end = (meta.offset || 0) + items.length;
    byId("page-summary").textContent =
      "Showing " + start + "–" + end + " of " + (meta.total || items.length) + " runs";
    byId("btn-prev").disabled = (meta.offset || 0) <= 0;
    byId("btn-next").disabled = end >= (meta.total || 0);
  }

  function showError(msg) {
    var banner = byId("status-banner");
    if (!msg) {
      banner.hidden = true;
      banner.textContent = "";
      return;
    }
    banner.textContent = msg;
    banner.hidden = false;
  }

  function buildApiQuery() {
    var sp = new URLSearchParams();
    sp.set("limit", String(PAGE_LIMIT));
    sp.set("offset", String(state.offset));
    sp.set("sort", state.sort);
    sp.set("order", state.order);
    if (state.chip) { sp.set("chip", state.chip); }
    if (state.model) { sp.set("model", state.model); }
    if (state.ram_gb) { sp.set("ram_gb", state.ram_gb); }
    if (state.tier) { sp.set("tier", state.tier); }
    if (state.q) { sp.set("q", state.q); }
    if (state.eval_verified) { sp.set("eval_verified", "1"); }
    if (state.zero_swap) { sp.set("zero_swap", "1"); }
    if (state.best_only) { sp.set("best_only", "1"); }
    return "/api/v1/leaderboard?" + sp.toString();
  }

  function fetchLeaderboard() {
    showError("");
    syncControlsFromState();
    writeUrlState(state.openId);
    fetch(buildApiQuery(), { headers: { "Accept": "application/json" } })
      .then(function (res) {
        if (!res.ok) {
          throw new Error("Leaderboard API returned HTTP " + res.status);
        }
        return res.json();
      })
      .then(function (data) {
        var meta = data.meta || {};
        if (meta.filters && meta.filters.models) {
          populateModelDropdown(meta.filters.models);
        }
        renderKpis(meta.kpis);
        renderTable(data.items || [], meta);
      })
      .catch(function (err) {
        showError("Unable to load leaderboard telemetry: " + err.message);
      });
  }

  function setModalTab(showCard) {
    byId("tab-btn-proof").classList.toggle("active", !showCard);
    byId("tab-btn-proof").setAttribute("aria-selected", showCard ? "false" : "true");
    byId("tab-btn-card").classList.toggle("active", showCard);
    byId("tab-btn-card").setAttribute("aria-selected", showCard ? "true" : "false");
    byId("tab-panel-proof").hidden = showCard;
    byId("tab-panel-card").hidden = !showCard;
    if (showCard && state.selectedDetail) {
      drawTelemetryCard(state.selectedDetail);
    }
  }

  function openProofModal(subId, openCardTab) {
    if (!ID_RE.test(subId)) { return; }
    state.openId = subId;
    writeUrlState(subId);
    fetch("/api/v1/leaderboard/" + encodeURIComponent(subId), {
      headers: { "Accept": "application/json" }
    })
      .then(function (res) {
        if (!res.ok) {
          throw new Error("HTTP " + res.status);
        }
        return res.json();
      })
      .then(function (detail) {
        state.selectedDetail = detail;
        writeUrlState(detail.id);
        byId("modal-id-tag").textContent = "PROOF // " + detail.id + " · " + detail.provenance_tier;
        byId("modal-title").textContent = detail.chip + " (" + detail.ram_gb + " GB) — " + detail.model_name;
        byId("modal-repro-cmd").textContent = detail.reproduce_cmd || "—";
        byId("modal-payload-sha").textContent = detail.payload_sha256 || "—";
        byId("modal-eval-sha").textContent = detail.eval_sha256 || "Not run (official_ci throughput record)";

        var gatesTbody = byId("modal-gates-tbody");
        clearChildren(gatesTbody);
        var proofs = detail.eval_proofs || [];
        byId("modal-gates-section").hidden = proofs.length === 0;
        proofs.forEach(function (g) {
          var gTr = makeEl("tr");
          gTr.appendChild(makeEl("td", "", g.gate_id));
          gTr.appendChild(makeEl("td", g.passed ? "ratio-up" : "", g.passed ? "PASS (1)" : "FAIL (0)"));
          gTr.appendChild(makeEl("td", "num", String(g.tokens_generated)));
          gTr.appendChild(makeEl("td", "num", fmtNum(g.elapsed_ms, 1)));
          gTr.appendChild(makeEl("td", "", g.output_sha256));
          gatesTbody.appendChild(gTr);
        });

        byId("modal-json-dump").textContent = JSON.stringify(detail, null, 2);
        setModalTab(Boolean(openCardTab));
        var dlg = byId("proof-modal");
        if (typeof dlg.showModal === "function") {
          if (!dlg.open) { dlg.showModal(); }
        } else {
          dlg.setAttribute("open", "open");
        }
      })
      .catch(function (err) {
        state.openId = "";
        writeUrlState("");
        showError("Could not load proof " + subId + ": " + err.message);
      });
  }

  function drawTelemetryCard(d) {
    var canvas = byId("share-canvas");
    var ctx = canvas.getContext("2d");
    if (!ctx) { return; }

    ctx.fillStyle = "#05070C";
    ctx.fillRect(0, 0, 1200, 630);

    // Chamfered instrument hull
    ctx.fillStyle = "#0F1624";
    ctx.beginPath();
    ctx.moveTo(40, 40);
    ctx.lineTo(1132, 40);
    ctx.lineTo(1160, 68);
    ctx.lineTo(1160, 590);
    ctx.lineTo(40, 590);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "#1E2B42";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Leading amber rail
    ctx.fillStyle = "#F27D26";
    ctx.fillRect(40, 40, 8, 550);
    ctx.fillRect(72, 72, 90, 10);
    ctx.fillStyle = "#B84B14";
    ctx.fillRect(168, 72, 140, 10);
    ctx.fillStyle = "#1E2B42";
    ctx.fillRect(314, 75, 620, 4);

    ctx.fillStyle = "#7A8CA6";
    ctx.font = "600 18px ui-monospace, Menlo, monospace";
    ctx.fillText("RUSTYMETAL // SILICON TELEMETRY", 72, 118);

    ctx.fillStyle = d.eval_verified ? "#E8B949" : "#38D4E8";
    var seal = d.eval_verified ? "◆ EVAL 4/4 · 0-ULP EXACT" : "● " + String(d.provenance_tier).toUpperCase();
    ctx.fillText(seal, 820, 118);

    ctx.fillStyle = "#EFF3F8";
    ctx.font = "700 44px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillText(String(d.model_name).slice(0, 42), 72, 182);

    ctx.fillStyle = "#A6B4C8";
    ctx.font = "500 26px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillText(
      d.chip + " · " + d.ram_gb + " GB Unified · " + d.quant + " · ctx " + d.ctx_len,
      72,
      226
    );

    // Metric panels
    var boxes = [
      { label: "DECODE THROUGHPUT", val: fmtNum(d.decode_tps, 2) + " tok/s", color: "#FFA64D" },
      { label: "PREFILL THROUGHPUT", val: fmtNum(d.prefill_tps, 1) + " tok/s", color: "#38D4E8" },
      {
        label: "VS LLAMA.CPP",
        val: d.llama_cpp_ratio ? fmtNum(d.llama_cpp_ratio, 2) + "×" : "N/A",
        color: "#22D39A"
      },
      {
        label: "PEAK FOOTPRINT",
        val: fmtNum(Number(d.peak_rss_mb) / 1024.0, 2) + " GB",
        color: "#EFF3F8"
      }
    ];

    boxes.forEach(function (b, i) {
      var x = 72 + i * 265;
      var y = 278;
      ctx.fillStyle = "#0A0F1A";
      ctx.fillRect(x, y, 245, 165);
      ctx.strokeStyle = "#1E2B42";
      ctx.strokeRect(x, y, 245, 165);

      ctx.fillStyle = "#7A8CA6";
      ctx.font = "600 15px ui-monospace, Menlo, monospace";
      ctx.fillText(b.label, x + 18, y + 38);

      ctx.fillStyle = b.color;
      ctx.font = "700 34px ui-monospace, Menlo, monospace";
      ctx.fillText(b.val, x + 18, y + 108);
    });

    ctx.fillStyle = "#7A8CA6";
    ctx.font = "500 17px ui-monospace, Menlo, monospace";
    ctx.fillText("ID: " + d.id + "   SHA-256: " + String(d.payload_sha256).slice(0, 32) + "…", 72, 515);
    ctx.fillStyle = "#F27D26";
    ctx.fillText("rustymetal.org/leaderboard/?id=" + d.id, 72, 552);
  }

  function copyText(text, btn) {
    if (!navigator.clipboard || !text) { return; }
    var orig = btn.textContent;
    navigator.clipboard.writeText(text).then(function () {
      btn.textContent = "Copied ✓";
      setTimeout(function () { btn.textContent = orig; }, 1400);
    });
  }

  function wireEvents() {
    byId("cta-copy-btn").addEventListener("click", function () {
      copyText(byId("cta-cmd-text").textContent, byId("cta-copy-btn"));
    });

    document.querySelectorAll(".chip-pills .pill").forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.chip = btn.getAttribute("data-chip") || "";
        state.offset = 0;
        fetchLeaderboard();
      });
    });

    byId("toggle-eval").addEventListener("click", function () {
      state.eval_verified = !state.eval_verified;
      state.offset = 0;
      fetchLeaderboard();
    });
    byId("toggle-zeroswap").addEventListener("click", function () {
      state.zero_swap = !state.zero_swap;
      state.offset = 0;
      fetchLeaderboard();
    });
    byId("toggle-best").addEventListener("click", function () {
      state.best_only = !state.best_only;
      state.offset = 0;
      fetchLeaderboard();
    });

    byId("filter-model").addEventListener("change", function (ev) {
      state.model = ev.target.value;
      state.offset = 0;
      fetchLeaderboard();
    });
    byId("filter-ram").addEventListener("change", function (ev) {
      state.ram_gb = ev.target.value;
      state.offset = 0;
      fetchLeaderboard();
    });
    byId("filter-tier").addEventListener("change", function (ev) {
      state.tier = ev.target.value;
      state.offset = 0;
      fetchLeaderboard();
    });
    byId("filter-sort").addEventListener("change", function (ev) {
      state.sort = ev.target.value;
      state.offset = 0;
      fetchLeaderboard();
    });

    var searchTimer = null;
    byId("filter-q").addEventListener("input", function (ev) {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(function () {
        state.q = ev.target.value.trim();
        state.offset = 0;
        fetchLeaderboard();
      }, 220);
    });

    byId("btn-order").addEventListener("click", function () {
      state.order = state.order === "desc" ? "asc" : "desc";
      state.offset = 0;
      fetchLeaderboard();
    });

    byId("btn-reset").addEventListener("click", function () {
      state.chip = "";
      state.model = "";
      state.ram_gb = "";
      state.tier = "";
      state.q = "";
      state.eval_verified = false;
      state.zero_swap = false;
      state.best_only = false;
      state.sort = "decode_tps";
      state.order = "desc";
      state.offset = 0;
      fetchLeaderboard();
    });

    document.querySelectorAll("th.sortable").forEach(function (th) {
      th.addEventListener("click", function () {
        var col = th.getAttribute("data-sort");
        if (state.sort === col) {
          state.order = state.order === "desc" ? "asc" : "desc";
        } else {
          state.sort = col;
          state.order = col === "hot_ttft_ms" ? "asc" : "desc";
        }
        state.offset = 0;
        fetchLeaderboard();
      });
    });

    byId("btn-prev").addEventListener("click", function () {
      state.offset = Math.max(0, state.offset - PAGE_LIMIT);
      fetchLeaderboard();
    });
    byId("btn-next").addEventListener("click", function () {
      state.offset += PAGE_LIMIT;
      fetchLeaderboard();
    });

    var dlg = byId("proof-modal");
    byId("modal-close-btn").addEventListener("click", function () {
      state.openId = "";
      if (dlg.open && typeof dlg.close === "function") {
        dlg.close();
      } else {
        dlg.removeAttribute("open");
      }
      writeUrlState("");
    });
    dlg.addEventListener("close", function () {
      state.openId = "";
      writeUrlState("");
    });

    byId("tab-btn-proof").addEventListener("click", function () { setModalTab(false); });
    byId("tab-btn-card").addEventListener("click", function () { setModalTab(true); });

    byId("modal-copy-repro").addEventListener("click", function () {
      copyText(byId("modal-repro-cmd").textContent, byId("modal-copy-repro"));
    });

    byId("btn-download-png").addEventListener("click", function () {
      if (!state.selectedDetail) { return; }
      var link = document.createElement("a");
      link.download = "rustymetal-" + state.selectedDetail.id + ".png";
      link.href = byId("share-canvas").toDataURL("image/png");
      link.click();
    });

    byId("btn-copy-permalink").addEventListener("click", function () {
      if (!state.selectedDetail) { return; }
      var url = window.location.origin + "/leaderboard/?id=" + state.selectedDetail.id;
      copyText(url, byId("btn-copy-permalink"));
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    var initialId = readUrlState();
    wireEvents();
    fetchLeaderboard();
    if (initialId && ID_RE.test(initialId)) {
      openProofModal(initialId, false);
    }
  });
})();
