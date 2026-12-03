/* ==========================================================================
   Nodus / Filmaker — Web UI controller
   Vanilla ES2020, no build step, no dependencies. Talks to webui.py over
   JSON + SSE. All mutation calls carry the per-run token from <meta>.
   ========================================================================== */
(function () {
  "use strict";

  /* ---------------------------------------------------------------- helpers */

  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));

  function h(tag, attrs) {
    const el = document.createElement(tag);
    if (attrs) {
      for (const key of Object.keys(attrs)) {
        const val = attrs[key];
        if (val === null || val === undefined || val === false) continue;
        if (key === "class") el.className = val;
        else if (key === "text") el.textContent = val;
        else if (key === "dataset") Object.assign(el.dataset, val);
        else if (key === "style" && typeof val === "object") Object.assign(el.style, val);
        else if (key.startsWith("on") && typeof val === "function") {
          el.addEventListener(key.slice(2).toLowerCase(), val);
        } else if (val === true) el.setAttribute(key, "");
        else el.setAttribute(key, val);
      }
    }
    for (let i = 2; i < arguments.length; i++) append(el, arguments[i]);
    return el;
  }

  function append(el, child) {
    if (child === null || child === undefined || child === false) return;
    if (Array.isArray(child)) {
      child.forEach((c) => append(el, c));
      return;
    }
    el.appendChild(child instanceof Node ? child : document.createTextNode(String(child)));
  }

  function fmtBytes(n) {
    n = Number(n) || 0;
    if (n <= 0) return "0 B";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
    return (i <= 1 ? n.toFixed(0) : n.toFixed(1)) + " " + units[i];
  }

  function fmtTime(ts) {
    if (!ts) return "--:--:--";
    try {
      return new Date(ts * 1000).toLocaleTimeString("zh-CN", { hour12: false });
    } catch (e) { return "--:--:--"; }
  }

  function fmtUptime(seconds) {
    const s = Math.max(0, Math.floor(seconds || 0));
    const hh = Math.floor(s / 3600);
    const mm = Math.floor((s % 3600) / 60);
    const ss = s % 60;
    return [hh, mm, ss].map((v) => String(v).padStart(2, "0")).join(":");
  }

  function fmtDuration(seconds) {
    const s = Math.max(0, Math.floor(seconds || 0));
    const hh = Math.floor(s / 3600);
    const mm = Math.floor((s % 3600) / 60);
    const ss = s % 60;
    if (hh > 0) return hh + ":" + String(mm).padStart(2, "0") + ":" + String(ss).padStart(2, "0");
    return String(mm).padStart(2, "0") + ":" + String(ss).padStart(2, "0");
  }

  function basename(path) {
    if (!path) return "";
    const parts = String(path).split(/[\\/]/);
    return parts[parts.length - 1] || "";
  }

  function fileUrl(path) {
    return "/api/file?path=" + encodeURIComponent(String(path || ""));
  }

  function videoEl(src, attrs, note) {
    const v = h("video", Object.assign({ src: src, controls: true, playsinline: true }, attrs || {}));
    v.addEventListener("error", () => {
      v.replaceWith(h("div", { class: "video-fallback" },
        h("b", { text: "无法在此浏览器播放" }),
        h("p", { text: note || "该视频可能是 H.265/HEVC 编码；可下载原片本地播放。" }),
        h("a", { class: "mini-btn", href: src + "&download=1", text: "下载原片" })));
    });
    return v;
  }

  function thumbUrl(path, t) {
    return "/api/thumb?path=" + encodeURIComponent(String(path || "")) + "&t=" + (t || 0.8);
  }

  function shortLabel(text) {
    return String(text || "").split("（")[0].split("(")[0].trim();
  }

  function debounce(fn, ms) {
    let timer = 0;
    return function () {
      const args = arguments;
      clearTimeout(timer);
      timer = setTimeout(() => fn.apply(null, args), ms);
    };
  }

  const TOKEN = ($('meta[name="nodus-token"]') || {}).content || "";
  const VERSION = ($('meta[name="nodus-version"]') || {}).content || "v15";

  class ApiError extends Error {
    constructor(message, data) { super(message); this.name = "ApiError"; this.data = data || {}; }
  }
  class Cancelled extends Error { constructor() { super("cancelled"); this.name = "Cancelled"; } }

  async function apiGet(path) {
    const res = await fetch(path, { cache: "no-store" });
    let data = {};
    try { data = await res.json(); } catch (e) { /* ignore */ }
    if (!res.ok || data.ok === false) {
      throw new ApiError(data.error || "请求失败（HTTP " + res.status + "）", data);
    }
    return data;
  }

  async function apiPost(path, body, retry) {
    const res = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Nodus-Token": TOKEN },
      body: JSON.stringify(body || {}),
      cache: "no-store",
    });
    let data = {};
    try { data = await res.json(); } catch (e) { /* ignore */ }
    if (res.status === 409 && data.confirm && retry !== false) {
      const ok = await confirmRisk(data);
      if (!ok) throw new Cancelled();
      return apiPost(path, Object.assign({}, body, { force: true }), false);
    }
    if (!res.ok || data.ok === false) {
      throw new ApiError(data.error || "请求失败（HTTP " + res.status + "）", data);
    }
    return data;
  }

  function errorDetail(err) {
    const msg = err && err.message ? err.message : String(err);
    const body = h("pre", { class: "report small", text: msg });
    openModal({
      kicker: "ERROR DETAIL",
      title: "操作失败",
      body: h("div", null, body, h("p", { class: "hint", text: "完整信息同时写入 logs/ 下的服务日志。" })),
      actions: [
        { label: "复制详情", kind: "primary", close: false, onClick: () => {
            try {
              navigator.clipboard.writeText(msg);
              toast("已复制错误详情", "", "ok", 2200);
            } catch (e) {
              toast("复制失败", "请手动选中文本复制", "error", 3000);
            }
          } },
        { label: "关闭", kind: "ghost" },
      ],
    });
  }

  function handleError(err) {
    if (err instanceof Cancelled || (err && err.name === "Cancelled")) return;
    console.error(err);
    const msg = err && err.message ? err.message : String(err);
    app.lastError = { message: msg, ts: Date.now() };
    toast("操作失败", msg.length > 160 ? msg.slice(0, 160) + "…" : msg, "error", 7000, () => errorDetail(err));
  }

  /* ---------------------------------------------------------------- pages */

  const PAGES = {
    overview: { title: "总览", kicker: "SYSTEM / 01" },
    generate: { title: "生成控制台", kicker: "PIPELINE / 02" },
    train: { title: "训练监控", kicker: "TRAINING / 03" },
    assets: { title: "资产库", kicker: "ASSETS / 04" },
    crawl: { title: "数据爬取", kicker: "INGEST / 05" },
    review: { title: "审阅中心", kicker: "HUMAN GATES / 06" },
    logs: { title: "日志控制台", kicker: "TELEMETRY / 07" },
    settings: { title: "系统设置", kicker: "CONFIG / 08" },
  };

  const app = {
    state: null,
    page: "overview",
    es: null,
    sseOpen: false,
    logs: [],
    logSeq: 0,
    logFilter: "all",
    logSearch: "",
    settings: null,
    settingsSection: null,
    settingsPatch: {},
    yamlDirty: false,
    selectedStages: new Set(),
    stagesTouched: false,
    genProjectTouched: false,
    styleTouched: false,
    reviewPreviewKey: "",
    reviewEditKey: "",
    reviewEditDirty: false,
    reviewViewer: null,
    assets: [],
    assetKind: "all",
    assetScope: "project",
    assetProject: "",
    assetSearch: "",
    assetsLoading: false,
    assetsLoaded: false,
    assetsLoadedAt: 0,
    lossSeries: {},
    lossVisible: new Set(),
    lossFetchedSeq: -1,
    lossTimer: 0,
    lossLoading: false,
    logScale: true,
    crawlMode: "video",
    crawlSel: {
      video: new Set(["bilibili", "youku", "tencent", "iqiyi"]),
      assets: new Set(["bing", "baidu", "sogou"]),
    },
    movieSrc: "",
    movieErrorSrc: "",
    chartModels: "",
    renderQueued: false,
    renderTimer: 0,
    modalStack: [],
    genSettings: null,
    genSettingsAt: 0,
    genPresetBusy: false,
    genRun: { key: "", lastPct: -1, lastTs: 0, rate: 0 },
    genBannerKey: "",
    trainBannerKey: "",
    reviewSeenAt: 0,
    reviewSeenRid: "",
    assetLimit: 48,
    assetShownKey: "",
    assetShownCount: 0,
    logOnlyProblems: false,
    lastError: null,
  };

  /* ---------------------------------------------------------------- accent */

  // Single source of truth for the user-selectable accent. The CSS keeps the
  // same defaults as a fallback, but every rule reads the tokens written here.
  const ACCENT_KEY = "nodus.accent";
  const ACCENT_DEFAULT = "#8e7cff";
  const ACCENT_PANEL_RGB = [14, 19, 22];          // --panel
  const ACCENT_PRESETS = [
    { id: "violet", name: "冷紫", hex: "#8e7cff" },
    { id: "indigo", name: "靛蓝", hex: "#6e8bff" },
    { id: "teal",   name: "青瓷", hex: "#3fc7b0" },
    { id: "amber",  name: "琥珀", hex: "#f0b45d" },
    { id: "rose",   name: "绯红", hex: "#ff6b8a" },
    { id: "moss",   name: "苔绿", hex: "#a6cf6a" },
  ];

  function hexToRgb(hex) {
    const h = normalizeHex(hex);
    if (!h) return null;
    return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
  }

  function rgbToHex(rgb) {
    return "#" + rgb.map((v) => Math.max(0, Math.min(255, Math.round(v)))
      .toString(16).padStart(2, "0")).join("");
  }

  function normalizeHex(input) {
    let s = String(input || "").trim().replace(/^#/, "");
    if (/^[0-9a-fA-F]{3}$/.test(s)) s = s.split("").map((c) => c + c).join("");
    if (!/^[0-9a-fA-F]{6}$/.test(s)) return "";
    return "#" + s.toLowerCase();
  }

  function mixRgb(a, b, t) {
    return a.map((v, i) => Math.round(v * (1 - t) + b[i] * t));
  }

  function relLuminance(rgb) {
    const c = rgb.map((v) => {
      const x = v / 255;
      return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  }

  function contrastRatio(a, b) {
    const la = relLuminance(a);
    const lb = relLuminance(b);
    return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
  }

  // Keep the accent readable on the dark canvas: if a user picks a very dark
  // hue, walk it toward white until it clears 3:1 against --panel.
  function accentTheme(input) {
    let rgb = hexToRgb(input) || hexToRgb(ACCENT_DEFAULT);
    for (let i = 0; i < 24 && contrastRatio(rgb, ACCENT_PANEL_RGB) < 3.0; i++) {
      rgb = mixRgb(rgb, [255, 255, 255], 0.07);
    }
    const darkInk = [11, 10, 20];
    const lightInk = [244, 242, 255];
    const ink = contrastRatio(rgb, darkInk) >= contrastRatio(rgb, lightInk) ? darkInk : lightInk;
    return {
      accent: rgbToHex(rgb),
      rgb: rgb,
      tint: rgbToHex(mixRgb(rgb, [255, 255, 255], 0.34)),
      hover: rgbToHex(mixRgb(rgb, [255, 255, 255], 0.16)),
      active: rgbToHex(mixRgb(rgb, [0, 0, 0], 0.18)),
      ink: rgbToHex(ink),
      contrast: contrastRatio(rgb, ACCENT_PANEL_RGB),
    };
  }

  function applyAccent(input, persist) {
    const theme = accentTheme(input);
    const root = document.documentElement;
    root.style.setProperty("--accent", theme.accent);
    root.style.setProperty("--accent-rgb", theme.rgb.join(", "));
    root.style.setProperty("--accent-2", theme.tint);
    root.style.setProperty("--accent-hover", theme.hover);
    root.style.setProperty("--accent-active", theme.active);
    root.style.setProperty("--accent-ink", theme.ink);
    COLORS[0] = theme.accent;
    app.accent = theme;
    if (persist) {
      try { localStorage.setItem(ACCENT_KEY, theme.accent); } catch (e) { /* private mode */ }
    }
    syncAccentPanel();
    if (app.page === "train") drawChart();
    return theme;
  }

  function initAccent() {
    let saved = "";
    try { saved = localStorage.getItem(ACCENT_KEY) || ""; } catch (e) { saved = ""; }
    applyAccent(normalizeHex(saved) || ACCENT_DEFAULT, false);
  }

  function accentSwatch(p) {
    const btn = h("button", { type: "button", class: "swatch", dataset: { hex: p.hex }, title: p.hex.toUpperCase() },
      h("i"), h("span", { text: p.name }));
    btn.style.setProperty("--swatch", p.hex);
    return btn;
  }

  function syncAccentPanel() {
    const theme = app.accent || accentTheme(ACCENT_DEFAULT);
    const box = $("#accentSwatches");
    if (!box) return;
    if (!box.children.length) {
      box.replaceChildren(...ACCENT_PRESETS.map(accentSwatch));
    }
    $$(".swatch", box).forEach((b) => b.classList.toggle("on", normalizeHex(b.dataset.hex) === theme.accent));
    const picker = $("#accentPicker");
    if (picker && picker.value.toLowerCase() !== theme.accent) picker.value = theme.accent;
    const hex = $("#accentHex");
    if (hex && document.activeElement !== hex) hex.value = theme.accent.toUpperCase();
    const label = $("#accentHexLabel");
    if (label) label.textContent = theme.accent.toUpperCase();
    const pill = $("#accentContrast");
    if (pill) {
      const ok = theme.contrast >= 3.0;
      pill.textContent = "CONTRAST " + theme.contrast.toFixed(1) + ":1";
      pill.className = "pill " + (ok ? "ok" : "bad");
      pill.title = "主色在深色面板上的对比度（≥3:1 可读）";
    }
    const hint = $("#accentCfgHint");
    if (hint) {
      const themeCfg = (app.settings && app.settings.theme) || {};
      hint.textContent = themeCfg.accent
        ? "cfg.yaml · gui.theme_accent: " + themeCfg.accent + "（只读，不覆盖当前主色）"
        : "";
    }
  }

  function openAppearance() {
    go("settings");
    setTimeout(() => {
      const panel = $("#appearancePanel");
      if (!panel) return;
      panel.scrollIntoView({ behavior: "smooth", block: "center" });
      const first = $(".swatch", panel);
      if (first) first.focus({ preventScroll: true });
    }, 140);
  }

  const COLORS = [ACCENT_DEFAULT, "#5fcad6", "#b6a6ff", "#ff9b5c", "#9be08d", "#ff6fae", "#7db7ff", "#e4d27a"];

  // 生成预设：只改可预期、与内存自适应兼容的开关，避免把 8K 配置一键写死。
  const GEN_PRESETS = [
    { id: "draft", name: "快速预览", hint: "最高 1080p · 12fps",
      patch: { "gen.max_tier": "1080p", "gen.fps": 12, "gen.crf": 28,
               "gen.codec": "h264", "gen.use_interp": false, "gen.interp_ratio": 1 } },
    { id: "standard", name: "标准", hint: "最高 2K · 24fps · 插帧",
      patch: { "gen.max_tier": "2K", "gen.fps": 24, "gen.crf": 20,
               "gen.codec": "h264", "gen.use_interp": true, "gen.interp_ratio": 2 } },
    { id: "quality", name: "高质量", hint: "最高 8K · 30fps",
      patch: { "gen.max_tier": "8K", "gen.fps": 30, "gen.crf": 16,
               "gen.codec": "h264", "gen.use_interp": true, "gen.interp_ratio": 2 } },
  ];
  const GEN_STEPS = ["剧本", "资产", "世界", "渲染", "音频", "封装"];
  const GEN_BOUNDS = [0.06, 0.24, 0.34, 0.9, 0.97, 1.01];
  const PRESET_KEYS = Object.keys(GEN_PRESETS[0].patch);

  /* ---------------------------------------------------------------- toasts/modal */

  function toast(title, body, kind, ms, onDetail) {
    const root = $("#toasts");
    const action = onDetail ? h("button", {
      class: "toast-act", type: "button", text: "查看详情",
      onclick: (ev) => { ev.stopPropagation(); onDetail(); },
    }) : null;
    const el = h("div", { class: "toast " + (kind || "") },
      h("b", { text: title }), body ? h("p", { text: body }) : null, action);
    root.appendChild(el);
    const life = ms || (kind === "error" ? 7000 : 4200);
    const close = () => {
      el.classList.add("out");
      setTimeout(() => el.remove(), 220);
    };
    el.addEventListener("click", close);
    setTimeout(close, life);
  }

  function openModal(opts) {
    const root = $("#modalRoot");
    const close = () => {
      const idx = app.modalStack.indexOf(handle);
      if (idx >= 0) app.modalStack.splice(idx, 1);
      backdrop.remove();
      if (!app.modalStack.length) document.body.classList.remove("modal-open");
    };
    const body = h("div", { class: "modal-body" });
    if (opts.body) body.appendChild(opts.body);

    const head = h("div", { class: "modal-head" },
      h("div", null,
        h("span", { class: "kicker", text: opts.kicker || "NODUS" }),
        h("h3", { text: opts.title || "" })),
      h("button", { class: "modal-close", type: "button", "aria-label": "关闭", text: "×", onclick: close }));

    const actions = h("div", { class: "modal-actions" });
    (opts.actions || []).forEach((a) => {
      if (!a) return;
      const btn = h("button", {
        class: "btn " + (a.kind || ""),
        type: "button",
        text: a.label,
        onclick: async () => {
          try {
            const keep = a.onClick ? await a.onClick() : undefined;
            if (a.close !== false && keep !== false) close();
          } catch (err) { handleError(err); }
        },
      });
      actions.appendChild(btn);
    });
    if (!actions.children.length) actions.remove();

    const modal = h("div", { class: "modal" + (opts.wide ? " wide" : "") + (opts.small ? " small" : "") },
      head, body, actions.children.length ? actions : null);
    const backdrop = h("div", { class: "modal-backdrop", role: "dialog", "aria-modal": "true" },
      modal);
    backdrop.addEventListener("mousedown", (ev) => { if (ev.target === backdrop) close(); });
    root.appendChild(backdrop);
    document.body.classList.add("modal-open");
    const handle = { close, body, modal, actions };
    app.modalStack.push(handle);
    const focusable = modal.querySelector("textarea, input, button.modal-close");
    if (focusable) setTimeout(() => { try { focusable.focus(); } catch (e) { /* ignore */ } }, 40);
    return handle;
  }

  function confirmRisk(data) {
    return new Promise((resolve) => {
      const mem = data.memory || {};
      const budget = data.budget || {};
      const body = h("div", null,
        h("div", { class: "big-num", text: "!" }),
        h("p", { text: data.title || "当前资源紧张，仍要继续吗？" }),
        h("ul", null, (data.reasons || []).map((r) => h("li", { text: r }))),
        h("p", { class: "hint" },
          "内存：可用 " + fmtBytes(mem.available) + " / 总 " + fmtBytes(mem.total) +
          (budget.level ? " · 压力等级 " + budget.level : "")));
      const m = openModal({
        kicker: "MEMORY GOVERNOR",
        title: data.title || "需要确认",
        body,
        small: true,
        actions: [
          { label: "取消", kind: "ghost", onClick: () => { resolve(false); } },
          { label: "仍然继续", kind: "danger", onClick: () => { resolve(true); } },
        ],
      });
      const oldClose = m.close;
      m.close = () => { oldClose(); resolve(false); };
    });
  }

  /* ---------------------------------------------------------------- logs */

  function sourceClass(src) {
    if (src === "train" || src === "gen" || src === "crawl") return src;
    return "";
  }

  function logMatches(item) {
    const src = item.source || "system";
    if (app.logFilter === "train" && src !== "train") return false;
    if (app.logFilter === "gen" && src !== "gen") return false;
    if (app.logFilter === "crawl" && src !== "crawl") return false;
    if (app.logFilter === "system" && ["train", "gen", "crawl"].includes(src)) return false;
    if (app.logOnlyProblems && !["error", "warn"].includes(item.level || "")) return false;
    if (app.logSearch) {
      const q = app.logSearch.toLowerCase();
      if (!(String(item.text || "") + " " + src).toLowerCase().includes(q)) return false;
    }
    return true;
  }

  function updateLogMeta() {
    const box = $("#logConsole");
    const count = $("#logCount");
    const shown = box ? box.children.length : 0;
    if (count) count.textContent = shown + " / " + app.logs.length + " 行";
    const problems = $("#logProblems");
    if (problems) {
      let err = 0, warn = 0;
      for (const it of app.logs) {
        if (it.level === "error") err++;
        else if (it.level === "warn") warn++;
      }
      problems.textContent = "错误 " + err + " · 警告 " + warn;
      problems.className = err ? "log-problem hot" : "log-problem";
    }
    const tabs = $("#logFilters");
    if (tabs) {
      const srcs = { all: app.logs.length, train: 0, gen: 0, crawl: 0, system: 0 };
      for (const it of app.logs) {
        const s = it.source || "system";
        const key = ["train", "gen", "crawl"].includes(s) ? s : "system";
        srcs[key]++;
      }
      $$("#logFilters button").forEach((b) => {
        const label = b.dataset.label || b.textContent;
        const n = srcs[b.dataset.filter] || 0;
        const sig = label + ":" + n;
        if (b.dataset.sig === sig) return;
        b.dataset.sig = sig;
        b.replaceChildren(h("span", { text: label }), h("i", { class: "tab-n", text: String(n) }));
      });
    }
  }

  function logLine(item) {
    const cls = "line " + (item.level || "") + " " + sourceClass(item.source);
    return h("div", { class: cls },
      h("time", { text: fmtTime(item.ts) }),
      h("span", { class: "src", text: item.source || "sys" }),
      h("span", { class: "msg", text: item.text || "" }));
  }

  function appendConsole(items) {
    const box = $("#logConsole");
    if (!box) return;
    const follow = $("#logFollow") && $("#logFollow").checked;
    const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
    const frag = document.createDocumentFragment();
    for (const item of items) {
      if (logMatches(item)) frag.appendChild(logLine(item));
    }
    if (frag.childNodes.length) {
      box.appendChild(frag);
      while (box.children.length > 3000) box.removeChild(box.firstChild);
    }
    if (follow && nearBottom) box.scrollTop = box.scrollHeight;
    updateLogMeta();
  }

  function rebuildConsole() {
    const box = $("#logConsole");
    if (!box) return;
    box.replaceChildren();
    const frag = document.createDocumentFragment();
    const slice = app.logs.slice(-1800);
    for (const item of slice) if (logMatches(item)) frag.appendChild(logLine(item));
    box.appendChild(frag);
    box.scrollTop = box.scrollHeight;
    updateLogMeta();
  }

  function ingestLogs(items) {
    if (!Array.isArray(items)) return;
    const fresh = [];
    for (const item of items) {
      if (!item || typeof item.seq !== "number" || item.seq <= app.logSeq) continue;
      app.logSeq = item.seq;
      app.logs.push(item);
      fresh.push(item);
    }
    if (!fresh.length) return;
    if (app.logs.length > 3000) app.logs.splice(0, app.logs.length - 3000);
    appendConsole(fresh);
    scheduleRender();
  }

  function miniLog(container, sources, limit) {
    if (!container) return;
    const items = app.logs.filter((it) => sources.includes(it.source || "system")).slice(-(limit || 60));
    const sig = items.length + ":" + (items.length ? items[items.length - 1].seq : 0);
    if (container.dataset.sig === sig) return;
    container.dataset.sig = sig;
    const nearBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 50;
    if (!items.length) {
      if (!container.dataset.empty) {
        container.replaceChildren(h("div", { class: "empty small", text: "等待进程信号…" }));
        container.dataset.empty = "1";
      }
      return;
    }
    delete container.dataset.empty;
    const frag = document.createDocumentFragment();
    for (const it of items) {
      const text = String(it.text || "");
      frag.appendChild(h("div", { class: "line " + (it.level || "") },
        h("time", { text: fmtTime(it.ts) }),
        h("span", { class: "msg", text: text.length > 600 ? text.slice(0, 600) + " …" : text })));
    }
    container.replaceChildren(frag);
    if (nearBottom !== false) container.scrollTop = container.scrollHeight;
  }

  /* ---------------------------------------------------------------- state */

  function applyState(next) {
    if (!next || !next.ok) return;
    app.state = next;
    app.sseOpen = true;
    if (!app.stagesTouched) {
      app.selectedStages = new Set(next.cfg.review_stages || []);
    }
    if (!app.genProjectTouched) {
      const proj = next.gen.project || "";
      if (proj) $("#genProject").value = proj;
    }
    if (!app.styleTouched) {
      const style = next.cfg.style || "";
      if (style && $("#genStyle").value !== style) {
        const opt = Array.from($("#genStyle").options).find((o) => o.value === style);
        if (opt) $("#genStyle").value = style;
      }
    }
    if (app.page === "train" && next.loss_seq !== app.lossFetchedSeq) {
      clearTimeout(app.lossTimer);
      app.lossTimer = setTimeout(loadLoss, 700);
    }
    scheduleRender();
  }

  function scheduleRender() {
    if (app.renderQueued) return;
    app.renderQueued = true;
    requestAnimationFrame(() => {
      app.renderQueued = false;
      render();
    });
    // 后台/被遮挡的标签页里 rAF 会被暂停；给探针和最小化窗口留一条
    // 定时器兜底路径（前台时 rAF 已把队列清空，这里什么也不做）。
    clearTimeout(app.renderTimer);
    app.renderTimer = setTimeout(() => {
      if (!app.renderQueued) return;
      app.renderQueued = false;
      render();
    }, 300);
  }

  function render() {
    const st = app.state;
    if (!st) return;
    renderShell(st);
    renderAssetProjects(st);
    renderOverview(st);
    renderGenerate(st);
    renderTrain(st);
    renderCrawl(st);
    renderReview(st);
    renderSettingsService(st);
  }

  /* ---------------------------------------------------------------- shell */

  function memorySnapshot(st) {
    const mem = st.memory || {};
    const total = Number(mem.total) || 0;
    const avail = Number(mem.available) || 0;
    const pct = total > 0 ? Math.max(0, Math.min(100, (1 - avail / total) * 100)) : 0;
    return { mem, total, avail, pct };
  }

  function activeLabels(st) {
    const out = [];
    if (st.procs.train.alive) out.push("训练");
    if (st.procs.gen.alive) out.push(st.gen.paused ? "生成·暂停" : "生成");
    if (st.procs.crawl.alive) out.push("爬取");
    return out;
  }

  function renderShell(st) {
    const { mem, total, avail, pct } = memorySnapshot(st);
    const pctText = Math.round(pct) + "%";
    $("#sideMem").textContent = fmtBytes(avail);
    $("#sideMemBar").style.width = pct + "%";
    $("#topMemBar").style.width = pct + "%";
    $("#topMemText").textContent = fmtBytes(avail) + " / " + fmtBytes(total);
    const labels = activeLabels(st);
    $("#sideState").textContent = labels.length ? labels.join(" · ") : "待机";
    $("#sideUptime").textContent = fmtUptime((Date.now() / 1000) - (st.started || 0));
    $("#sideDot").className = "status-dot" + (labels.length ? " busy" : "");
    $("#footDot").className = "status-dot" + (app.sseOpen ? "" : " off");
    $("#footConn").textContent = app.sseOpen ? "本地服务在线" : "正在重连";
    $("#footUrl").textContent = st.url || location.origin;
    const sideCheck = $("#sideCheck");
    if (sideCheck) sideCheck.disabled = !!(st.check && st.check.running);

    const corePct = $("#corePct");
    if (corePct) corePct.textContent = String(Math.round(pct)).padStart(2, "0");
    const tag = $("#coreTag");
    if (tag) {
      tag.textContent = labels.length ? labels[0].toUpperCase() : "STANDBY";
      tag.style.color = labels.length ? "var(--accent)" : "";
    }
    const coreMem = $("#coreMem");
    if (coreMem) coreMem.textContent = fmtBytes(avail);
    const coreSse = $("#coreSse");
    if (coreSse) coreSse.textContent = app.sseOpen ? "LIVE" : "OFF";

    const liveDot = $("#liveDot");
    const liveText = $("#liveText");
    if (liveDot) liveDot.className = "live-dot" + (app.sseOpen ? "" : " off");
    if (liveText) liveText.textContent = app.sseOpen ? "实时连接" : "重连中";
  }

  /* ---------------------------------------------------------------- overview */

  function renderOverview(st) {
    const { mem, total, avail, pct } = memorySnapshot(st);
    $("#kpiMem").textContent = fmtBytes(avail);
    $("#kpiMemSub").textContent = "总内存 " + fmtBytes(total);
    $("#kpiMemBar").style.width = pct + "%";
    const jobs = ["train", "gen", "crawl"].filter((k) => st.procs[k] && st.procs[k].alive).length;
    $("#kpiJobs").textContent = String(jobs);
    $("#kpiJobsSub").textContent = "训练 " + (st.procs.train.alive ? "1" : "0") +
      " · 生成 " + (st.procs.gen.alive ? "1" : "0") +
      " · 爬取 " + (st.procs.crawl.alive ? "1" : "0");
    const dots = $("#kpiJobDots");
    if (dots && dots.children.length !== 3) {
      dots.replaceChildren(h("i"), h("i"), h("i"));
    }
    if (dots) {
      dots.children[0].className = st.procs.train.alive ? "on" : "";
      dots.children[1].className = st.procs.gen.alive ? "gen" : "";
      dots.children[2].className = st.procs.crawl.alive ? "crawl" : "";
    }
    $("#kpiProjects").textContent = String(st.project_count || 0);
    $("#kpiProjectsSub").textContent = "本地项目 · " + (st.projects.length ? "最近 " + st.projects[0].name : "空");
    const movie = st.gen.movie || "";
    const movieProject = st.projects.find((p) => p.movie === movie);
    $("#kpiFilm").textContent = movie ? (movieProject ? movieProject.name : basename(movie)) : "--";
    $("#kpiFilm").title = movie || "";
    const movieSize = movieProject ? movieProject.movie_size : 0;
    $("#kpiFilmSub").textContent = movie ? (fmtBytes(movieSize) + " · " + (movieProject ? movieProject.ago : "")) : "尚未生成";
    $("#kpiFilmBar").style.width = movie ? "100%" : "0";

    const memBig = $("#memBig");
    if (memBig) {
      memBig.textContent = String(Math.round(pct)) + "%";
      $("#memBigSub").textContent = "已用 · 可用 " + fmtBytes(avail);
      $("#memSeg").style.width = pct + "%";
      $("#memAvail").textContent = fmtBytes(avail);
      $("#memRss").textContent = fmtBytes(mem.process_rss);
      $("#memLevel").textContent = (mem.budget && mem.budget.level) || "--";
      $("#memPlan").textContent = mem.plan || "内存读数不可用";
    }

    const list = $("#projectList");
    if (list) {
      const sig = st.projects.map((p) =>
        [p.name, p.mtime, p.movie_size, p.assets, !!p.current, p.script_preview].join(":")).join("|")
        + "#" + Math.floor(Date.now() / 60000);
      if (list.dataset.sig !== sig) {
        list.dataset.sig = sig;
        if (!st.projects.length) {
          list.replaceChildren(h("div", { class: "empty", text: "还没有项目。先写一段剧本，生成第一部片子。" }));
        } else {
          const frag = document.createDocumentFragment();
          for (const p of st.projects) frag.appendChild(projectRow(p));
          list.replaceChildren(frag);
        }
      }
    }
    miniLog($("#overviewLog"), ["train", "gen", "crawl", "review", "proc", "cfg", "web", "mem", "system"], 7);

    const check = st.check || {};
    const report = $("#checkReport");
    if (report) {
      report.textContent = check.running ? "自检运行中…" : (check.error || check.report || "尚未运行自检。");
    }
    const stamp = $("#checkStamp");
    if (stamp) {
      if (check.running) stamp.textContent = "运行中…";
      else if (check.ts) stamp.textContent = fmtTime(check.ts) + (check.ok ? " · 通过" : " · 有问题");
      else stamp.textContent = "";
    }
    const btn = $("#runCheck");
    if (btn) { btn.disabled = !!check.running; btn.textContent = check.running ? "自检中…" : "运行自检"; }
  }

  function projectRow(p, onOpen) {
    const open = onOpen || (() => openProject(p.name));
    const thumb = h("div", { class: "project-thumb" },
      p.thumb ? h("img", { src: p.thumb, alt: "", loading: "lazy", onerror: function () { this.remove(); } })
              : h("span", { class: "noimg", text: "NO FILM" }));
    const meta = h("div", { class: "project-meta" },
      h("b", { text: p.movie ? fmtBytes(p.movie_size) : p.assets + " 项资产" }),
      h("span", { text: p.ago || "" }),
      p.current ? h("i", { class: "project-current", text: "当前" }) : null,
      h("span", { class: "project-arrow", text: " ›" }));
    return h("div", {
      class: "project-row",
      tabindex: "0",
      role: "button",
      title: p.path,
      onclick: open,
      onkeydown: (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(); } },
    },
      thumb,
      h("div", { class: "project-info" },
        h("b", { text: p.name }),
        h("p", { text: p.script_preview || (p.movie ? "已产出成片" : "无剧本预览") })),
      meta);
  }

  /* ---------------------------------------------------------------- generate */

  function stageChips(container, vertical) {
    if (!container) return;
    const st = app.state;
    const stages = (st && st.review && st.review.stages) || [];
    const key = vertical + "|" + Array.from(app.selectedStages).sort().join(",") +
      "|" + stages.map((s) => s.key + "=" + s.label).join(",");
    if (container.dataset.key === key) return;
    container.dataset.key = key;
    const frag = document.createDocumentFragment();
    for (const s of stages) {
      const on = app.selectedStages.has(s.key);
      frag.appendChild(h("button", {
        class: "chip" + (on ? " on" : ""),
        type: "button",
        title: s.label,
        text: shortLabel(s.label) + (vertical ? "" : " "),
        onclick: () => {
          if (app.selectedStages.has(s.key)) app.selectedStages.delete(s.key);
          else app.selectedStages.add(s.key);
          app.stagesTouched = true;
          scheduleRender();
        },
      }));
    }
    container.replaceChildren(frag);
  }

  /* ---- 生成预设 */

  function presetMatches(patch) {
    const v = app.genSettings;
    if (!v) return false;
    return Object.keys(patch).every((k) => {
      const want = patch[k], got = v[k];
      if (typeof want === "boolean") return !!got === want;
      if (typeof want === "number") return Number(got) === want;
      return String(got) === String(want);
    });
  }

  function currentPreset() {
    return GEN_PRESETS.find((p) => presetMatches(p.patch)) || null;
  }

  function currentParamChips() {
    const v = app.genSettings;
    if (!v) return [];
    const out = [];
    const res = v["gen.resolution"];
    if (v["gen.adaptive_resolution"] !== false) out.push("自适应 · 最高 " + (v["gen.max_tier"] || "?"));
    else out.push("固定 " + (Array.isArray(res) ? res.join("×") : "?"));
    out.push((v["gen.fps"] || "?") + " fps");
    out.push("CRF " + (v["gen.crf"] == null ? "?" : v["gen.crf"]));
    out.push(String(v["gen.codec"] || "?").toUpperCase());
    out.push("插帧 " + (v["gen.use_interp"] ? (v["gen.interp_ratio"] || 2) + "×" : "关"));
    out.push("长片 " + (v["gen.long_mode"] ? (v["gen.segment_minutes"] || "?") + " 分钟/段" : "关"));
    out.push("审阅 " + app.selectedStages.size + " 环节");
    return out;
  }

  async function loadGenSettings(force) {
    if (!force && app.genSettings && Date.now() - app.genSettingsAt < 20000) return;
    try {
      const data = await apiGet("/api/settings");
      app.genSettings = data.values || {};
      app.genSettingsAt = Date.now();
      renderPresets();
      if (app.state) renderGenRun(app.state);
    } catch (err) {
      const now = $("#genPresetNow");
      if (now) now.textContent = "参数读取失败：" + err.message;
    }
  }

  function renderPresets() {
    const box = $("#genPresets");
    const now = $("#genPresetNow");
    const params = $("#genParams");
    if (!box) return;
    if (!app.genSettings) {
      if (now) now.textContent = "读取当前参数…";
      return;
    }
    const running = !!(app.state && app.state.procs.gen.alive);
    const cur = currentPreset();
    if (now) {
      now.textContent = running ? "运行中的任务使用启动时参数" :
        (cur ? "当前：" + cur.name : "当前：自定义参数");
    }
    const sig = GEN_PRESETS.map((p) => p.id).join("|") + "#" + (cur ? cur.id : "-") + "#" + running;
    if (box.dataset.sig !== sig) {
      box.dataset.sig = sig;
      box.replaceChildren(...GEN_PRESETS.map((p) => {
        const on = cur && cur.id === p.id;
        return h("button", {
          class: "preset-chip" + (on ? " on" : ""),
          type: "button",
          title: running ? "当前生成不会被中途改档；结束或停止后可切换" : p.hint,
          disabled: running,
          onclick: () => applyPreset(p),
        }, h("b", { text: p.name }), h("small", { text: p.hint }));
      }));
    }
    if (params) {
      const chips = currentParamChips();
      const psig = chips.join("|");
      if (params.dataset.sig !== psig) {
        params.dataset.sig = psig;
        params.replaceChildren(...chips.map((c) => h("span", { class: "chip readonly", text: c })));
      }
    }
    const hint = $("#genPresetHint");
    if (hint) {
      hint.textContent = running
        ? "生成进行中：预设已锁定，避免误以为会立刻换档。停止或完成后再切换。"
        : "预设写入 cfg.yaml，下一次生成生效；可随时在「设置」里微调单项。";
    }
  }

  async function applyPreset(preset) {
    if (!app.genSettings) return;
    if (app.state && app.state.procs.gen.alive) {
      toast("生成进行中", "当前任务使用启动时参数；停止或完成后再切换预设", "info", 4000);
      return;
    }
    const labels = {
      "gen.max_tier": "最高档位", "gen.fps": "帧率", "gen.crf": "编码 CRF",
      "gen.codec": "编码器", "gen.use_interp": "插帧", "gen.interp_ratio": "插帧倍率",
    };
    const rows = Object.keys(preset.patch).map((k) => {
      const from = app.genSettings[k], to = preset.patch[k];
      const fmt = (x) => (typeof x === "boolean" ? (x ? "开" : "关") : String(x));
      return h("li", { text: (labels[k] || k) + "： " + fmt(from) + " → " + fmt(to) });
    });
    const ok = await new Promise((resolve) => {
      const m = openModal({
        kicker: "GENERATION PRESET",
        title: "应用预设 · " + preset.name,
        body: h("div", null,
          h("p", { text: preset.hint + "。这会写入 cfg.yaml。" }),
          h("ul", null, rows),
          h("p", { class: "hint", text: "已勾选的审阅门禁不受影响；正在运行的任务不受影响。" })),
        small: true,
        actions: [
          { label: "取消", kind: "ghost", onClick: () => resolve(false) },
          { label: "应用并保存", kind: "primary", onClick: () => resolve(true) },
        ],
      });
      const old = m.close; m.close = () => { old(); resolve(false); };
    });
    if (!ok) return;
    try {
      const data = await apiPost("/api/settings", { patch: preset.patch });
      app.genSettings = data.values || app.genSettings;
      app.genSettingsAt = Date.now();
      app.settings = null;
      renderPresets();
      toast("已应用预设 · " + preset.name, "下一次生成生效", "ok");
      if (app.state) {
        app.state.cfg.style = data.values["gen.style"] || app.state.cfg.style;
        app.state.cfg.fps = data.values["gen.fps"];
        app.state.cfg.resolution = data.values["gen.resolution"];
        app.state.cfg.max_tier = data.values["gen.max_tier"];
      }
    } catch (err) { handleError(err); }
  }

  /* ---- 生成运行状态 / 横幅 */

  function genStageIndex(progress) {
    for (let i = 0; i < GEN_BOUNDS.length; i++) {
      if (progress < GEN_BOUNDS[i]) return Math.min(i, GEN_STEPS.length - 1);
    }
    return GEN_STEPS.length - 1;
  }

  function recentLogs(sources, level, since) {
    const out = app.logs.filter((it) => {
      if (sources && !sources.includes(it.source || "system")) return false;
      if (level && it.level !== level) return false;
      if (since && Number(it.ts) < since) return false;
      return true;
    });
    return out.slice(-40);
  }

  function showRunError(kind) {
    const st = app.state;
    if (!st) return;
    const proc = st.procs[kind];
    const started = Number(kind === "gen" ? (st.gen.meta || {}).started : proc.started) || 0;
    const lines = recentLogs(null, null, started).filter((it) =>
      it.level === "error" || it.level === "warn" || /Traceback|Error|失败|异常/.test(it.text || ""));
    const text = lines.length
      ? lines.map((it) => "[" + fmtTime(it.ts) + "] [" + (it.source || "sys") + "] " + it.text).join("\n")
      : "没有捕获到错误/警告日志。请到「日志」页查看完整输出。";
    const body = h("div", null,
      h("p", { class: "hint" },
        (kind === "gen" ? "生成" : "训练") + "进程退出码 " + (proc.exit == null ? "--" : proc.exit) +
        (proc.exit_ts ? " · " + fmtTime(proc.exit_ts) : "")),
      h("pre", { class: "report small", text: text }));
    openModal({
      kicker: "PROCESS / ERROR",
      title: "最近错误与警告",
      wide: true,
      body,
      actions: [
        { label: "复制", close: false, onClick: () => {
            try { navigator.clipboard.writeText(text); toast("已复制", "", "ok", 2000); }
            catch (e) { toast("复制失败", "请手动选中文本", "error", 2600); }
          } },
        { label: "打开日志页", kind: "primary", onClick: () => go("logs") },
        { label: "关闭", kind: "ghost" },
      ],
    });
  }

  function actionBanner(tone, title, desc, actions) {
    return h("div", { class: "banner " + (tone || "") },
      h("div", { class: "banner-main" },
        h("b", { text: title }),
        desc ? h("p", { text: desc }) : null),
      h("div", { class: "banner-actions" }, ...(actions || [])));
  }

  function miniAction(label, fn, kind) {
    return h("button", { class: "mini-btn" + (kind ? " " + kind : ""), type: "button", text: label, onclick: fn });
  }

  function renderGenBanners(st) {
    const box = $("#genBanners");
    if (!box) return;
    const gen = st.gen;
    const proc = st.procs.gen;
    const running = proc.alive;
    const started = Number((gen.meta || {}).started) || 0;
    const exitTs = Number(proc.exit_ts) || 0;
    const recentExit = proc.exit != null && (!started || exitTs >= started) &&
      (!exitTs || Date.now() / 1000 - exitTs < 86400);
    const lastProblem = app.logs.filter((it) => it.level === "error" &&
      (!started || Number(it.ts) >= started)).slice(-1)[0];
    const lastAny = app.logs.slice(-20);
    const userStopped = lastAny.some((it) => /\[gen\].*(停止|暂停|退出|取消)/.test(it.text || ""));
    const pending = st.review && st.review.pending;

    const key = [
      running ? 1 : 0, !!gen.paused, proc.exit, exitTs, started,
      pending ? (pending.request_id || "") : "", lastProblem ? lastProblem.seq : 0,
      userStopped ? 1 : 0,
    ].join("|");
    if (app.genBannerKey === key) return;
    app.genBannerKey = key;

    const nodes = [];
    if (running && gen.paused) {
      nodes.push(actionBanner("hot", "暂停请求已发送", "生成会在下一个安全点保存检查点后退出；当前帧仍会跑完。",
        [miniAction("查看进度", () => go("generate"))]));
    } else if (running && pending) {
      const label = st.review.stage_label || pending.stage || "审阅环节";
      nodes.push(actionBanner("review", "审阅门禁暂停中 · " + label,
        "第 " + (pending.round || 1) + " 轮等待你的裁决；通过后生成继续。",
        [miniAction("去审阅", () => go("review"), "primary")]));
    } else if (!running && gen.paused) {
      nodes.push(actionBanner("hot", "已在安全点暂停",
        "检查点已保存。可以继续生成，或先修改剧本/参数后再恢复。",
        [miniAction("继续生成", resumeGeneration, "primary"),
         miniAction("打开项目目录", () => {
           const p = ($("#genProject").value || "").trim() || (gen.project || "");
           if (p) openTarget("project:" + p);
         })]));
    } else if (!running && recentExit && proc.exit !== 0) {
      const desc = (lastProblem ? lastProblem.text.slice(0, 220) : "没有捕获到错误日志，打开日志页查看完整输出。");
      nodes.push(actionBanner(userStopped ? "" : "error",
        userStopped ? "上次生成已停止（exit " + proc.exit + "）" : "上次生成异常退出（exit " + proc.exit + "）",
        desc,
        [miniAction("查看错误", () => showRunError("gen")),
         miniAction("从检查点恢复", resumeGeneration, "primary"),
         miniAction("打开日志", () => go("logs"))]));
    } else if (!running && recentExit && proc.exit === 0 && !gen.movie) {
      nodes.push(actionBanner("", "上次生成已结束，但没有产出成片",
        "检查日志里的 warning，或从检查点恢复继续。",
        [miniAction("查看日志", () => go("logs")), miniAction("从检查点恢复", resumeGeneration)]));
    } else if (pending) {
      const label = st.review.stage_label || pending.stage || "审阅环节";
      nodes.push(actionBanner("review", "等待审阅 · " + label,
        "第 " + (pending.round || 1) + " 轮。生成进程正在等你。",
        [miniAction("去审阅", () => go("review"), "primary")]));
    }

    if (!nodes.length) { box.hidden = true; box.replaceChildren(); return; }
    box.hidden = false;
    box.replaceChildren(...nodes);
  }

  function renderGenRun(st) {
    const gen = st.gen;
    const running = st.procs.gen.alive;
    const pausedFlag = !!gen.paused;
    const progress = Math.max(0, Math.min(1, Number(gen.progress) || 0));
    const started = Number((gen.meta || {}).started) || 0;
    const key = String((gen.meta || {}).project || "") + "|" + started;
    if (app.genRun.key !== key) {
      app.genRun = { key: key, lastPct: progress, lastTs: Date.now() / 1000, rate: 0 };
    }
    const now = Date.now() / 1000;
    if (running && started) {
      const dt = now - app.genRun.lastTs;
      if (dt >= 1 && progress > app.genRun.lastPct) {
        const inst = (progress - app.genRun.lastPct) / dt;
        app.genRun.rate = app.genRun.rate ? (app.genRun.rate * 0.7 + inst * 0.3) : inst;
      }
      if (progress > app.genRun.lastPct || dt >= 3) {
        app.genRun.lastPct = progress;
        app.genRun.lastTs = now;
      }
    }
    const elapsed = started ? Math.max(0, now - started) : 0;
    const v = app.genSettings || {};
    const ckpt = $("#genCkpt");
    if (ckpt) {
      ckpt.textContent = v["gen.long_mode"]
        ? (v["gen.segment_minutes"] || "?") + " 分钟/段 · " + (v["gen.checkpoint_interval"] || "?") + "s"
        : "长片关闭 · " + (v["gen.checkpoint_interval"] || "?") + "s";
    }
    const stage = $("#genStageNow");
    if (stage) {
      if (running && pausedFlag) stage.textContent = "暂停请求 · 等待安全点";
      else if (running) stage.textContent = progress <= 0.001
        ? "准备 · 加载模型"
        : GEN_STEPS[genStageIndex(progress)] + " · " + (genStageIndex(progress) + 1) + "/" + GEN_STEPS.length;
      else if (pausedFlag) stage.textContent = "安全点 · 已暂停";
      else if (gen.movie) stage.textContent = "已完成";
      else stage.textContent = "待机";
    }
    const elapsedEl = $("#genElapsed");
    if (elapsedEl) elapsedEl.textContent = started ? fmtDuration(elapsed) : "--";
    const etaEl = $("#genEta");
    if (etaEl) {
      if (running && !pausedFlag) {
        const rate = app.genRun.rate || (elapsed > 5 ? progress / elapsed : 0);
        if (progress >= 1) etaEl.textContent = "收尾中";
        else if (rate > 0.00001) etaEl.textContent = "约 " + fmtDuration((1 - progress) / rate);
        else etaEl.textContent = "估算中…";
      } else if (pausedFlag) etaEl.textContent = "已暂停";
      else etaEl.textContent = "—";
    }
  }

  function renderGenerate(st) {
    const gen = st.gen;
    const pill = $("#genStatePill");
    if (pill) {
      const running = st.procs.gen.alive;
      pill.textContent = running ? (gen.paused ? "暂停中" : "生成中") :
        (gen.paused ? "已暂停" : gen.movie ? "已有成片" : "待机");
      pill.className = "pill" + (running ? " hot" : gen.movie ? " ok" : gen.paused ? " hot" : "");
    }
    renderGenBanners(st);
    renderGenRun(st);
    renderPresets();
    if ($("#genStart")) $("#genStart").disabled = st.procs.gen.alive;
    if ($("#genPause")) $("#genPause").disabled = !st.procs.gen.alive;
    if ($("#genResume")) $("#genResume").disabled = st.procs.gen.alive;
    if ($("#genStop")) $("#genStop").disabled = !st.procs.gen.alive;

    const styleSel = $("#genStyle");
    if (styleSel && styleSel.options.length === 0) {
      for (const s of st.styles || []) styleSel.appendChild(h("option", { value: s, text: s }));
    }
    const datalist = $("#projectNames");
    if (datalist) {
      const names = (st.projects || []).map((p) => p.name);
      if (datalist.dataset.joined !== names.join("|")) {
        datalist.replaceChildren(...names.map((n) => h("option", { value: n })));
        datalist.dataset.joined = names.join("|");
      }
    }
    stageChips($("#genReviewChips"), false);

    const progress = Number(gen.progress) || 0;
    $("#genProgressBar").style.width = Math.round(progress * 100) + "%";
    $("#genProgressText").textContent = Math.round(progress * 100) + "%";

    const steps = GEN_STEPS;
    const bounds = GEN_BOUNDS;
    const pipe = $("#genPipeline");
    if (pipe) {
      if (pipe.children.length !== steps.length) {
        pipe.replaceChildren(...steps.map((s) => h("div", { class: "pipe-step", text: s })));
      }
      const doneAll = !st.procs.gen.alive && !!gen.movie;
      for (let i = 0; i < steps.length; i++) {
        const el = pipe.children[i];
        let cls = "pipe-step";
        if (doneAll || progress >= bounds[i]) cls += " done";
        else if (progress > (i === 0 ? 0 : bounds[i - 1])) cls += " on";
        if (st.procs.gen.alive && i === 0 && progress <= 0.06) cls += " on";
        el.className = cls;
      }
    }

    const movie = gen.movie || "";
    const player = $("#moviePlayer");
    const empty = $("#playerEmpty");
    const errBox = $("#playerError");
    if (player) {
      if (movie) {
        const src = fileUrl(movie);
        if (app.movieSrc !== src) {
          app.movieSrc = src;
          app.movieErrorSrc = "";
          player.src = src;
          player.load();
        }
        const unsupported = app.movieErrorSrc === src;
        if (empty) empty.hidden = true;
        if (errBox) errBox.hidden = !unsupported;
        player.hidden = unsupported;
      } else {
        if (app.movieSrc) { app.movieSrc = ""; player.removeAttribute("src"); player.load(); }
        if (empty) empty.hidden = false;
        if (errBox) errBox.hidden = true;
        player.hidden = true;
      }
    }
    const outMeta = $("#genOutputMeta");
    if (outMeta) {
      outMeta.textContent = st.procs.gen.alive ? "LIVE" : movie ? "READY" : "NO SIGNAL";
      outMeta.className = "pill" + (st.procs.gen.alive ? " hot" : movie ? " ok" : "");
    }
    const dl = $("#genMovieDownload");
    if (dl) dl.hidden = !movie;
    const genProj = (gen.meta && gen.meta.project) || gen.project || "";
    const owner = movie
      ? ((st.projects || []).find((p) => p.movie === movie) || {}).name ||
        basename(String(movie).replace(/[\\/]output[\\/].*$/, ""))
      : "";
    const outputTitle = $("#genOutputTitle");
    if (outputTitle) {
      if (movie) {
        outputTitle.textContent = genProj && owner === genProj
          ? owner + " · 成片预览"
          : "最新成片 · " + (owner || "未命名项目");
      } else {
        outputTitle.textContent = (genProj ? genProj + " · " : "") + "成片预览";
      }
    }

    const alerts = (st.cfg && st.cfg.warnings) || [];
    const alert = $("#genAlert");
    if (alert) {
      if (alerts.length) {
        alert.hidden = false;
        alert.className = "alert";
        alert.textContent = "配置提醒：" + alerts.join("；");
      } else if (st.procs.gen.alive && st.procs.train.alive) {
        alert.hidden = false;
        alert.className = "alert error";
        alert.textContent = "训练与生成同时运行：3GB 内存机器极可能卡死，建议只保留一个任务。";
      } else {
        alert.hidden = true;
      }
    }

    const assets = gen.assets || [];
    $("#genAssetCount").textContent = assets.length + " 项";
    const strip = $("#genAssets");
    if (strip) {
      const sig = assets.map((a) => a.kind + ":" + a.path).join("|");
      if (strip.dataset.sig !== sig) {
        strip.dataset.sig = sig;
        if (!assets.length) {
          strip.replaceChildren(h("div", { class: "empty small", text: "资产会在生成过程中出现。" }));
        } else {
          strip.replaceChildren(...assets.map((a) => assetMini(a)));
        }
      }
    }
    miniLog($("#genLog"), ["gen", "review", "proc"], 80);
    const resPlan = $("#genResPlan");
    if (resPlan) resPlan.textContent = gen.res_plan || "";
  }

  function assetMini(a) {
    let visual = null;
    if (a.kind === "image") {
      visual = h("img", { src: fileUrl(a.path), alt: "", loading: "lazy", onerror: function () { this.remove(); } });
    } else if (a.kind === "video") {
      visual = h("img", { src: thumbUrl(a.path), alt: "", loading: "lazy", onerror: function () { this.remove(); } });
    }
    return h("div", {
      class: "asset-mini",
      title: a.name + "\n" + a.path,
      onclick: () => previewAsset(a),
    },
      visual,
      visual ? null : h("div", { class: "ph" },
        h("b", { text: a.kind === "stl" ? "STL" : a.kind === "gauss" ? "GAUSS" : a.kind === "audio" ? "AUDIO" : "FILE" }),
        h("span", { text: a.name.length > 16 ? a.name.slice(0, 15) + "…" : a.name })),
      h("span", { class: "tag", text: a.kind.toUpperCase() }));
  }

  /* ---------------------------------------------------------------- train */

  function renderTrainBanner(st) {
    const box = $("#trainBanner");
    if (!box) return;
    const train = st.train || {};
    const proc = st.procs.train;
    const running = proc.alive;
    const started = Number(proc.started) || 0;
    const exitTs = Number(proc.exit_ts) || 0;
    const recentExit = proc.exit != null && (!started || exitTs >= started) &&
      (!exitTs || Date.now() / 1000 - exitTs < 86400);
    const problem = app.logs.filter((it) => it.level === "error" &&
      (!started || Number(it.ts) >= started)).slice(-1)[0];
    const key = [running, proc.stopping ? 1 : 0, proc.exit, exitTs, started,
      train.done ? 1 : 0, problem ? problem.seq : 0].join("|");
    if (app.trainBannerKey === key) return;
    app.trainBannerKey = key;

    const nodes = [];
    if (running && proc.stopping) {
      nodes.push(actionBanner("hot", "正在安全停止训练",
        "当前 step 结束后保存 checkpoint 再退出，已完成的进度不会丢。",
        [miniAction("查看日志", () => go("logs"))]));
    } else if (!running && recentExit && proc.exit !== 0) {
      nodes.push(actionBanner("error", "训练进程异常退出（exit " + proc.exit + "）",
        problem ? problem.text.slice(0, 220) : "没有捕获到错误日志，打开日志页查看完整输出。",
        [miniAction("查看错误", () => showRunError("train"), "primary"),
         miniAction("重新训练", startTraining),
         miniAction("打开日志", () => go("logs"))]));
    } else if (!running && train.done) {
      nodes.push(actionBanner("", "训练已完成",
        "全部阶段均已跑完，可以启动生成或先补一次自检。",
        [miniAction("去生成", () => go("generate"), "primary"),
         miniAction("运行自检", runCheck)]));
    } else if (!running && recentExit && proc.exit === 0) {
      nodes.push(actionBanner("", "上次训练已结束",
        "如果阶段没有全部完成，查看日志确认停止原因。",
        [miniAction("打开日志", () => go("logs"))]));
    }
    if (!nodes.length) { box.hidden = true; box.replaceChildren(); return; }
    box.hidden = false;
    box.replaceChildren(...nodes);
  }

  function renderTrain(st) {
    const train = st.train;
    renderTrainBanner(st);
    const pill = $("#trainStatePill");
    if (pill) {
      const running = st.procs.train.alive;
      pill.textContent = running ? "训练中" : train.done ? "已完成" : "待机";
      pill.className = "pill" + (running ? " hot" : train.done ? " ok" : "");
    }
    $("#trainStart").disabled = st.procs.train.alive;
    $("#trainStop").disabled = !st.procs.train.alive;
    $("#trainForce").disabled = !st.procs.train.alive;

    const rail = $("#stageRail");
    if (rail) {
      const stages = train.stages || [];
      if (rail.children.length !== stages.length) {
        rail.replaceChildren(...stages.map((s, i) => h("div", { class: "stage", dataset: { key: s.key } },
          h("span", { class: "idx", text: String(i + 1).padStart(2, "0") }),
          h("div", { class: "nm", text: shortLabel(s.label) }),
          h("div", { class: "en", text: s.key }),
          h("div", { class: "ep", text: "—" }))));
        app.chartModels = "";
      }
      const cur = train.stage_index;
      const doneAll = train.done && !st.procs.train.alive;
      const pending = new Set(train.pending || []);
      stages.forEach((s, i) => {
        const el = rail.children[i];
        const ep = (train.epochs || {})[s.key];
        el.querySelector(".ep").textContent = ep ? ("epoch " + ep.epoch + "/" + ep.total) : (pending.has(s.key) ? "待训练" : "—");
        let cls = "stage";
        if (doneAll || (cur >= 0 && i < cur) || ep && ep.epoch >= ep.total) cls += " done";
        else if (cur === i) cls += " current";
        else if (pending.has(s.key)) cls += " pending";
        el.className = cls;
      });
    }

    const model = train.model || "";
    const label = model ? (train.stages.find((s) => s.key === model) || {}).label || model : "--";
    $("#trainModel").textContent = label;
    const ep = (train.epochs || {})[model];
    $("#trainEpoch").textContent = ep ? ep.epoch + " / " + ep.total : "--";
    const loss = train.loss_latest ? train.loss_latest[model] : null;
    $("#trainLoss").textContent = (loss === null || loss === undefined) ? "--" : Number(loss).toFixed(4);
    $("#trainPid").textContent = st.procs.train.pid || "--";
    $("#trainStageMeta").textContent = train.running
      ? (model ? ("阶段 " + (train.stage_index + 1) + " / " + train.stage_total) : "准备中…")
      : (train.done ? "全部阶段完成" : "等待启动");
    miniLog($("#trainLog"), ["train", "proc"], 120);
    drawChart();
    if (app.page === "train" && st.loss_seq !== app.lossFetchedSeq && !app.lossLoading) {
      clearTimeout(app.lossTimer);
      app.lossTimer = setTimeout(loadLoss, 500);
    }
  }

  async function loadLoss() {
    if (app.lossLoading) return;
    app.lossLoading = true;
    try {
      const data = await apiGet("/api/loss");
      app.lossSeries = data.series || {};
      app.lossFetchedSeq = app.state ? app.state.loss_seq : -1;
      const models = Object.keys(app.lossSeries);
      if (!app.lossVisible.size) models.forEach((m) => app.lossVisible.add(m));
      models.forEach((m) => { if (!app.lossSeries[m]) app.lossVisible.delete(m); });
      drawChart();
      renderLegend();
    } catch (err) {
      console.error(err);
    } finally {
      app.lossLoading = false;
    }
  }

  function renderLegend() {
    const box = $("#lossLegend");
    if (!box) return;
    const models = Object.keys(app.lossSeries);
    const key = models.join("|") + "#" + Array.from(app.lossVisible).join("|");
    if (box.dataset.key === key) return;
    box.dataset.key = key;
    box.replaceChildren(...models.map((m, i) => h("button", {
      class: app.lossVisible.has(m) ? "" : "off",
      type: "button",
      title: "显示/隐藏 " + m,
      onclick: () => {
        if (app.lossVisible.has(m)) app.lossVisible.delete(m);
        else app.lossVisible.add(m);
        box.dataset.key = "";
        renderLegend();
        drawChart();
      },
    },
      h("i", { style: { background: COLORS[i % COLORS.length] } }),
      m)));
    if (!models.length) box.replaceChildren(h("span", { class: "hint", text: "尚无 loss 数据" }));
  }

  function drawChart() {
    const canvas = $("#lossChart");
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(240, Math.round(rect.width));
    const hgt = Math.max(160, Math.round(rect.height));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(hgt * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(hgt * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, hgt);
    ctx.fillStyle = "#070b0c";
    ctx.fillRect(0, 0, w, hgt);

    const pad = { l: 54, r: 14, t: 14, b: 24 };
    const innerW = w - pad.l - pad.r;
    const innerH = hgt - pad.t - pad.b;

    const models = Object.keys(app.lossSeries).filter((m) => app.lossVisible.has(m));
    const series = [];
    let stepMin = Infinity, stepMax = -Infinity, lossMin = Infinity, lossMax = -Infinity;
    for (const m of models) {
      const pts = (app.lossSeries[m] || []).filter((p) => Array.isArray(p) && p.length >= 2 &&
        isFinite(p[0]) && isFinite(p[1]) && p[1] > 0);
      if (!pts.length) continue;
      series.push({ model: m, pts });
      for (const p of pts) {
        stepMin = Math.min(stepMin, p[0]);
        stepMax = Math.max(stepMax, p[0]);
        lossMin = Math.min(lossMin, p[1]);
        lossMax = Math.max(lossMax, p[1]);
      }
    }

    ctx.strokeStyle = "rgba(255,255,255,.06)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + innerH * (i / 4);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + innerW, y); ctx.stroke();
    }
    for (let i = 0; i <= 4; i++) {
      const x = pad.l + innerW * (i / 4);
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + innerH); ctx.stroke();
    }

    if (!series.length) {
      ctx.fillStyle = "#5d6c70";
      ctx.font = "11px 'Cascadia Mono', Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText("等待训练 loss 数据…", pad.l + innerW / 2, pad.t + innerH / 2);
      return;
    }

    if (stepMax <= stepMin) stepMax = stepMin + 1;
    if (app.logScale) {
      lossMin = Math.max(lossMin, 1e-8);
      lossMax = Math.max(lossMax, lossMin * 1.2);
    } else if (lossMax <= lossMin) {
      lossMax = lossMin + 1e-6;
    }
    const yOf = (v) => {
      if (app.logScale) {
        const a = Math.log10(lossMin), b = Math.log10(lossMax);
        return pad.t + innerH - ((Math.log10(Math.max(v, 1e-8)) - a) / (b - a || 1)) * innerH;
      }
      return pad.t + innerH - ((v - lossMin) / (lossMax - lossMin || 1)) * innerH;
    };
    const xOf = (s) => pad.l + ((s - stepMin) / (stepMax - stepMin || 1)) * innerW;

    ctx.fillStyle = "#5d6c70";
    ctx.font = "9px 'Cascadia Mono', Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const v = lossMax - (lossMax - lossMin) * (i / 4);
      const label = app.logScale ? Number(Math.pow(10, v)).toPrecision(3) : Number(v).toPrecision(4);
      ctx.fillText(label, pad.l - 7, pad.t + innerH * (i / 4));
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 4; i++) {
      const s = stepMin + (stepMax - stepMin) * (i / 4);
      ctx.fillText(Math.round(s).toString(), pad.l + innerW * (i / 4), pad.t + innerH + 7);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, innerW, innerH);
    ctx.clip();
    series.forEach((item) => {
      const idx = models.indexOf(item.model);
      const color = COLORS[idx % COLORS.length];
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.lineJoin = "round";
      ctx.beginPath();
      const pts = item.pts;
      const stride = Math.max(1, Math.floor(pts.length / 1400));
      for (let i = 0; i < pts.length; i += stride) {
        const p = pts[i];
        const x = xOf(p[0]);
        const y = yOf(p[1]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      const last = pts[pts.length - 1];
      ctx.lineTo(xOf(last[0]), yOf(last[1]));
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(xOf(last[0]), yOf(last[1]), 2.4, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
  }

  /* ---------------------------------------------------------------- crawl */

  const VIDEO_SOURCES = ["bilibili", "youku", "tencent", "iqiyi"];
  const ASSET_SOURCES = ["bing", "baidu", "sogou", "xiaohongshu", "douyin"];

  function renderCrawlSources() {
    const box = $("#crawlSources");
    if (!box) return;
    const list = app.crawlMode === "assets" ? ASSET_SOURCES : VIDEO_SOURCES;
    const sel = app.crawlSel[app.crawlMode];
    box.replaceChildren(...list.map((name) => {
      const input = h("input", {
        type: "checkbox",
        checked: sel.has(name),
        onchange: (ev) => {
          if (ev.target.checked) sel.add(name);
          else sel.delete(name);
        },
      });
      return h("label", null, input, name);
    }));
  }

  function renderCrawl(st) {
    const crawl = st.crawl || { report: {} };
    const pill = $("#crawlStatePill");
    if (pill) {
      pill.textContent = st.procs.crawl.alive ? "爬取中" : "待机";
      pill.className = "pill" + (st.procs.crawl.alive ? " hot" : "");
    }
    if ($("#crawlStart")) $("#crawlStart").disabled = st.procs.crawl.alive;
    if ($("#crawlStop")) $("#crawlStop").disabled = !st.procs.crawl.alive;

    const report = crawl.report || {};
    const stats = $("#crawlStats");
    const rsig = JSON.stringify(report);
    if (stats && stats.dataset.sig !== rsig) {
      stats.dataset.sig = rsig;
      const items = [
        ["本次下载", report.downloads !== undefined ? report.downloads : "—"],
        ["索引累计", report.index && report.index.records !== undefined ? report.index.records : "—"],
        ["完成任务", report.state && report.state.completed !== undefined ? report.state.completed : "—"],
        ["配额用量", report.quota ? fmtBytes(report.quota.bytes) : "—"],
      ];
      stats.replaceChildren(...items.map((it) =>
        h("div", null, h("span", { text: it[0] }), h("b", { text: String(it[1]) }))));
    }
    const pre = $("#crawlReport");
    if (pre && pre.dataset.sig !== rsig) {
      pre.dataset.sig = rsig;
      pre.textContent = Object.keys(report).length
        ? JSON.stringify(report, null, 2)
        : "尚无报告。";
    }
    $("#crawlReportAge").textContent = st.procs.crawl.alive ? "运行中…" : (Object.keys(report).length ? "最近一次抓取" : "");
    miniLog($("#crawlLog"), ["crawl"], 60);
  }

  async function startCrawl() {
    const keywords = $("#crawlKeywords").value.trim();
    if (!keywords) { toast("缺少关键词", "至少填写一个搜索关键词", "error"); return; }
    const list = app.crawlMode === "assets" ? ASSET_SOURCES : VIDEO_SOURCES;
    const sources = Array.from(app.crawlSel[app.crawlMode]).filter((s) => list.includes(s));
    if (!sources.length) { toast("缺少来源", "请至少勾选一个来源", "error"); return; }
    const limit = Number($("#crawlLimit").value) || 40;
    try {
      const data = await apiPost("/api/crawl/start", {
        keywords: keywords,
        sources: sources,
        assets: app.crawlMode === "assets",
        limit: limit,
        force: $("#crawlForce").checked,
      });
      toast("爬取已启动", data.keywords.join(" / ") + " · " + sources.length + " 个来源", "ok");
    } catch (err) { handleError(err); }
  }

  async function reloadCrawlReport() {
    try {
      const data = await apiGet("/api/crawl");
      if (app.state) {
        app.state.crawl.report = data.report || {};
        scheduleRender();
      }
      toast("遥测已刷新", "", "ok", 1800);
    } catch (err) { handleError(err); }
  }

  /* ---------------------------------------------------------------- review */

  function reviewText(preview) {
    if (!preview) return "";
    let text = preview.text;
    if (text && typeof text === "object") text = JSON.stringify(text, null, 2);
    if (typeof text !== "string") text = "";
    if (preview.kind === "json" && text) {
      try { return JSON.stringify(JSON.parse(text), null, 2); } catch (e) { return text; }
    }
    return text;
  }

  function updateReviewWait() {
    const el = $("#reviewWait");
    if (!el) return;
    const pending = app.state && app.state.review && app.state.review.pending;
    if (!pending || !app.reviewSeenAt) { el.textContent = ""; return; }
    const secs = Math.max(0, Math.round((Date.now() - app.reviewSeenAt) / 1000));
    el.textContent = "已等待 " + fmtDuration(secs);
  }

  function renderReview(st) {
    const rev = st.review || {};
    const pending = rev.pending;
    const body = $("#reviewBody");
    const empty = $("#reviewEmpty");
    const title = $("#reviewTitle");
    const round = $("#reviewRound");
    const wait = $("#reviewWait");
    const gateMeta = $("#reviewGateMeta");
    const pill = $("#reviewStatePill");
    const badge = $("#navReviewBadge");
    if (badge) {
      badge.hidden = !pending;
      badge.textContent = pending ? "1" : "";
    }
    if (pill) {
      pill.textContent = pending ? "等待审阅" : "无待审阅";
      pill.className = "pill" + (pending ? " review" : " ok");
    }
    if (!pending) {
      if (body) body.classList.add("hidden");
      if (empty) empty.classList.remove("hidden");
      if (title) title.textContent = "暂无待审阅环节";
      if (round) round.textContent = "";
      if (wait) wait.textContent = "";
      app.reviewSeenRid = "";
      app.reviewSeenAt = 0;
      app.reviewPreviewKey = "";
      app.reviewEditKey = "";
      if (app.reviewViewer) { app.reviewViewer.destroy(); app.reviewViewer = null; }
    } else {
      if (empty) empty.classList.add("hidden");
      if (body) body.classList.remove("hidden");
      if (title) title.textContent = (rev.stage_label || pending.stage || "审阅环节");
      if (round) round.textContent = "第 " + (pending.round || 1) + " 轮 · " + String(pending.request_id || "").slice(0, 26);
      const rid = String(pending.request_id || "");
      if (app.reviewSeenRid !== rid) {
        app.reviewSeenRid = rid;
        app.reviewSeenAt = Date.now();
      }
      updateReviewWait();
      const preview = pending.preview || {};
      const key = String(pending.request_id || "") + "|" + (preview.kind || "") + "|" + (preview.path || "") + "|" + reviewText(preview).length;
      if (key !== app.reviewPreviewKey) {
        app.reviewPreviewKey = key;
        renderReviewPreview(preview);
      }
      const canEdit = ["text", "json"].includes(preview.kind || "") || typeof preview.text === "string";
      const editWrap = $("#reviewEditWrap");
      if (editWrap) editWrap.classList.toggle("hidden", !canEdit);
      const editBtn = $("#reviewEditBtn");
      if (editBtn) editBtn.disabled = !canEdit;
      const edit = $("#reviewEdit");
      if (edit && canEdit) {
        const editKey = String(pending.request_id || "");
        if (app.reviewEditKey !== editKey) {
          app.reviewEditKey = editKey;
          app.reviewEditDirty = false;
          edit.value = reviewText(preview);
        } else if (!app.reviewEditDirty && document.activeElement !== edit) {
          const val = reviewText(preview);
          if (edit.value !== val) edit.value = val;
        }
      }
    }
    stageChips($("#reviewStageChips"), true);
    if (gateMeta) {
      const total = (rev.stages || []).length;
      gateMeta.textContent = "已选 " + app.selectedStages.size + " / " + total;
    }
    const hist = $("#reviewHistory");
    if (hist) {
      const items = rev.history || [];
      const hsig = items.map((r) => [r.ts, r.stage, r.approved, r.round, r.feedback].join(":")).join("|");
      if (hist.dataset.sig !== hsig) {
        hist.dataset.sig = hsig;
        if (!items.length) hist.replaceChildren(h("div", { class: "empty small", text: "还没有裁决记录。" }));
        else {
          hist.replaceChildren(...items.map((r) => h("div", { class: "tl-item " + (r.approved ? "approve" : "reject") },
            h("b", { text: r.label || r.stage || "" }),
            h("span", { text: fmtTime(r.ts) + " · 第 " + (r.round || 1) + " 轮 · " + (r.approved ? "通过" : "打回") }),
            r.feedback ? h("p", { text: r.feedback }) : null)));
        }
      }
    }
  }

  function renderReviewPreview(preview) {
    const box = $("#reviewPreview");
    if (!box) return;
    if (app.reviewViewer) { app.reviewViewer.destroy(); app.reviewViewer = null; }
    box.replaceChildren();
    const kind = preview.kind || "text";
    if (kind === "image" && preview.path) {
      box.appendChild(h("img", { src: fileUrl(preview.path), alt: "审阅预览", onerror: function () {
        box.replaceChildren(h("div", { class: "empty", text: "图片无法加载：" + preview.path }));
      } }));
      return;
    }
    if (kind === "video" && preview.path) {
      box.appendChild(videoEl(fileUrl(preview.path), null,
        "该预览可能是 HEVC 编码；可下载原片本地播放。"));
      return;
    }
    if (kind === "audio" && preview.path) {
      box.appendChild(h("audio", { src: fileUrl(preview.path), controls: true }));
      return;
    }
    if (kind === "stl" && preview.path) {
      const stage = h("div", { class: "stl-stage" });
      box.appendChild(stage);
      const viewer = window.NodusSTL.mount(stage);
      app.reviewViewer = viewer;
      viewer.load(fileUrl(preview.path)).catch((err) => {
        stage.replaceChildren(h("div", { class: "empty", text: "STL 预览失败：" + err.message }));
      });
      return;
    }
    const text = reviewText(preview) || JSON.stringify(preview, null, 2);
    box.appendChild(h("pre", { text: text }));
  }

  async function reviewAction(action) {
    const st = app.state;
    const pending = st && st.review && st.review.pending;
    if (!pending) { toast("没有待审阅请求", "", "error"); return; }
    const payload = { request_id: pending.request_id, action: action };
    if (action === "edit") {
      payload.edited = $("#reviewEdit").value;
    }
    if (action === "reject") {
      payload.feedback = $("#reviewFeedback").value.trim();
      if (!payload.feedback) { toast("缺少打回意见", "请写清楚要改什么，生成进程才能重做", "error"); return; }
    }
    try {
      await apiPost("/api/review", payload);
      toast(action === "reject" ? "已打回" : "已通过", "", "ok");
      $("#reviewFeedback").value = "";
      app.reviewEditDirty = false;
      app.reviewEditKey = "";
      app.reviewPreviewKey = "";
    } catch (err) { handleError(err); }
  }

  async function saveReviewStages() {
    try {
      const data = await apiPost("/api/review/stages", { stages: Array.from(app.selectedStages) });
      app.stagesTouched = false;
      toast("审阅环节已保存", data.stages.length ? data.stages.join(" / ") : "全部自动通过", "ok");
      scheduleRender();
    } catch (err) { handleError(err); }
  }

  /* ---------------------------------------------------------------- assets */

  function renderAssetProjects(st) {
    const sel = $("#assetProject");
    if (!sel) return;
    const names = (st.projects || []).map((p) => p.name);
    const sig = names.join("|");
    if (sel.dataset.sig === sig) return;
    sel.dataset.sig = sig;
    const keep = sel.value || app.assetProject || "";
    sel.replaceChildren(h("option", { value: "", text: "全部项目" }),
      ...names.map((n) => h("option", { value: n, text: n })));
    sel.value = names.includes(keep) ? keep : "";
    app.assetProject = sel.value;
  }

  async function loadAssets(force) {
    if (app.assetsLoading) return;
    app.assetsLoading = true;
    const grid = $("#assetGrid");
    if (grid && !app.assets.length) grid.replaceChildren(h("div", { class: "empty", text: "读取资产库…" }));
    try {
      const params = new URLSearchParams();
      params.set("scope", app.assetScope);
      if (app.assetScope === "project" && app.assetProject) params.set("project", app.assetProject);
      params.set("kind", "all");
      params.set("limit", "1000");
      if (force) params.set("force", "1");
      const data = await apiGet("/api/assets?" + params.toString());
      app.assets = data.items || [];
      app.assetsLoaded = true;
      app.assetsLoadedAt = Date.now();
      app.assetLimit = 48;
      app.assetShownKey = "";
      renderAssetGrid();
    } catch (err) {
      if (grid) grid.replaceChildren(h("div", { class: "empty", text: "资产读取失败：" + err.message }));
      handleError(err);
    } finally {
      app.assetsLoading = false;
    }
  }

  function renderAssetTabCounts() {
    const box = $("#assetKinds");
    if (!box) return;
    const counts = { all: app.assets.length };
    for (const a of app.assets) counts[a.kind] = (counts[a.kind] || 0) + 1;
    $$("button[data-kind]", box).forEach((b) => {
      const label = b.dataset.label || b.textContent;
      const n = counts[b.dataset.kind] || 0;
      const sig = label + ":" + n;
      if (b.dataset.sig === sig) return;
      b.dataset.sig = sig;
      b.replaceChildren(h("span", { text: label }), h("i", { class: "tab-n", text: String(n) }));
    });
  }

  function renderAssetGrid() {
    const grid = $("#assetGrid");
    if (!grid) return;
    const q = app.assetSearch.trim().toLowerCase();
    let items = app.assets;
    if (app.assetKind !== "all") items = items.filter((a) => a.kind === app.assetKind);
    if (q) items = items.filter((a) => (a.name + " " + a.path + " " + (a.owner || "")).toLowerCase().includes(q));
    $("#assetCountPill").textContent = items.length + " FILES";
    renderAssetTabCounts();

    const more = $("#assetMore");
    const meta = $("#assetShownMeta");
    if (!items.length) {
      app.assetShownKey = "";
      app.assetShownCount = 0;
      grid.replaceChildren(h("div", { class: "empty", text: app.assetsLoaded ? "没有匹配的资产。" : "读取资产库…" }));
      if (meta) meta.textContent = app.assetsLoaded ? "0 项" : "";
      if (more) more.hidden = true;
      return;
    }

    const key = [app.assetScope, app.assetProject, app.assetKind, q, app.assetsLoadedAt].join("|");
    if (key !== app.assetShownKey) {
      app.assetShownKey = key;
      app.assetShownCount = 0;
      grid.replaceChildren();
    }
    const end = Math.min(app.assetLimit, items.length);
    if (app.assetShownCount < end) {
      const frag = document.createDocumentFragment();
      for (let i = app.assetShownCount; i < end; i++) frag.appendChild(assetCard(items[i]));
      grid.appendChild(frag);
      app.assetShownCount = end;
    }
    if (meta) {
      meta.textContent = "显示 " + end + " / " + items.length + " 项" +
        (app.assets.length >= 1000 ? " · 最近 1000 项" : "");
    }
    if (more) {
      more.hidden = end >= items.length;
      more.textContent = "加载更多（剩余 " + (items.length - end) + "）";
    }
  }

  function assetCard(a) {
    const hasMedia = a.kind === "image" || a.kind === "video";
    const visual = h("div", { class: "asset-visual" },
      hasMedia ? null : h("div", { class: "glyph" },
        h("strong", { text: a.kind === "stl" ? "STL" : a.kind === "gauss" ? "GAUSS" : a.kind === "audio" ? "WAVE" : a.kind === "text" ? "TEXT" : "FILE" }),
        h("span", { text: a.kind === "gauss" ? ".pt point cloud" : a.kind === "stl" ? "3D mesh" : "" })),
      h("span", { class: "badge", text: a.kind.toUpperCase() }),
      h("span", { class: "owner", text: a.owner || "" }));
    if (a.kind === "image") {
      visual.appendChild(h("img", { src: a.url, alt: "", loading: "lazy", onerror: function () { this.remove(); } }));
    } else if (a.kind === "video") {
      visual.appendChild(h("img", { src: thumbUrl(a.path), alt: "", loading: "lazy", onerror: function () { this.remove(); } }));
    }
    return h("div", {
      class: "asset-card",
      tabindex: "0",
      role: "button",
      title: a.path,
      onclick: () => previewAsset(a),
      onkeydown: (ev) => { if (ev.key === "Enter") previewAsset(a); },
    },
      visual,
      h("div", { class: "asset-info" },
        h("b", { text: a.name }),
        h("span", { text: fmtBytes(a.size) + " · " + (a.ago || "") })));
  }

  function previewAsset(a) {
    const body = h("div", null);
    const info = h("p", { class: "hint", text: a.path });
    const actions = [
      { label: "打开所在目录", onClick: () => openTarget(a.path) },
      { label: "下载", kind: "primary", onClick: () => { window.location.href = a.url + "&download=1"; }, close: false },
    ];
    if (a.kind === "stl") {
      const stage = h("div", { class: "stl-stage" });
      body.appendChild(stage);
      body.appendChild(info);
      const m = openModal({ kicker: "ASSET / STL", title: a.name, body, wide: true, actions });
      const viewer = window.NodusSTL.mount(stage);
      viewer.load(a.url).catch((err) => {
        stage.replaceChildren(h("div", { class: "empty", text: "STL 预览失败：" + err.message }));
      });
      const oldClose = m.close;
      m.close = () => { viewer.destroy(); oldClose(); };
      return;
    }
    if (a.kind === "image") {
      body.appendChild(h("img", { src: a.url, alt: a.name, style: { maxWidth: "100%", maxHeight: "62vh", display: "block", margin: "0 auto" } }));
      body.appendChild(info);
    } else if (a.kind === "video") {
      body.appendChild(videoEl(a.url, { style: { width: "100%", maxHeight: "62vh", background: "#000" } }));
      body.appendChild(info);
    } else if (a.kind === "audio") {
      body.appendChild(h("audio", { src: a.url, controls: true, style: { width: "100%" } }));
      body.appendChild(info);
    } else if (a.kind === "text") {
      const pre = h("pre", { class: "report", text: "读取中…" });
      body.appendChild(pre);
      body.appendChild(info);
      fetch(a.url, { cache: "no-store" }).then((r) => r.text()).then((text) => {
        pre.textContent = text.length > 200000 ? text.slice(0, 200000) + "\n…（已截断）" : text;
      }).catch((err) => { pre.textContent = "读取失败：" + err.message; });
    } else if (a.kind === "gauss") {
      body.appendChild(h("div", { class: "empty", text: "高斯点云（.gauss.pt）保存在项目资产目录，浏览器端不做解析；训练/渲染进程会直接读取。" }));
      body.appendChild(info);
    } else {
      body.appendChild(info);
    }
    openModal({ kicker: "ASSET / " + String(a.kind).toUpperCase(), title: a.name, body, wide: a.kind === "video", actions });
  }

  async function openProject(name) {
    const body = h("div", null, h("div", { class: "empty", text: "读取项目…" }));
    const actions = [
      { label: "打开项目目录", onClick: () => openTarget("project:" + name) },
      { label: "打开输出目录", onClick: () => openTarget("project-output:" + name) },
    ];
    openModal({ kicker: "PROJECT / " + name, title: name, body, wide: true, actions });
    try {
      const data = await apiGet("/api/project?name=" + encodeURIComponent(name));
      body.replaceChildren();
      if (data.movie) {
        body.appendChild(videoEl(fileUrl(data.movie), {
          style: { width: "100%", maxHeight: "48vh", background: "#000", marginBottom: "12px" },
        }, "该成片可能是 H.265/HEVC 编码；可下载原片本地播放。"));
      }
      body.appendChild(h("p", { class: "hint", text: data.path + (data.movie ? " · 成片 " + fmtBytes(data.movie_size) : "") }));
      if (data.script) {
        body.appendChild(h("span", { class: "panel-kicker", text: "RAW SCRIPT" }));
        body.appendChild(h("pre", { class: "report small", text: data.script }));
      }
      if (data.optimized) {
        body.appendChild(h("span", { class: "panel-kicker", text: "OPTIMIZED / JSON" }));
        body.appendChild(h("pre", { class: "report small", text: JSON.stringify(data.optimized, null, 2) }));
      }
      if (data.assets && data.assets.length) {
        body.appendChild(h("span", { class: "panel-kicker", text: "ASSETS · " + data.assets.length }));
        const grid = h("div", { class: "asset-strip" });
        data.assets.slice(0, 40).forEach((a) => grid.appendChild(assetMini(a)));
        body.appendChild(grid);
      }
    } catch (err) {
      body.replaceChildren(h("div", { class: "empty", text: "读取项目失败：" + err.message }));
    }
  }

  async function openProjectBrowser() {
    const list = h("div", { class: "project-list browser" },
      h("div", { class: "empty", text: "读取项目…" }));
    const search = h("input", { type: "search", placeholder: "按项目名 / 剧本筛选…" });
    const count = h("span", { class: "hint" });
    const body = h("div", { class: "browser-body" },
      h("div", { class: "browser-bar" }, h("label", { class: "search" }, search), count),
      list);
    const modal = openModal({
      kicker: "ARCHIVE / ALL PROJECTS",
      title: "全部项目",
      body,
      wide: true,
      actions: [{ label: "关闭", kind: "ghost" }],
    });
    try {
      const data = await apiGet("/api/projects?force=1");
      const all = data.items || [];
      const paint = (q) => {
        const query = String(q || "").trim().toLowerCase();
        const items = query
          ? all.filter((p) => (p.name + " " + (p.script_preview || "")).toLowerCase().includes(query))
          : all;
        count.textContent = items.length + " / " + all.length + " 个项目";
        if (!items.length) {
          list.replaceChildren(h("div", { class: "empty", text: all.length ? "没有匹配的项目。" : "还没有项目。" }));
          return;
        }
        list.replaceChildren(...items.map((p) => projectRow(p, () => {
          modal.close();
          openProject(p.name);
        })));
      };
      search.addEventListener("input", debounce(() => paint(search.value), 120));
      paint("");
    } catch (err) {
      list.replaceChildren(h("div", { class: "empty", text: "项目读取失败：" + err.message }));
      handleError(err);
    }
  }

  /* ---------------------------------------------------------------- settings */

  async function loadSettings(force) {
    if (app.settings && !force) return;
    const box = $("#settingsFields");
    if (box && !app.settings) {
      box.replaceChildren(h("div", { class: "empty", text: "读取配置…" }));
    }
    try {
      const data = await apiGet("/api/settings");
      app.settings = data;
      if (!app.settingsSection) app.settingsSection = (data.fields[0] || {}).section || "生成";
      renderSettings();
    } catch (err) {
      if (box) box.replaceChildren(h("div", { class: "empty", text: "配置读取失败：" + err.message }));
      handleError(err);
    }
  }

  function settingsSections() {
    const out = [];
    for (const f of (app.settings && app.settings.fields) || []) {
      if (!out.includes(f.section)) out.push(f.section);
    }
    return out;
  }

  function renderSettings() {
    const data = app.settings;
    if (!data) return;
    const nav = $("#settingsNav");
    if (nav) {
      const sections = settingsSections();
      if (nav.dataset.sections !== sections.join("|")) {
        nav.dataset.sections = sections.join("|");
        nav.replaceChildren(...sections.map((s) => h("button", {
          type: "button",
          class: s === app.settingsSection ? "active" : "",
          text: s,
          onclick: () => { app.settingsSection = s; renderSettings(); },
        })));
      } else {
        Array.from(nav.children).forEach((b) => b.classList.toggle("active", b.textContent === app.settingsSection));
      }
    }
    $("#settingsSectionTitle").textContent = app.settingsSection || "设置";
    markSettingsDirty();
    syncAccentPanel();
    renderSettingsFields();
    if (!app.yamlDirty) {
      $("#settingsYaml").value = data.yaml || "";
      $("#yamlStatus").textContent = data.path || "";
    }
    $("#settingsPath").textContent = data.path || "";
  }

  function markSettingsDirty() {
    const n = Object.keys(app.settingsPatch).length;
    const el = $("#settingsDirty");
    if (!el) return;
    el.textContent = n ? "未保存 · " + n + " 项" : "已同步";
    el.style.color = n ? "var(--accent)" : "";
  }

  function renderSettingsFields() {
    const box = $("#settingsFields");
    const data = app.settings;
    if (!box || !data) return;
    const fields = (data.fields || []).filter((f) => f.section === app.settingsSection);
    const frag = document.createDocumentFragment();
    if (data.warnings && data.warnings.length) {
      frag.appendChild(h("div", { class: "alert", style: { gridColumn: "1 / -1" },
        text: "配置警告：" + data.warnings.join("；") }));
    }
    for (const f of fields) frag.appendChild(settingsField(f, data.values[f.key]));
    box.replaceChildren(frag);
  }

  function settingsField(f, value) {
    const wrap = h("div", { class: "field", dataset: { key: f.key } });
    wrap.appendChild(h("span", { text: f.label }));
    const commit = (v) => {
      app.settingsPatch[f.key] = v;
      markSettingsDirty();
    };
    const kind = f.kind;
    if (kind === "bool") {
      const input = h("input", { type: "checkbox", checked: !!value });
      const sw = h("label", { class: "switch" }, input, h("span", { class: "track" }),
        h("span", { class: "switch-label", text: value ? "开启" : "关闭" }));
      input.addEventListener("change", () => {
        sw.querySelector(".switch-label").textContent = input.checked ? "开启" : "关闭";
        commit(input.checked);
      });
      wrap.appendChild(sw);
    } else if (kind === "pair") {
      const pair = Array.isArray(value) ? value : [0, 0];
      const a = h("input", { type: "number", value: pair[0], min: "1", step: "1" });
      const b = h("input", { type: "number", value: pair[1], min: "1", step: "1" });
      const sync = () => commit([Number(a.value), Number(b.value)]);
      a.addEventListener("change", sync);
      b.addEventListener("change", sync);
      wrap.appendChild(h("div", { class: "pair" }, a, h("span", { text: "×" }), b));
    } else if (kind === "style" || kind === "enum") {
      const choices = kind === "style" ? (app.state ? app.state.styles : []) : (f.choices || []);
      const sel = h("select");
      const opts = choices.slice();
      if (value && !opts.includes(value)) opts.unshift(value);
      for (const c of opts) sel.appendChild(h("option", { value: c, text: c }));
      sel.value = value;
      sel.addEventListener("change", () => commit(sel.value));
      wrap.appendChild(sel);
    } else if (kind === "list_int" || kind === "list_str") {
      const text = Array.isArray(value) ? value.join(", ") : String(value || "");
      const input = h("input", { type: "text", value: text, placeholder: "逗号分隔" });
      input.addEventListener("change", () => {
        const parts = input.value.split(/[,，、\s]+/).map((s) => s.trim()).filter(Boolean);
        commit(kind === "list_int" ? parts.map(Number) : parts);
      });
      wrap.appendChild(input);
    } else if (kind === "int" || kind === "float") {
      const attrs = {
        type: "number",
        value: value === null || value === undefined ? "" : value,
        step: kind === "int" ? "1" : "0.01",
      };
      if (f.min !== undefined && f.min !== null) attrs.min = f.min;
      if (f.max !== undefined && f.max !== null) attrs.max = f.max;
      const input = h("input", attrs);
      input.addEventListener("change", () => {
        commit(kind === "int" ? Math.round(Number(input.value)) : Number(input.value));
      });
      wrap.appendChild(input);
    } else {
      const input = h("input", { type: "text", value: value === null || value === undefined ? "" : value });
      input.addEventListener("change", () => commit(input.value));
      wrap.appendChild(input);
    }
    if (f.hint) wrap.appendChild(h("span", { class: "hint", text: f.hint }));
    return wrap;
  }

  async function saveSettings() {
    const patch = app.settingsPatch;
    if (!Object.keys(patch).length) { toast("没有更改", "先修改需要保存的设置项", "info", 2600); return; }
    try {
      const data = await apiPost("/api/settings", { patch: patch });
      app.settings = data;
      app.genSettings = data.values || {};
      app.genSettingsAt = Date.now();
      app.settingsPatch = {};
      app.yamlDirty = false;
      renderSettings();
      renderPresets();
      toast("设置已保存", data.path || "", "ok");
      if (app.state) app.state.cfg.review_stages = data.review_stages || [];
    } catch (err) { handleError(err); }
  }

  async function saveYaml() {
    const text = $("#settingsYaml").value;
    try {
      const data = await apiPost("/api/settings", { yaml: text });
      app.settings = data;
      app.genSettings = data.values || {};
      app.genSettingsAt = Date.now();
      app.settingsPatch = {};
      app.yamlDirty = false;
      renderSettings();
      renderPresets();
      toast("YAML 已保存", (data.warnings && data.warnings.length) ? "警告：" + data.warnings.join("；") : data.path || "", "ok");
    } catch (err) { handleError(err); }
  }

  function renderSettingsService(st) {
    $("#serviceUrl").textContent = st.url || location.origin;
    $("#serviceCfg").textContent = (st.cfg && st.cfg.path) || "--";
    $("#serviceVersion").textContent = VERSION;
    const labels = activeLabels(st);
    $("#serviceJobs").textContent = labels.length ? labels.join(" · ") : "空闲";
    $("#serviceState").textContent = app.sseOpen ? "RUNNING" : "OFFLINE";
    $("#serviceState").className = "pill" + (app.sseOpen ? " ok" : " bad");
  }

  /* ---------------------------------------------------------------- navigation */

  function go(page) {
    if (!PAGES[page]) page = "overview";
    if (location.hash !== "#/" + page) {
      location.hash = "#/" + page;
    } else {
      applyPage(page);
    }
  }

  function applyPage(page) {
    if (!PAGES[page]) page = "overview";
    app.page = page;
    $$(".page").forEach((el) => el.classList.toggle("active", el.id === "page-" + page));
    $$(".nav-item").forEach((el) => el.classList.toggle("active", el.dataset.page === page));
    $("#pageTitle").textContent = PAGES[page].title;
    $("#pageKicker").textContent = PAGES[page].kicker;
    document.title = "Nodus / " + PAGES[page].title;
    const sidebar = $("#sidebar");
    if (sidebar) sidebar.classList.remove("open");
    if (page === "train") { if (app.state) loadLoss(); }
    if (page === "assets" && (!app.assetsLoaded ||
        Date.now() - app.assetsLoadedAt > 15000)) loadAssets();
    if (page === "settings") loadSettings();
    if (page === "generate") {
      loadGenSettings();
      if (app.state) $("#genProject").value = $("#genProject").value || app.state.gen.project || "default";
    }
    window.scrollTo({ top: 0, behavior: "instant" in window ? "auto" : "auto" });
  }

  /* ---------------------------------------------------------------- SSE */

  function setLive(ok) {
    app.sseOpen = ok;
    const dot = $("#liveDot");
    const text = $("#liveText");
    if (dot) dot.className = "live-dot" + (ok ? "" : " off");
    if (text) text.textContent = ok ? "实时连接" : "重连中";
    const foot = $("#footDot");
    if (foot) foot.className = "status-dot" + (ok ? "" : " off");
    const conn = $("#footConn");
    if (conn) conn.textContent = ok ? "本地服务在线" : "正在重连";
    const sse = $("#coreSse");
    if (sse) sse.textContent = ok ? "LIVE" : "OFF";
  }

  function connectEvents() {
    if (!window.EventSource) {
      setLive(false);
      toast("浏览器不支持 SSE", "请使用较新的 Chrome / Edge / Firefox", "error");
      return;
    }
    if (app.es) app.es.close();
    const es = new EventSource("/api/events");
    app.es = es;
    es.onopen = () => setLive(true);
    es.onerror = () => setLive(false);
    es.addEventListener("state", (ev) => {
      try { applyState(JSON.parse(ev.data)); setLive(true); } catch (e) { console.error("state parse", e); }
    });
    es.addEventListener("logs", (ev) => {
      try { ingestLogs(JSON.parse(ev.data)); } catch (e) { console.error("logs parse", e); }
    });
    es.addEventListener("reset", (ev) => {
      try {
        const data = JSON.parse(ev.data);
        app.logs = [];
        app.logSeq = Math.max(0, (data.first || 1) - 1);
        rebuildConsole();
      } catch (e) { /* ignore */ }
    });
    es.addEventListener("error", () => setLive(false));
  }

  /* ---------------------------------------------------------------- actions */

  async function runCheck() {
    try {
      await apiPost("/api/check", {});
      toast("自检已启动", "报告生成后会自动出现", "info", 3000);
      setTimeout(async () => {
        try { applyState(await apiGet("/api/state")); } catch (e) { /* ignore */ }
      }, 1200);
    } catch (err) { handleError(err); }
  }

  async function startTraining() {
    try {
      const data = await apiPost("/api/train/start", {});
      toast("训练已启动", data.pid ? "PID " + data.pid : "", "ok");
    } catch (err) { handleError(err); }
  }

  async function stopProcess(kind, force) {
    if (force) {
      const ok = await new Promise((resolve) => {
        const m = openModal({
          kicker: "PROCESS CONTROL",
          title: "强制结束" + (kind === "train" ? "训练" : kind === "gen" ? "生成" : "爬取") + "？",
          body: h("div", null,
            h("p", { text: "强制结束会丢失当前未保存的进度，只建议在进程无响应时使用。" }),
            h("p", { class: "hint", text: "优先使用“安全停止”：它会在安全点保存检查点后退出。" })),
          small: true,
          actions: [
            { label: "取消", kind: "ghost", onClick: () => resolve(false) },
            { label: "强制结束", kind: "danger", onClick: () => resolve(true) },
          ],
        });
        const old = m.close; m.close = () => { old(); resolve(false); };
      });
      if (!ok) return;
    }
    try {
      await apiPost("/api/" + kind + "/stop", { force: !!force });
      toast(force ? "已请求强制结束" : "已请求安全停止", "", force ? "error" : "ok");
    } catch (err) { handleError(err); }
  }

  async function startGeneration() {
    const project = $("#genProject").value.trim() || "default";
    const script = $("#scriptInput").value.trim();
    if (!script) { toast("剧本为空", "先写一段剧本，或从文件导入", "error"); return; }
    if (!$("#genStyle").value) {
      await new Promise((resolve) => setTimeout(resolve, 200));
    }
    try {
      const data = await apiPost("/api/gen/start", {
        project: project,
        script: script,
        style: $("#genStyle").value,
        review_stages: Array.from(app.selectedStages),
      });
      app.stagesTouched = false;
      toast("生成已启动", "项目 " + data.project + " · " + (data.review_stages.length ? "审阅 " + data.review_stages.join("/") : "全自动"), "ok", 5200);
    } catch (err) { handleError(err); }
  }

  async function resumeGeneration() {
    try {
      const data = await apiPost("/api/gen/resume", { project: $("#genProject").value.trim() || "" });
      toast("已从检查点恢复", data.project || "", "ok");
    } catch (err) { handleError(err); }
  }

  async function pauseGeneration() {
    try { await apiPost("/api/gen/pause", {}); toast("已请求暂停", "到达安全点后保存并退出", "ok"); }
    catch (err) { handleError(err); }
  }

  async function submitFeedback() {
    const text = $("#assetFeedback").value.trim();
    if (!text) { toast("反馈为空", "", "error"); return; }
    try {
      await apiPost("/api/feedback", { text: text });
      $("#assetFeedback").value = "";
      toast("反馈已提交", text, "ok");
    } catch (err) { handleError(err); }
  }

  async function openTarget(target) {
    try {
      const data = await apiPost("/api/open", { target: target });
      toast("已打开目录", data.path, "ok", 2200);
    } catch (err) { handleError(err); }
  }

  async function releaseMemory() {
    try {
      const data = await apiPost("/api/memory/release", {});
      const freed = data.result && data.result.freed;
      toast("已释放缓存", freed ? fmtBytes(freed) : "GC 完成", "ok", 2600);
      try { applyState(await apiGet("/api/state")); } catch (e) { /* ignore */ }
    } catch (err) { handleError(err); }
  }

  async function shutdownWeb() {
    const ok = await new Promise((resolve) => {
      const m = openModal({
        kicker: "SERVICE",
        title: "退出 Web 服务？",
        body: h("div", null,
          h("p", { text: "浏览器界面会立刻断开；正在运行的训练/生成/爬取进程会被停止。" }),
          h("p", { class: "hint", text: "下次启动：python main.py" })),
        small: true,
        actions: [
          { label: "取消", kind: "ghost", onClick: () => resolve(false) },
          { label: "退出服务", kind: "danger", onClick: () => resolve(true) },
        ],
      });
      const old = m.close; m.close = () => { old(); resolve(false); };
    });
    if (!ok) return;
    try {
      await apiPost("/api/shutdown", {});
      toast("服务正在退出", "可以关闭这个页面了", "info", 8000);
      setLive(false);
    } catch (err) { handleError(err); }
  }

  async function importScriptFile(file) {
    if (!file) return;
    try {
      let text = "";
      if (/\.docx$/i.test(file.name)) {
        const res = await fetch("/api/script/import", {
          method: "POST",
          headers: {
            "X-Nodus-Token": TOKEN,
            "X-Filename": encodeURIComponent(file.name),
            "Content-Type": "application/octet-stream",
          },
          body: await file.arrayBuffer(),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || !data.ok) throw new ApiError(data.error || "读取 .docx 失败", data);
        text = data.text || "";
      } else {
        text = await file.text();
      }
      $("#scriptInput").value = text;
      updateScriptCount();
      toast("已导入剧本", file.name + " · " + text.length + " 字", "ok");
    } catch (err) { handleError(err); }
  }

  function updateScriptCount() {
    const n = ($("#scriptInput").value || "").length;
    $("#scriptCount").textContent = n.toLocaleString("zh-CN") + " 字";
  }

  /* ---------------------------------------------------------------- wiring */

  function wire() {
    $$(".nav-item").forEach((b) => b.addEventListener("click", () => go(b.dataset.page)));
    $$("[data-go]").forEach((b) => b.addEventListener("click", () => go(b.dataset.go)));
    $("#menuBtn") && $("#menuBtn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));

    $("#themeBtn") && $("#themeBtn").addEventListener("click", openAppearance);
    $("#accentSwatches") && $("#accentSwatches").addEventListener("click", (ev) => {
      const btn = ev.target.closest(".swatch");
      if (btn) applyAccent(btn.dataset.hex, true);
    });
    $("#accentPicker") && $("#accentPicker").addEventListener("input", (ev) => {
      applyAccent(ev.target.value, false);
    });
    $("#accentPicker") && $("#accentPicker").addEventListener("change", (ev) => {
      applyAccent(ev.target.value, true);
    });
    $("#accentHex") && $("#accentHex").addEventListener("input", (ev) => {
      const v = normalizeHex(ev.target.value);
      if (v) applyAccent(v, false);
    });
    $("#accentHex") && $("#accentHex").addEventListener("change", (ev) => {
      const v = normalizeHex(ev.target.value);
      if (v) applyAccent(v, true);
      else syncAccentPanel();
    });
    $("#accentReset") && $("#accentReset").addEventListener("click", () => {
      applyAccent(ACCENT_DEFAULT, true);
      toast("已恢复默认紫", ACCENT_DEFAULT.toUpperCase(), "info", 2200);
    });

    window.addEventListener("hashchange", () => {
      const page = (location.hash.replace(/^#\/?/, "") || "overview").split("?")[0];
      applyPage(page);
    });

    $("#sideCheck") && $("#sideCheck").addEventListener("click", runCheck);
    $("#runCheck") && $("#runCheck").addEventListener("click", runCheck);
    $("#releaseMem") && $("#releaseMem").addEventListener("click", releaseMemory);

    $("#genStart") && $("#genStart").addEventListener("click", startGeneration);
    $("#moviePlayer") && $("#moviePlayer").addEventListener("error", () => {
      const src = app.movieSrc;
      if (!src) return;
      app.movieErrorSrc = src;
      scheduleRender();
      toast("成片无法在浏览器播放",
        "编码可能是 H.265/HEVC。可以下载原片，或在设置里把「视频编码器」改成 h264 后重新生成。",
        "error", 9000);
    });
    const downloadMovie = () => {
      const m = app.state && app.state.gen && app.state.gen.movie;
      if (m) window.location.href = fileUrl(m) + "&download=1";
      else toast("暂无成片", "完成一次生成后再下载", "info", 2600);
    };
    $("#playerDownload") && $("#playerDownload").addEventListener("click", downloadMovie);
    $("#genMovieDownload") && $("#genMovieDownload").addEventListener("click", downloadMovie);
    $("#allProjectsBtn") && $("#allProjectsBtn").addEventListener("click", openProjectBrowser);
    $("#genPause") && $("#genPause").addEventListener("click", pauseGeneration);
    $("#genResume") && $("#genResume").addEventListener("click", resumeGeneration);
    $("#genStop") && $("#genStop").addEventListener("click", () => stopProcess("gen", false));
    $("#openProjectDir") && $("#openProjectDir").addEventListener("click", () => {
      const p = ($("#genProject").value || "").trim();
      if (p) openTarget("project:" + p);
    });
    $("#openOutputDir") && $("#openOutputDir").addEventListener("click", () => {
      const p = ($("#genProject").value || "").trim();
      if (p) openTarget("project-output:" + p);
    });
    $("#genProject") && $("#genProject").addEventListener("input", () => { app.genProjectTouched = true; });
    $("#genStyle") && $("#genStyle").addEventListener("change", () => { app.styleTouched = true; });
    $("#newProjectBtn") && $("#newProjectBtn").addEventListener("click", () => {
      const d = new Date();
      const stamp = String(d.getFullYear()) + String(d.getMonth() + 1).padStart(2, "0") + String(d.getDate()).padStart(2, "0") +
        "-" + String(d.getHours()).padStart(2, "0") + String(d.getMinutes()).padStart(2, "0");
      $("#genProject").value = "film-" + stamp;
      app.genProjectTouched = true;
      $("#genProject").focus();
    });
    $("#scriptInput") && $("#scriptInput").addEventListener("input", updateScriptCount);
    $("#clearScript") && $("#clearScript").addEventListener("click", () => {
      $("#scriptInput").value = "";
      updateScriptCount();
      $("#scriptInput").focus();
    });
    $("#demoScript") && $("#demoScript").addEventListener("click", () => {
      $("#scriptInput").value = DEMO_SCRIPT;
      updateScriptCount();
      app.genProjectTouched = true;
      if ($("#genProject").value === "default") $("#genProject").value = "harbor-lights";
      toast("示例剧本已载入", "可以直接点“开始生成”", "info", 2600);
    });
    $("#importScript") && $("#importScript").addEventListener("click", () => $("#filePicker").click());
    $("#filePicker") && $("#filePicker").addEventListener("change", (ev) => {
      const file = ev.target.files && ev.target.files[0];
      importScriptFile(file);
      ev.target.value = "";
    });

    const scriptBox = $("#scriptInput");
    if (scriptBox) {
      scriptBox.addEventListener("dragover", (ev) => { ev.preventDefault(); scriptBox.style.borderColor = "var(--accent)"; });
      scriptBox.addEventListener("dragleave", () => { scriptBox.style.borderColor = ""; });
      scriptBox.addEventListener("drop", (ev) => {
        ev.preventDefault();
        scriptBox.style.borderColor = "";
        const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
        if (file) importScriptFile(file);
      });
    }

    $("#trainStart") && $("#trainStart").addEventListener("click", startTraining);
    $("#trainStop") && $("#trainStop").addEventListener("click", () => stopProcess("train", false));
    $("#trainForce") && $("#trainForce").addEventListener("click", () => stopProcess("train", true));
    $("#chartLog") && $("#chartLog").addEventListener("click", (ev) => {
      app.logScale = !app.logScale;
      ev.currentTarget.textContent = app.logScale ? "LOG" : "LINEAR";
      drawChart();
    });
    $("#chartClear") && $("#chartClear").addEventListener("click", () => {
      app.lossSeries = {};
      app.lossVisible = new Set();
      app.lossFetchedSeq = app.state ? app.state.loss_seq : 0;
      $("#lossLegend").dataset.key = "";
      renderLegend();
      drawChart();
      toast("曲线已清屏", "新 loss 点仍会继续接收", "info", 2400);
    });

    $("#assetScope") && $("#assetScope").addEventListener("change", (ev) => {
      app.assetScope = ev.target.value;
      $("#assetProjectWrap").hidden = app.assetScope !== "project";
      app.assetsLoaded = false;
      loadAssets(true);
    });
    $("#assetProject") && $("#assetProject").addEventListener("change", (ev) => {
      app.assetProject = ev.target.value;
      loadAssets(true);
    });
    $("#assetKinds") && $("#assetKinds").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-kind]");
      if (!btn) return;
      app.assetKind = btn.dataset.kind;
      app.assetLimit = 48;
      $$("#assetKinds button").forEach((b) => b.classList.toggle("active", b === btn));
      renderAssetGrid();
    });
    $("#assetSearch") && $("#assetSearch").addEventListener("input", debounce((ev) => {
      app.assetSearch = ev.target.value;
      app.assetLimit = 48;
      renderAssetGrid();
    }, 120));
    $("#assetMore") && $("#assetMore").addEventListener("click", () => {
      app.assetLimit += 48;
      renderAssetGrid();
    });
    $("#assetRefresh") && $("#assetRefresh").addEventListener("click", () => loadAssets(true));
    $("#assetFeedbackSend") && $("#assetFeedbackSend").addEventListener("click", submitFeedback);
    $("#assetFeedback") && $("#assetFeedback").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") { ev.preventDefault(); submitFeedback(); }
    });

    $("#crawlMode") && $("#crawlMode").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-mode]");
      if (!btn) return;
      app.crawlMode = btn.dataset.mode;
      $$("#crawlMode button").forEach((b) => b.classList.toggle("active", b === btn));
      renderCrawlSources();
    });
    $("#crawlStart") && $("#crawlStart").addEventListener("click", startCrawl);
    $("#crawlStop") && $("#crawlStop").addEventListener("click", () => stopProcess("crawl", false));
    $("#crawlReportReload") && $("#crawlReportReload").addEventListener("click", reloadCrawlReport);

    $("#reviewApprove") && $("#reviewApprove").addEventListener("click", () => reviewAction("approve"));
    $("#reviewEditBtn") && $("#reviewEditBtn").addEventListener("click", () => reviewAction("edit"));
    $("#reviewReject") && $("#reviewReject").addEventListener("click", () => reviewAction("reject"));
    $("#reviewStagesSave") && $("#reviewStagesSave").addEventListener("click", saveReviewStages);
    $("#reviewEdit") && $("#reviewEdit").addEventListener("input", () => { app.reviewEditDirty = true; });

    $("#settingsSave") && $("#settingsSave").addEventListener("click", saveSettings);
    $("#yamlSave") && $("#yamlSave").addEventListener("click", saveYaml);
    $("#settingsYaml") && $("#settingsYaml").addEventListener("input", () => {
      app.yamlDirty = true;
      $("#yamlStatus").textContent = "未保存的 YAML";
    });
    $("#serviceCheck") && $("#serviceCheck").addEventListener("click", runCheck);
    $("#serviceShutdown") && $("#serviceShutdown").addEventListener("click", shutdownWeb);

    $("#logFilters") && $("#logFilters").addEventListener("click", (ev) => {
      const btn = ev.target.closest("button[data-filter]");
      if (!btn) return;
      app.logFilter = btn.dataset.filter;
      $$("#logFilters button").forEach((b) => b.classList.toggle("active", b === btn));
      rebuildConsole();
    });
    $("#logSearch") && $("#logSearch").addEventListener("input", debounce((ev) => {
      app.logSearch = ev.target.value;
      rebuildConsole();
    }, 140));
    $("#logFollow") && $("#logFollow").addEventListener("change", () => {
      if ($("#logFollow").checked) $("#logConsole").scrollTop = $("#logConsole").scrollHeight;
    });
    $("#logOnlyProblems") && $("#logOnlyProblems").addEventListener("change", (ev) => {
      app.logOnlyProblems = ev.target.checked;
      rebuildConsole();
    });
    $("#logJump") && $("#logJump").addEventListener("click", () => {
      const follow = $("#logFollow");
      if (follow) follow.checked = true;
      const box = $("#logConsole");
      if (box) box.scrollTop = box.scrollHeight;
    });
    $("#logConsole") && $("#logConsole").addEventListener("scroll", () => {
      const box = $("#logConsole");
      const follow = $("#logFollow");
      if (!follow || !follow.checked) return;
      if (box.scrollHeight - box.scrollTop - box.clientHeight > 90) follow.checked = false;
    });
    $("#logClear") && $("#logClear").addEventListener("click", () => {
      app.logs = [];
      rebuildConsole();
      toast("日志已清屏", "后续日志仍会继续接收", "info", 2200);
    });
    $("#logDownload") && $("#logDownload").addEventListener("click", () => {
      const text = app.logs.map((it) => "[" + fmtTime(it.ts) + "] [" + (it.source || "sys") + "] " + it.text).join("\n");
      const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
      const a = h("a", { href: URL.createObjectURL(blob), download: "nodus-web-logs.txt" });
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 4000);
    });

    document.addEventListener("keydown", (ev) => {
      const tag = (ev.target && ev.target.tagName) || "";
      const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(tag) || (ev.target && ev.target.isContentEditable);
      if (ev.key === "Escape") {
        if (app.modalStack.length) {
          const m = app.modalStack[app.modalStack.length - 1];
          m.close();
        }
        return;
      }
      if (ev.ctrlKey && ev.key === "Enter") {
        if (app.page === "generate") { ev.preventDefault(); startGeneration(); }
        return;
      }
      if (!typing && /^[1-8]$/.test(ev.key)) {
        ev.preventDefault();
        go(["overview", "generate", "train", "assets", "crawl", "review", "logs", "settings"][Number(ev.key) - 1]);
      }
    });

    window.addEventListener("resize", debounce(() => {
      if (app.page === "train") drawChart();
    }, 150));
  }

  const DEMO_SCRIPT = [
    "暴雨夜。港口城市的旧影院被改造成维修站，十七岁的学徒阿岚正在给一台老式放映机换齿轮。",
    "她发现放映机里还卡着一卷没有标签的胶片。机器启动后，银幕上出现了一个从未存在过的港口——以及一个和她长得一模一样的女孩。",
    "女孩在银幕里向她求救：每放映一次，那个世界就会少一条街。阿岚必须在午夜前决定，是关掉放映机，还是走进画面。",
    "最后她把齿轮装了回去，却没有接电源。影院熄灯，雨水顺着玻璃往下流，银幕上最后一点光像潮水一样退去。",
  ].join("\n\n");

  /* ---------------------------------------------------------------- boot */

  // 暴露少量只读句柄，便于本地探针/自动化验证（不包含 token）。
  window.NodusWeb = {
    get state() { return app.state; },
    get page() { return app.page; },
    applyState,
    go,
    version: VERSION,
  };

  async function boot() {
    initAccent();
    wire();
    renderCrawlSources();
    updateScriptCount();

    const clock = () => {
      const d = new Date();
      const hm = String(d.getHours()).padStart(2, "0") + ":" + String(d.getMinutes()).padStart(2, "0");
      const sec = String(d.getSeconds()).padStart(2, "0");
      $("#clock").textContent = hm;
      $("#footClock").textContent = hm + ":" + sec;
      $("#dateText").textContent = d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
    };
    clock();
    setInterval(clock, 1000);

    const hashPage = (location.hash.replace(/^#\/?/, "") || "overview").split("?")[0];
    applyPage(hashPage);

    try {
      const st = await apiGet("/api/state");
      applyState(st);
      if (!st.projects.length && !st.gen.movie) {
        /* first run: nothing to preload */
      }
    } catch (err) {
      toast("无法连接本地服务", err.message, "error", 8000);
    }
    loadGenSettings();

    connectEvents();

    // 每秒刷新运行时长 / ETA / 审阅等待，避免只能等 SSE 状态帧。
    setInterval(() => {
      if (!app.state) return;
      $("#sideUptime").textContent = fmtUptime((Date.now() / 1000) - (app.state.started || 0));
      renderGenRun(app.state);
      updateReviewWait();
    }, 1000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
