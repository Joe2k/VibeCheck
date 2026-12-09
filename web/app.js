// VibeCheck web app. No framework, no build: plain modules over the JSON API.

const $ = (sel, root = document) => root.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt = new Intl.NumberFormat("en-US");
const COLORS = { cafe: "#00bfa6", restaurant: "#ff3d8b", bar: "#7b5cff" };
const GROUP_LABEL = { cafe: "Cafes", restaurant: "Restaurants", bar: "Bars" };
const TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}";
const TILE_ATTR = "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors";
const SF = [37.7649, -122.4394];
const STOP = new Set("a an and are at be bar bars cafe cafes for from in is it of on or place places restaurant restaurants spot spots that the to where with we can".split(" "));
const STAR = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1-4.4-4.3 6.1-.9z"/></svg>';

async function api(path, params = {}) {
  const url = new URL(path, location.origin);
  Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v));
  const res = await fetch(url);
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
  return res.json();
}

/* ---------------- tabs ---------------- */
const PAGES = ["search", "explore", "how"];
function route() {
  const tab = PAGES.includes(location.hash.slice(1)) ? location.hash.slice(1) : "search";
  PAGES.forEach((p) => { $(`#page-${p}`).hidden = p !== tab; });
  document.querySelectorAll(".tabs a").forEach((a) => {
    if (a.dataset.tab === tab) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  if (tab === "explore") explore.open();
  if (tab === "search" && resultsMap) setTimeout(() => resultsMap.invalidateSize(), 50);
}
window.addEventListener("hashchange", route);

/* ---------------- search ---------------- */
const state = { system: "S4", compare: false, query: "" };
let resultsMap = null;
let pinLayer = null;
const pins = new Map();

function highlightTerms(...texts) {
  const words = texts.join(" ").toLowerCase().match(/[a-z][a-z']{2,}/g) || [];
  return [...new Set(words.filter((w) => !STOP.has(w)))].sort((a, b) => b.length - a.length);
}
function highlight(text, terms) {
  let html = esc(text);
  if (!terms.length) return html;
  const stems = terms.map((t) => (t.length > 5 ? t.slice(0, t.length - 2) : t).replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return html.replace(new RegExp(`\\b(${stems.join("|")})[a-z]*`, "gi"), "<mark>$&</mark>");
}

const reEsc = (t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
// Yellow: the same word as the search (keyword match). Purple: a word close in meaning to a search word.
function markWords(text, words, close = []) {
  const html = esc(text);
  const like = new Map(close.map((c) => [c.word.toLowerCase(), c.like]));
  const all = [...words, ...close.map((c) => c.word)];
  if (!all.length) return html;
  return html.replace(new RegExp(`\\b(${all.map((w) => reEsc(esc(w))).join("|")})\\b`, "gi"), (m) => {
    const l = like.get(m.toLowerCase());
    return l && !words.some((w) => w.toLowerCase() === m.toLowerCase())
      ? `<mark class="close" title="close in meaning to “${esc(l)}”">${m}</mark>` : `<mark>${m}</mark>`;
  });
}
function evidenceHTML(e) {
  const close = e.close || [];
  const parts = [];
  if (e.matched.length) parts.push(`<span class="why-same">Same words: <b>${e.matched.map(esc).join(", ")}</b></span>`);
  if (close.length) parts.push(`<span class="why-close">Close in meaning: ${close.map((c) => `<b>${esc(c.word)}</b> ≈ ${esc(c.like)}`).join(", ")}</span>`);
  if (!parts.length) parts.push("No shared words: found by overall meaning");
  const why = `<div class="why-line">${parts.join(" · ")} · meaning match ${e.meaning.toFixed(2)}</div>`;
  let full = "";
  if (e.review) {
    const r = e.review.text, at = r.indexOf(e.text);
    const body = at < 0 ? markWords(r, e.matched, close)
      : `${esc(r.slice(0, at))}<mark class="picked">${markWords(e.text, e.matched, close)}</mark>${esc(r.slice(at + e.text.length))}`;
    full = `<details class="full-review"><summary>Full review (${e.review.rating.toFixed(0)}★)</summary><p>${body}</p></details>`;
  }
  return `<li><q>${markWords(e.text, e.matched, close)}</q>${why}${full}</li>`;
}

function cardHTML(c, terms, vs = "") {
  const meta = [
    c.group ? `<span class="group-pill ${esc(c.group)}">${esc(c.group)}</span>` : "",
    c.category ? `<span>${esc(c.category)}</span>` : "",
    c.price ? `<span>${esc(c.price)}</span>` : "",
    `<span class="stars">${STAR} ${c.rating.toFixed(1)}</span>`,
    `<span>${fmt.format(c.num_reviews)} reviews</span>`,
    vs ? `<span class="vs-note">${esc(vs)}</span>` : "",
  ].join("");
  const tags = c.vibe_tags.length ? `<div class="tags">${c.vibe_tags.slice(0, 4).map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>` : "";
  const quotes = c.evidence
    ? c.evidence.slice(0, 3).map(evidenceHTML).join("")
    : c.evidence_texts.slice(0, 3).map((t) => `<li>${highlight(t, terms)}</li>`).join("");
  return `<li class="card" tabindex="0" data-id="${esc(c.gmap_id)}" data-group="${esc(c.group)}" aria-label="${c.rank}. ${esc(c.name)}">
    <div class="rank" aria-hidden="true">${c.rank}</div>
    <h3 class="card-name">${esc(c.name)}</h3>
    <div class="card-meta">${meta}</div>
    ${tags}
    <ul class="quotes" aria-label="Review sentences that matched">${quotes}</ul>
    <div class="card-actions">
      <button type="button" data-act="reviews">How do reviews feel?</button>
      <a href="${esc(c.maps_url)}" target="_blank" rel="noopener">Open in Google Maps</a>
    </div>
  </li>`;
}

function ensureResultsMap() {
  if (resultsMap || !window.L) return;
  resultsMap = L.map("results-map", { zoomControl: true, scrollWheelZoom: false, dragging: !L.Browser.mobile, tap: false }).setView(SF, 12);
  L.tileLayer(TILES, { attribution: TILE_ATTR, maxZoom: 16 }).addTo(resultsMap);
  pinLayer = L.layerGroup().addTo(resultsMap);
}

function drawPins(cards) {
  ensureResultsMap();
  if (!resultsMap) return;
  pinLayer.clearLayers();
  pins.clear();
  const pts = [];
  cards.forEach((c) => {
    if (c.lat == null || c.lon == null) return;
    const icon = L.divIcon({ className: "", html: `<div class="pin"><span>${c.rank}</span></div>`, iconSize: [30, 30], iconAnchor: [15, 36] });
    const m = L.marker([c.lat, c.lon], { icon, title: c.name, keyboard: false })
      .bindPopup(`<b>${esc(c.name)}</b><br>${esc(c.address || "")}`)
      .on("mouseover", () => hot(c.gmap_id, true))
      .on("mouseout", () => hot(c.gmap_id, false))
      .on("click", () => document.querySelector(`.card[data-id="${CSS.escape(c.gmap_id)}"]`)?.scrollIntoView({ behavior: "smooth", block: "center" }));
    m.addTo(pinLayer);
    pins.set(c.gmap_id, m);
    pts.push([c.lat, c.lon]);
  });
  setTimeout(() => {
    resultsMap.invalidateSize();
    if (pts.length) resultsMap.fitBounds(pts, { padding: [36, 36], maxZoom: 15 });
  }, 60);
}

function hot(id, on) {
  document.querySelector(`#results .card[data-id="${CSS.escape(id)}"]`)?.classList.toggle("is-hot", on);
  pins.get(id)?.getElement()?.querySelector(".pin")?.classList.toggle("is-hot", on);
}

function renderSlang(body) {
  const strip = $("#slang-strip");
  const hits = body.slang.map((h) => `<span class="slang-hit"><b>${esc(h.term)}</b> → ${esc(h.meaning)} <span class="src">${esc(h.source.replace("_", " "))}</span></span>`).join("");
  const searched = body.searched_for !== body.query ? `<p class="searched-for">So we searched for: <code>${esc(body.searched_for)}</code></p>` : "";
  const kws = (body.keywords || []).map((k) => `<span class="kw${k.from_slang ? " kw-slang" : ""}">${esc(k.word)}</span>`).join("");
  const words = kws ? `<p class="keywords"><span class="label">Words we look for:</span>${kws}<span class="kw-note">${body.slang.length ? "pink = added from slang · " : ""}in reviews: <mark>yellow</mark> = same word, <mark class="close">purple</mark> = close in meaning</span></p>` : "";
  strip.innerHTML = (hits ? `<span class="label">Slang we caught:</span>${hits}${searched}` : "") + words;
  strip.hidden = !(hits || words);
}

let searchSeq = 0;
async function runSearch(q, { push = true } = {}) {
  q = q.trim();
  if (!q) return;
  const seq = ++searchSeq;
  state.query = q;
  $("#q").value = q;
  if (push) history.replaceState(null, "", `?q=${encodeURIComponent(q)}&s=${state.system}${state.compare ? "&compare=1" : ""}${location.hash || "#search"}`);
  const status = $("#search-status");
  $("#search-controls").hidden = false;
  document.body.classList.add("has-results");
  $("#results-wrap").hidden = false;
  $("#results").innerHTML = '<li class="skeleton"></li>'.repeat(3);
  $("#results-compare").innerHTML = state.compare ? '<li class="skeleton"></li>'.repeat(3) : "";
  status.textContent = "Checking the vibe…";
  const t0 = performance.now();
  try {
    const [main, kw] = await Promise.all([
      api("/api/search", { q, system: state.system }),
      state.compare ? api("/api/search", { q, system: "S1" }) : null,
    ]);
    if (seq !== searchSeq) return; // a newer search (or engine / compare change) started
    const terms = highlightTerms(main.searched_for, q);
    renderSlang(main);
    $("#col-main-title").textContent = state.compare ? `VibeCheck (${state.system})` : "Top places";
    const kwRank = new Map((kw?.results || []).map((c) => [c.gmap_id, c.rank]));
    const vsNote = (c) => !kw ? "" : !kwRank.has(c.gmap_id) ? "Keyword search missed it" : kwRank.get(c.gmap_id) !== c.rank ? `Keyword had it at #${kwRank.get(c.gmap_id)}` : "";
    $("#results").innerHTML = main.results.map((c) => cardHTML(c, terms, vsNote(c))).join("");
    $("#col-compare").hidden = !state.compare;
    $("#results-wrap").classList.toggle("comparing", state.compare);
    if (kw) $("#results-compare").innerHTML = kw.results.map((c) => cardHTML(c, highlightTerms(q))).join("");
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    const note = main.note ? ` <span class="note">Heads up: ${esc(main.note)}. We only go by what reviews say.</span>` : "";
    status.innerHTML = main.results.length
      ? `${main.results.length} places in ${secs}s.${note}`
      : `No places matched. Try other words.${note}`;
    drawPins(main.results);
  } catch (err) {
    if (seq !== searchSeq) return;
    status.textContent = `Something went wrong: ${err.message}`;
    $("#results").innerHTML = "";
  }
}

function wireResults(list) {
  list.addEventListener("click", (e) => {
    const card = e.target.closest(".card");
    if (!card || e.target.closest("a")) return;
    if (e.target.closest('[data-act="reviews"]')) return openPlace(card.dataset.id);
    const pin = pins.get(card.dataset.id);
    if (pin && resultsMap) { resultsMap.setView(pin.getLatLng(), 15); pin.openPopup(); }
  });
  list.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.target.classList.contains("card")) { e.preventDefault(); openPlace(e.target.dataset.id); } // else the keypress hits the autofocused close button
  });
  list.addEventListener("mouseover", (e) => { const c = e.target.closest(".card"); if (c) hot(c.dataset.id, true); });
  list.addEventListener("mouseout", (e) => { const c = e.target.closest(".card"); if (c) hot(c.dataset.id, false); });
}

/* ---------------- place sheet ---------------- */
let placeSeq = 0;
async function openPlace(id) {
  const seq = ++placeSeq;
  $("#sheet-title").textContent = "Loading…";
  $("#sheet-body").innerHTML = '<div class="skeleton"></div>';
  if (!$("#place-sheet").open) $("#place-sheet").showModal();
  try {
    const p = await api(`/api/place/${encodeURIComponent(id)}`);
    if (seq !== placeSeq) return; // another place was opened since
    $("#sheet-title").textContent = p.name;
    const total = p.sentiment.positive + p.sentiment.neutral + p.sentiment.negative || 1;
    const pct = (n) => Math.round((100 * n) / total);
    const bar = `<div class="mood-bar" role="img" aria-label="${pct(p.sentiment.positive)}% positive, ${pct(p.sentiment.neutral)}% neutral, ${pct(p.sentiment.negative)}% negative">
      <span class="m-pos" style="width:${pct(p.sentiment.positive)}%">${pct(p.sentiment.positive)}%</span>
      <span class="m-neu" style="width:${pct(p.sentiment.neutral)}%">${pct(p.sentiment.neutral) > 6 ? pct(p.sentiment.neutral) + "%" : ""}</span>
      <span class="m-neg" style="width:${pct(p.sentiment.negative)}%">${pct(p.sentiment.negative) > 6 ? pct(p.sentiment.negative) + "%" : ""}</span></div>`;
    const samples = Object.entries(p.samples).filter(([, s]) => s.length)
      .map(([label, s]) => `<h3>${esc(label)}</h3><ul class="quotes">${s.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>`).join("");
    $("#sheet-body").innerHTML = `<p class="muted">${fmt.format(total)} review sentences, labeled by our sentiment model.</p>
      ${bar}
      <div class="mood-legend" style="margin-top:10px"><span><i class="m-pos"></i>positive</span><span><i class="m-neu"></i>neutral</span><span><i class="m-neg"></i>negative</span></div>
      ${p.tags.length ? `<h3>Vibe tags</h3><div class="tags">${p.tags.map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>` : ""}
      ${samples}`;
  } catch (err) {
    if (seq !== placeSeq) return;
    $("#sheet-title").textContent = "Oops";
    $("#sheet-body").innerHTML = `<p class="empty">Couldn't load this place: ${esc(err.message)}</p>`;
  }
}
// <dialog> handles Esc, focus trap and focus return; clicks on the dim area (the dialog itself) close it.
$(".sheet-close").addEventListener("click", () => $("#place-sheet").close());
$("#place-sheet").addEventListener("click", (e) => { if (e.target.id === "place-sheet") e.target.close(); });

/* ---------------- explore ---------------- */
const explore = {
  loaded: false,
  points: [],
  async open() {
    if (this.loaded) { this.sfMap?.invalidateSize(); vibe.resize(); return; }
    this.loaded = true;
    $("#stats").innerHTML = '<div class="skeleton"></div>'.repeat(4);
    try {
      const [summary, points] = await Promise.all([api("/api/explore/summary"), api("/api/explore/places")]);
      this.points = points;
      this.stats(summary);
      vibe.init(points);
      this.sfMapInit(points);
      this.mood(points);
      dict.init(summary);
      meter.init();
      scores.init();
    } catch (err) {
      this.loaded = false; // try again next time the tab opens
      $("#stats").innerHTML = `<p class="empty">Couldn't load the data: ${esc(err.message)}</p>`;
    }
  },
  stats(s) {
    const items = [
      [fmt.format(s.places), "places in San Francisco"],
      [fmt.format(s.sentences), "review sentences"],
      [fmt.format(s.slang_senses), "slang meanings"],
      [String(s.dims), "numbers per sentence embedding"],
    ];
    $("#stats").innerHTML = items.map(([n, l]) => `<div class="stat"><div class="stat-n">${n}</div><div class="stat-l">${l}</div></div>`).join("");
    $("#dict-sub").textContent = `${fmt.format(s.slang_terms)} words from Urban Dictionary and Wiktionary. This is how VibeCheck learns what "boujee" means.`;
  },
  sfMapInit(points) {
    if (!window.L) return;
    const map = L.map("sf-map", { preferCanvas: true, scrollWheelZoom: false, dragging: !L.Browser.mobile, tap: false }).setView(SF, 12);
    L.tileLayer(TILES, { attribution: TILE_ATTR, maxZoom: 16 }).addTo(map);
    this.sfMap = map;
    const layer = L.layerGroup().addTo(map);
    const modes = { group: "Place type", mood: "How positive", rating: "Star rating" };
    const color = {
      group: (p) => COLORS[p.group] || "#999",
      mood: (p) => ramp(p.pos),
      rating: (p) => ramp(((p.rating ?? 3) - 3) / 2),
    };
    const draw = (mode) => {
      layer.clearLayers();
      points.forEach((p) => {
        if (p.lat == null) return;
        L.circleMarker([p.lat, p.lon], { radius: 4, weight: 1, color: "#1d1631", fillColor: color[mode](p), fillOpacity: 0.85 })
          .bindPopup(`<b>${esc(p.name)}</b><br>${esc(p.category)} · ${p.rating?.toFixed(1) ?? "?"}★<br>${Math.round(p.pos * 100)}% positive sentences`)
          .addTo(layer);
      });
      document.querySelectorAll("#sf-color .chip").forEach((c) => c.setAttribute("aria-checked", String(c.dataset.mode === mode)));
    };
    $("#sf-color").innerHTML = Object.entries(modes).map(([k, v]) => `<button type="button" class="chip" role="radio" data-mode="${k}">${v}</button>`).join("");
    $("#sf-color").addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) draw(b.dataset.mode); });
    draw("group");
  },
  mood(points) {
    const groups = {};
    points.forEach((p) => {
      const g = (groups[p.group] ??= { n: 0, pos: 0, neg: 0 });
      g.n += p.n; g.pos += p.pos * p.n; g.neg += p.neg * p.n;
    });
    const rows = Object.entries(groups).sort().map(([g, v]) => {
      const pos = Math.round((100 * v.pos) / v.n), neg = Math.round((100 * v.neg) / v.n), neu = 100 - pos - neg;
      return `<div class="mood-row"><span>${esc(GROUP_LABEL[g] || g)}</span>
        <div class="mood-bar" role="img" aria-label="${pos}% positive, ${neu}% neutral, ${neg}% negative">
        <span class="m-pos" style="width:${pos}%">${pos}%</span><span class="m-neu" style="width:${neu}%">${neu}%</span><span class="m-neg" style="width:${neg}%">${neg}%</span></div></div>`;
    }).join("");
    $("#mood-bars").innerHTML = rows + '<div class="mood-legend"><span><i class="m-pos"></i>positive</span><span><i class="m-neu"></i>neutral</span><span><i class="m-neg"></i>negative</span></div>';
    const enough = points.filter((p) => p.n >= 40);
    const uniq = (arr) => { const seen = new Set(); return arr.filter((p) => !seen.has(p.name) && seen.add(p.name)); };
    const item = (p, v) => `<li><button type="button" data-id="${esc(p.id)}"><span>${esc(p.name)}</span><span class="pct">${Math.round(v * 100)}%</span></button></li>`;
    $("#loved").innerHTML = uniq([...enough].sort((a, b) => b.pos - a.pos)).slice(0, 6).map((p) => item(p, p.pos)).join("");
    $("#roasted").innerHTML = uniq([...enough].sort((a, b) => b.neg - a.neg)).slice(0, 6).map((p) => item(p, p.neg)).join("");
    $("#loved").classList.add("loved"); $("#roasted").classList.add("roasted");
    [$("#loved"), $("#roasted")].forEach((ol) => ol.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) openPlace(b.dataset.id); }));
  },
};

function ramp(t) { // 0 → pink, .5 → yellow, 1 → teal
  t = Math.max(0, Math.min(1, t ?? 0));
  const stops = [[255, 61, 139], [255, 210, 63], [0, 191, 166]];
  const [a, b, k] = t < 0.5 ? [stops[0], stops[1], t * 2] : [stops[1], stops[2], (t - 0.5) * 2];
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * k)).join(",")})`;
}

/* ---------------- vibe map (canvas scatter with pan/zoom) ---------------- */
const vibe = {
  pts: [], show: new Set(["cafe", "restaurant", "bar"]), view: { k: 1, x: 0, y: 0 }, hover: null, found: new Set(),
  init(points) {
    this.pts = points;
    this.canvas = $("#vibe-canvas");
    this.ctx = this.canvas.getContext("2d");
    const groups = [...new Set(points.map((p) => p.group))].sort();
    $("#vibe-groups").innerHTML = groups.map((g) => `<button type="button" class="chip" aria-pressed="true" data-g="${esc(g)}"><span class="dot" style="background:${COLORS[g]}"></span>${esc(GROUP_LABEL[g] || g)}</button>`).join("");
    $("#vibe-groups").addEventListener("click", (e) => {
      const b = e.target.closest(".chip"); if (!b) return;
      const g = b.dataset.g;
      this.show.has(g) ? this.show.delete(g) : this.show.add(g);
      b.setAttribute("aria-pressed", String(this.show.has(g)));
      this.draw();
    });
    $("#vibe-find").addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      const q = e.target.value.trim().toLowerCase();
      const hit = this.pts.find((p) => p.name.toLowerCase() === q) || this.pts.find((p) => this.found.has(p.id));
      if (hit) { e.preventDefault(); openPlace(hit.id); }
    });
    $("#vibe-find").addEventListener("input", (e) => {
      const q = e.target.value.trim().toLowerCase();
      this.found = new Set(q.length >= 2 ? this.pts.filter((p) => p.name.toLowerCase().includes(q)).map((p) => p.id) : []);
      this.draw();
    });
    let drag = null;
    this.canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, vx: this.view.x, vy: this.view.y, moved: false }; this.canvas.setPointerCapture(e.pointerId); });
    this.canvas.addEventListener("pointermove", (e) => {
      if (drag) {
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
        this.view.x = drag.vx + dx; this.view.y = drag.vy + dy; this.draw(); return;
      }
      this.hit(e);
    });
    this.canvas.addEventListener("pointerup", (e) => { const wasDrag = drag?.moved; drag = null; if (!wasDrag) { this.hit(e); if (this.hover) openPlace(this.hover.id); } });
    this.canvas.addEventListener("pointercancel", () => { drag = null; });
    this.canvas.addEventListener("pointerleave", () => { this.hover = null; $("#vibe-tip").hidden = true; this.draw(); });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const r = this.canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
      const k = Math.max(1, Math.min(12, this.view.k * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
      this.view.x = mx - ((mx - this.view.x) * k) / this.view.k;
      this.view.y = my - ((my - this.view.y) * k) / this.view.k;
      this.view.k = k; this.draw();
    }, { passive: false });
    this.canvas.addEventListener("dblclick", () => { this.view = { k: 1, x: 0, y: 0 }; this.draw(); });
    window.addEventListener("resize", () => this.resize());
    this.resize();
  },
  resize() {
    if (!this.canvas) return;
    const r = this.canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    this.w = r.width; this.h = r.height;
    this.canvas.width = r.width * dpr; this.canvas.height = r.height * dpr;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  },
  xy(p) { const pad = 24; return [this.view.x + this.view.k * (pad + p.x * (this.w - 2 * pad)), this.view.y + this.view.k * (pad + p.y * (this.h - 2 * pad))]; },
  draw() {
    const { ctx } = this; if (!ctx) return;
    ctx.clearRect(0, 0, this.w, this.h);
    const r = Math.min(6, 2.4 + this.view.k * 0.5), anyFound = this.found.size > 0;
    for (const p of this.pts) {
      if (!this.show.has(p.group)) continue;
      const [x, y] = this.xy(p);
      if (x < -10 || y < -10 || x > this.w + 10 || y > this.h + 10) continue;
      ctx.globalAlpha = anyFound && !this.found.has(p.id) ? 0.12 : 0.8;
      ctx.fillStyle = COLORS[p.group] || "#999";
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
    const ring = (p, color, rr) => { const [x, y] = this.xy(p); ctx.lineWidth = 3; ctx.strokeStyle = color; ctx.beginPath(); ctx.arc(x, y, rr, 0, Math.PI * 2); ctx.stroke(); };
    for (const p of this.pts) if (this.found.has(p.id)) ring(p, "#1d1631", r + 5);
    if (this.hover) ring(this.hover, "#1d1631", r + 4);
  },
  hit(e) {
    const rect = this.canvas.getBoundingClientRect(), mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, bd = 144;
    for (const p of this.pts) {
      if (!this.show.has(p.group)) continue;
      const [x, y] = this.xy(p), d = (x - mx) ** 2 + (y - my) ** 2;
      if (d < bd) { bd = d; best = p; }
    }
    this.hover = best;
    const tip = $("#vibe-tip");
    if (best) {
      tip.innerHTML = `<b>${esc(best.name)}</b>${esc(best.category)}${best.rating ? ` · ${best.rating.toFixed(1)}★` : ""}${best.tags.length ? `<br><span class="muted">${best.tags.map(esc).join(" · ")}</span>` : ""}`;
      tip.hidden = false;
      tip.style.left = `${Math.min(mx + 14, this.w - 270)}px`;
      tip.style.top = `${Math.max(my - 10, 8)}px`;
      this.canvas.style.cursor = "pointer";
    } else { tip.hidden = true; this.canvas.style.cursor = "crosshair"; }
    this.draw();
  },
};

/* ---------------- slang dictionary ---------------- */
const dict = {
  init() {
    const words = ["boujee", "bussin", "lowkey", "slaps", "lit", "mid", "fire", "no cap", "vibey", "hits different"];
    $("#dict-chips").innerHTML = words.map((w) => `<button type="button" class="chip">${esc(w)}</button>`).join("");
    $("#dict-chips").addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) { $("#dict-q").value = b.textContent; this.look(b.textContent); } });
    $("#dict-form").addEventListener("submit", (e) => { e.preventDefault(); this.look($("#dict-q").value); });
    this.look("boujee");
  },
  async look(term) {
    term = term.trim(); if (!term) return;
    const out = $("#dict-out");
    try {
      const r = await api("/api/slang", { term });
      out.innerHTML = r.senses.length
        ? r.senses.slice(0, 12).map((s) => `<li class="${esc(s.source)}">${esc(s.meaning)}<span class="src">${esc(s.source.replace("_", " "))}</span></li>`).join("")
        : `<li class="empty">No entry for "${esc(term)}". VibeCheck treats it as a plain word.</li>`;
    } catch (err) { out.innerHTML = `<li class="empty">${esc(err.message)}</li>`; }
  },
};

/* ---------------- meaning meter ---------------- */
const meter = {
  init() {
    const pairs = [["lit bar", "lively bar"], ["boujee", "fancy"], ["cozy cafe", "loud club"], ["bussin tacos", "delicious tacos"], ["mid pizza", "great pizza"]];
    $("#meter-chips").innerHTML = pairs.map(([a, b]) => `<button type="button" class="chip" data-a="${esc(a)}" data-b="${esc(b)}">${esc(a)} / ${esc(b)}</button>`).join("");
    $("#meter-chips").addEventListener("click", (e) => { const c = e.target.closest(".chip"); if (c) { $("#meter-a").value = c.dataset.a; $("#meter-b").value = c.dataset.b; this.run(); } });
    $("#meter-form").addEventListener("submit", (e) => { e.preventDefault(); this.run(); });
    this.run();
  },
  async run() {
    const a = $("#meter-a").value.trim(), b = $("#meter-b").value.trim();
    if (!a || !b) return;
    try {
      const r = await api("/api/similarity", { a, b });
      const v = Math.max(0, r.cosine);
      $("#meter-fill").style.width = `${Math.round(v * 100)}%`;
      const word = v > 0.8 ? "basically the same vibe" : v > 0.6 ? "pretty close" : v > 0.4 ? "kind of related" : "different vibes";
      $("#meter-out").innerHTML = `${r.cosine.toFixed(2)}<small>${word}</small>`;
    } catch (err) { $("#meter-out").textContent = err.message; }
  },
};

/* ---------------- scores ---------------- */
const scores = {
  async init() {
    try {
      const s = await api("/api/explore/scores");
      if (!s.views?.length) return;
      $("#scores-sub").textContent = s.caption;
      const tabs = s.views.map((v, i) => `<button type="button" class="chip" role="tab" aria-selected="${i === 0}" data-i="${i}">${esc(v.label)} <span class="muted">${v.n}</span></button>`).join("");
      $("#scores").innerHTML = `<div class="chips" role="tablist" aria-label="Which searches">${tabs}</div><div id="scores-table"></div>`;
      $("#scores").querySelector("[role=tablist]").addEventListener("click", (e) => {
        const b = e.target.closest(".chip"); if (!b) return;
        $("#scores").querySelectorAll("[role=tab]").forEach((t) => t.setAttribute("aria-selected", String(t === b)));
        this.table(s.views[+b.dataset.i]);
      });
      this.table(s.views[0]);
      $("#scores-panel").hidden = false;
    } catch { /* scores appear once the final run is in */ }
  },
  table(view) {
    const vals = view.rows.map((r) => r.ndcg_at_10), lo = Math.min(...vals) - 0.02, hi = Math.max(...vals);
    const w = (v) => Math.round(24 + (220 * (v - lo)) / Math.max(hi - lo, 1e-6));
    $("#scores-table").innerHTML = `<table><thead><tr><th scope="col">Engine</th><th scope="col">nDCG@10</th><th scope="col">P@5</th><th scope="col">MRR</th></tr></thead><tbody>${view.rows.map((r) => `<tr class="${r.ndcg_at_10 === hi ? "best" : ""}${r.system === "S4" ? " ours" : ""}">
      <td>${esc(r.system)} · ${esc(r.name)}${r.ndcg_at_10 === hi ? ' <span class="crown">best</span>' : ""}</td>
      <td><div class="bar-cell"><i style="width:${w(r.ndcg_at_10)}px"></i>${r.ndcg_at_10.toFixed(3)}</div></td>
      <td>${r.p_at_5.toFixed(3)}</td><td>${r.mrr.toFixed(3)}</td></tr>`).join("")}</tbody></table>
      <p class="muted small">nDCG@10 rewards putting great fits near the top (1 = perfect). Bars start at the lowest score so small gaps show.</p>`;
  },
};

/* ---------------- boot ---------------- */
async function boot() {
  wireResults($("#results"));
  wireResults($("#results-compare"));
  const params = new URLSearchParams(location.search);
  state.system = params.get("s") || "S4";
  state.compare = params.get("compare") === "1";
  $("#compare").checked = state.compare;

  $("#search-form").addEventListener("submit", (e) => { e.preventDefault(); runSearch($("#q").value); });
  $("#compare").addEventListener("change", (e) => { state.compare = e.target.checked; if (state.query) runSearch(state.query); });

  const [examples, systems] = await Promise.all([api("/api/examples"), api("/api/systems")]).catch(() => [[], {}]);
  $("#examples").innerHTML = examples.map((q) => `<button type="button" class="chip chip-example">${esc(q)}</button>`).join("");
  $("#examples").addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) runSearch(b.textContent); });

  if (!systems[state.system]) state.system = "S4";
  const sysEl = $("#systems");
  sysEl.innerHTML = Object.entries(systems).map(([k, v]) => `<button type="button" class="chip" role="radio" data-s="${k}" aria-checked="${k === state.system}" title="${k}: ${esc(v)}"><span class="sys-id">${k}</span> ${esc(v)}</button>`).join("");
  sysEl.addEventListener("click", (e) => {
    const b = e.target.closest(".chip"); if (!b) return;
    state.system = b.dataset.s;
    sysEl.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-checked", String(c === b)));
    if (state.query) runSearch(state.query);
  });
  $("#engine-list").innerHTML = Object.entries(systems).map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("");

  route();
  if (params.get("q")) runSearch(params.get("q"), { push: false });
}
boot();
