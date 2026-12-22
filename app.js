/* LLM Universe explorer — reads the files written by stage3_6.py into ./data/ */
(() => {
  'use strict';
  const DATA = 'data/';
  const S = 500;                         // positions in [-1, 1] -> world units
  // 16 distinct colours; assignColors() gives touching continents colours far apart
  const PALETTE = ['#4e9bff', '#ff5d73', '#ffd23f', '#3ddc97', '#b47cff', '#ff8c2e', '#2fd6e6', '#ff7ad9',
                   '#9be15d', '#e8e8f0', '#6c7dff', '#d4a373', '#00b894', '#ffb3c6', '#a8c7ff', '#c9a400'];
  const FLAG = { rising: 1, landmark: 2, prehistory: 4, selfpub: 8 };
  const $ = (id) => document.getElementById(id);
  const fmt = (n) => n.toLocaleString('en-US');
  const hex2rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const qLabel = (q) => `${2000 + Math.floor(q / 4)} Q${(q % 4) + 1}`;
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  const state = {
    q: 0, playing: false, labelAlpha: 1, iso: -1, org: '', peerOnly: false, risingOnly: false, hideSuspect: true, showGaps: false,
    hover: -1, pinned: -1,
  };
  let D = {};                            // loaded data
  let deckgl, viewState, z0;
  // Film mode for screen recording: ?film (full window), ?film=square (1:1) or ?film=vertical (4:5)
  const FILM_PARAM = new URLSearchParams(location.search).get('film');
  const FILM = FILM_PARAM !== null;
  const metaCache = new Map();

  // ------------------------------------------------------------------ load
  async function load() {
    const [manifest, topics, continents, landmarks, orgs, voids, buf] = await Promise.all([
      fetch(DATA + 'manifest.json').then((r) => r.json()),
      fetch(DATA + 'topics.json').then((r) => r.json()),
      fetch(DATA + 'continents.json').then((r) => r.json()),
      fetch(DATA + 'landmarks.json').then((r) => r.json()),
      fetch(DATA + 'orgs.json').then((r) => r.json()),
      fetch(DATA + 'voids.json').then((r) => r.json()),
      fetch(DATA + 'points.bin').then((r) => r.arrayBuffer()),
    ]);
    const L = manifest.layout, T = { float32: Float32Array, uint8: Uint8Array, uint16: Uint16Array };
    const arr = (k) => new T[L[k].dtype](buf, L[k].offset, L[k].length);
    const n = manifest.points;
    // draw order: least-cited first, so bright papers sit on top. order[k] = original row index.
    const pctRaw = arr('pct');
    const order = Uint32Array.from({ length: n }, (_, i) => i).sort((a, b) => pctRaw[a] - pctRaw[b] || a - b);
    const inv = new Uint32Array(n); order.forEach((o, k) => { inv[o] = k; });
    const pick = (src, T2) => { const out = new T2(n); for (let k = 0; k < n; k++) out[k] = src[order[k]]; return out; };
    const posRaw = arr('position'), position = new Float32Array(n * 2);
    for (let k = 0; k < n; k++) { position[k * 2] = posRaw[order[k] * 2] * S; position[k * 2 + 1] = posRaw[order[k] * 2 + 1] * S; }
    landmarks.forEach((l) => { l.i = inv[l.i]; });
    Object.keys(orgs).forEach((k) => { orgs[k] = orgs[k].map((i) => inv[i]); });
    D = { manifest, n, order, position, quarter: pick(arr('quarter'), Uint8Array), topic: pick(arr('topic'), Uint16Array),
          continent: pick(arr('continent'), Uint8Array), pct: pick(pctRaw, Uint8Array), flags: pick(arr('flags'), Uint8Array),
          topics, continents, landmarks, orgs, voids };
    D.inv = inv;
    D.topicById = new Map(topics.map((t) => [t.topic, t]));
    D.suspect = new Uint8Array(Math.max(...topics.map((t) => t.topic)) + 1);
    topics.forEach((t) => { if (t.flag === 'suspect') D.suspect[t.topic] = 1; });
    assignColors();
    buildColors();
    buildTime();
  }


  // ------------------------------------------------- continent colours & label anchors
  const GRID = 64;
  function continentGrid() {
    if (D.cgrid) return D.cgrid;
    const K = D.continents.length, cnt = new Float32Array(K * GRID * GRID), tot = new Float32Array(GRID * GRID);
    const cell = (v) => Math.max(0, Math.min(GRID - 1, Math.floor((v / S + 1) / 2 * GRID)));
    for (let i = 0; i < D.n; i++) {
      const c = cell(D.position[i * 2]) * GRID + cell(D.position[i * 2 + 1]);
      cnt[D.continent[i] * GRID * GRID + c]++; tot[c]++;
    }
    return (D.cgrid = { K, cnt, tot });
  }
  const dist2 = (a, b) => { const dr = a[0] - b[0], dg = a[1] - b[1], db = a[2] - b[2];   // weighted RGB distance
    const rm = (a[0] + b[0]) / 2; return (2 + rm / 256) * dr * dr + 4 * dg * dg + (2 + (255 - rm) / 256) * db * db; };

  function assignColors() {
    const { K, cnt } = continentGrid(), G2 = GRID * GRID;
    // adjacency: how many points of continents a and b share a cell (or a neighbouring cell)
    const adj = Array.from({ length: K }, () => new Float32Array(K));
    for (let x = 0; x < GRID; x++) for (let y = 0; y < GRID; y++) {
      const c = x * GRID + y;
      for (let a = 0; a < K; a++) {
        const va = cnt[a * G2 + c]; if (!va) continue;
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
          const xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= GRID || yy >= GRID) continue;
          const c2 = xx * GRID + yy;
          for (let b = a + 1; b < K; b++) { const vb = cnt[b * G2 + c2]; if (vb) { const m = Math.min(va, vb); adj[a][b] += m; adj[b][a] += m; } }
        }
      }
    }
    const cols = PALETTE.map(hex2rgb), used = new Array(cols.length).fill(false), pick = new Array(K).fill(-1);
    const strength = adj.map((r) => r.reduce((s, v) => s + v, 0));
    const orderK = [...Array(K).keys()].sort((a, b) => strength[b] - strength[a]);
    for (const a of orderK) {
      let best = -1, bestScore = -Infinity;
      cols.forEach((col, j) => {
        if (used[j] && K <= cols.length) return;
        let pen = 0;                                   // penalty: closeness to colours of touching continents
        for (let b = 0; b < K; b++) if (pick[b] >= 0 && adj[a][b] > 0) pen += adj[a][b] / Math.sqrt(dist2(col, cols[pick[b]]) + 1);
        if (-pen > bestScore) { bestScore = -pen; best = j; }
      });
      pick[a] = best; used[best] = true;
    }
    D.rgb = pick.map((j) => cols[j]);
    D.hex = pick.map((j) => PALETTE[j]);
  }

  // wrap long names onto two or three short lines
  function wrap(t, w = 18) {
    const words = t.split(' '), lines = []; let cur = '';
    for (const wd of words) { if (cur && (cur + ' ' + wd).length > w) { lines.push(cur); cur = wd; } else cur = cur ? cur + ' ' + wd : wd; }
    if (cur) lines.push(cur);
    return lines;
  }

  // place each continent's name over its densest core, moving names so none overlap at the overview zoom
  const LABEL_FONT = '-apple-system, "Segoe UI", Roboto, Arial, sans-serif';
  function placeContinentLabels() {
    const { K, cnt, tot } = continentGrid(), G2 = GRID * GRID, cellW = 2 * S / GRID;
    const px = Math.pow(2, z0), SIZE = FILM ? 11 : 13, PAD = 6;
    const lb = D.labelBounds;                                  // film mode: keep names inside the frame
    const ctx = document.createElement('canvas').getContext('2d');
    ctx.font = `700 ${SIZE}px ${LABEL_FONT}`;                   // measure the real rendered width of each line
    const sizes = new Uint32Array(K); for (let i = 0; i < D.n; i++) sizes[D.continent[i]]++;
    const placed = [], out = new Array(K);
    const inside = (b) => !lb || (b[0] >= lb[0] && b[1] >= lb[1] && b[2] <= lb[2] && b[3] <= lb[3]);
    const free = (b) => inside(b) && !placed.some((p) => b[0] < p[2] && b[2] > p[0] && b[1] < p[3] && b[3] > p[1]);
    const orderK = [...Array(K).keys()].sort((a, b) => sizes[b] - sizes[a]);
    for (const k of orderK) {
      const lines = wrap(D.continents[k].label.toUpperCase());
      const wW = (Math.max(...lines.map((l) => ctx.measureText(l).width)) * 1.08 + 2 * PAD) / px;
      const hW = (lines.length * SIZE * 1.2 + 2 * PAD) / px;
      const box = (x, y) => [x - wW / 2, y - hW / 2, x + wW / 2, y + hW / 2];
      // score each cell: how much of this continent is nearby, and how dominant it is there (3x3 smoothing)
      const cand = [];
      for (let x = 1; x < GRID - 1; x++) for (let y = 1; y < GRID - 1; y++) {
        let ck = 0, ct = 0;
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) { const c = (x + dx) * GRID + y + dy; ck += cnt[k * G2 + c]; ct += tot[c]; }
        if (ck > 0) cand.push([ck * ck / ct, (x + 0.5) * cellW - S, (y + 0.5) * cellW - S]);
      }
      cand.sort((a, b) => b[0] - a[0]);
      let pos = null;
      // 1) any good cell of this continent, with small nudges
      for (const [sc, cx, cy] of cand) {
        if (sc < cand[0][0] * 0.05) break;
        for (const [ox, oy] of [[0, 0], [0, 0.5], [0, -0.5], [0.25, 0], [-0.25, 0], [0, 1], [0, -1]]) {
          const x = cx + ox * wW, y = cy + oy * hW;
          if (free(box(x, y))) { pos = [x, y]; break; }
        }
        if (pos) break;
      }
      // 2) still crowded: nearest free spot spiralling out from the core
      if (!pos) {
        const [, cx, cy] = cand[0];
        for (let r = 1; r <= 60 && !pos; r++) for (let a = 0; a < 16; a++) {
          const t = a / 16 * 2 * Math.PI, x = cx + Math.cos(t) * r * hW * 0.5, y = cy + Math.sin(t) * r * hW * 0.5;
          if (free(box(x, y))) { pos = [x, y]; break; }
        }
        if (!pos) pos = [cx, cy];
        if (lb) pos = [Math.max(lb[0] + wW / 2, Math.min(lb[2] - wW / 2, pos[0])), Math.max(lb[1] + hW / 2, Math.min(lb[3] - hW / 2, pos[1]))];
      }
      placed.push(box(pos[0], pos[1]));
      out[k] = { pos, text: lines.join('\n') };
    }
    D.contLabel = out;
  }


  function buildColors() {
    const { n, continent, pct, flags } = D;
    const fill = new Uint8Array(n * 4), glow = new Uint8Array(n * 4), flash = new Uint8Array(n * 4), radius = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = pct[i] / 255, [r, g, b] = D.rgb[continent[i]] || [200, 200, 200];
      const w = p > 0.9 ? (p - 0.9) * 5 : 0;                               // top papers drift toward white
      fill[i * 4] = Math.min(255, r + (255 - r) * w); fill[i * 4 + 1] = Math.min(255, g + (255 - g) * w);
      fill[i * 4 + 2] = Math.min(255, b + (255 - b) * w); fill[i * 4 + 3] = 26 + 190 * p * p;
      glow[i * 4] = r; glow[i * 4 + 1] = g; glow[i * 4 + 2] = b; glow[i * 4 + 3] = p > 0.97 ? 14 : 0;
      flash[i * 4] = r; flash[i * 4 + 1] = g; flash[i * 4 + 2] = b; flash[i * 4 + 3] = 150;
      radius[i] = 0.9 + 1.6 * p + (flags[i] & FLAG.rising ? 0.8 : 0);
    }
    Object.assign(D, { fill, glow, flash, radius });
  }

  function buildTime() {
    let qmax = 0; for (let i = 0; i < D.n; i++) if (D.quarter[i] > qmax) qmax = D.quarter[i];
    const qmin = 68;                                       // 2017 Q1; earlier papers appear from the start
    D.qmin = qmin; D.qmax = qmax;
    D.cum = new Uint32Array(256);
    for (let i = 0; i < D.n; i++) D.cum[D.quarter[i]]++;
    for (let q = 1; q < 256; q++) D.cum[q] += D.cum[q - 1];
    const t = $('time'); t.min = qmin; t.max = qmax; t.value = qmax; state.q = qmax;
  }

  // filter value per point: [quarter, passes-toggles (0/1)]
  function filterValues() {
    const { n, quarter, flags, topic, continent } = D, out = new Float32Array(n * 2);
    const orgSet = state.org ? new Set(D.orgs[state.org]) : null;
    for (let i = 0; i < n; i++) {
      let ok = 1;
      if (state.peerOnly && flags[i] & FLAG.selfpub) ok = 0;
      else if (state.risingOnly && !(flags[i] & FLAG.rising)) ok = 0;
      else if (state.hideSuspect && D.suspect[topic[i]]) ok = 0;
      else if (state.iso >= 0 && continent[i] !== state.iso) ok = 0;
      out[i * 2] = quarter[i]; out[i * 2 + 1] = ok;
    }
    D.filter = out;
    D.orgIdx = orgSet ? D.orgs[state.org] : null;
  }

  // ------------------------------------------------------------------ layers
  const filterExt = new deck.DataFilterExtension({ filterSize: 2 });
  const additive = { depthTest: false, blend: true, blendFunc: [770, 1, 1, 1] };   // SRC_ALPHA, ONE  (glow)
  const normal = { depthTest: false, blend: true, blendFunc: [770, 771, 1, 771] };  // SRC_ALPHA, ONE_MINUS_SRC_ALPHA

  function pointData(colorKey) {
    const attributes = {
      getPosition: { value: D.position, size: 2 },
      getRadius: { value: D.radius, size: 1 },
      getFilterValue: { value: D.filter, size: 2 },
    };
    if (colorKey) attributes.getFillColor = { value: D[colorKey], size: 4, normalized: true };
    return { length: D.n, attributes };
  }

  function layers() {
    const z = viewState.zoom, rel = z - z0;
    const grow = Math.min(2.6, Math.pow(2, Math.max(0, rel) * 0.4));     // points get bigger as you zoom in
    const range = [[0, state.q], [0.5, 1]];
    const dim = state.org ? 0 : 1;
    const out = [
      new deck.ScatterplotLayer({ id: 'glow', data: pointData('glow'), radiusUnits: 'pixels', radiusScale: 3 * Math.sqrt(grow),
        opacity: dim, extensions: [filterExt], filterRange: range, parameters: additive, pickable: false }),
      new deck.ScatterplotLayer({ id: 'points', data: pointData('fill'), radiusUnits: 'pixels', radiusScale: grow, radiusMinPixels: 0.7,
        opacity: dim, extensions: [filterExt], filterRange: range, parameters: normal, pickable: true,
        autoHighlight: true, highlightColor: [255, 255, 255, 255] }),
      new deck.ScatterplotLayer({ id: 'faint', data: pointData(null), radiusUnits: 'pixels', radiusScale: grow,
        visible: !!state.org, getFillColor: [120, 135, 170, 10], extensions: [filterExt], filterRange: range,
        parameters: normal }),
      // papers from the current quarter flash while the timeline plays
      // film mode: new papers glow softly in their own colour, so the continents stay readable
      FILM ? new deck.ScatterplotLayer({ id: 'newest', data: pointData('flash'), radiusUnits: 'pixels', radiusScale: 1.25 * grow,
        visible: state.playing, opacity: Math.min(0.5, 400 / Math.max(1, D.cum[state.q] - D.cum[state.q - 1] || 1)), extensions: [filterExt], filterRange: [[state.q - 0.5, state.q + 0.5], [0.5, 1]],
        parameters: additive })
      : new deck.ScatterplotLayer({ id: 'newest', data: pointData(null), radiusUnits: 'pixels', radiusScale: 1.8 * grow,
        visible: state.playing, extensions: [filterExt], filterRange: [[state.q - 0.5, state.q + 0.5], [0.5, 1]],
        parameters: additive, getFillColor: [255, 255, 255, 220] }),
    ];
    if (D.orgIdx) {
      const idx = D.orgIdx.filter((i) => D.quarter[i] <= state.q && D.filter[i * 2 + 1] > 0);
      out.push(new deck.ScatterplotLayer({ id: 'org', data: idx, radiusUnits: 'pixels', pickable: true,
        getPosition: (i) => [D.position[i * 2], D.position[i * 2 + 1]], getRadius: 3.2,
        getFillColor: (i) => [...D.rgb[D.continent[i]], 255], stroked: true, lineWidthUnits: 'pixels',
        getLineWidth: 0.8, getLineColor: [255, 255, 255, 200], updateTriggers: { getPosition: state.org } }));
    }
    if (state.showGaps) {
      out.push(new deck.ScatterplotLayer({ id: 'gaps', data: D.voids, pickable: true, stroked: true, filled: true,
        getPosition: (v) => [v.x * S, v.y * S], getRadius: (v) => Math.sqrt(v.area_cells) * S / 128,
        getFillColor: [255, 210, 120, 14], getLineColor: [255, 210, 120, 140], lineWidthUnits: 'pixels',
        getLineWidth: 1 }));
    }
    if (state.pinned >= 0) {
      const i = state.pinned;
      out.push(new deck.ScatterplotLayer({ id: 'pin', data: [i], radiusUnits: 'pixels', getRadius: 9,
        getPosition: () => [D.position[i * 2], D.position[i * 2 + 1]], filled: false, stroked: true,
        lineWidthUnits: 'pixels', getLineWidth: 1.5, getLineColor: [255, 255, 255, 230], updateTriggers: { getPosition: i } }));
    }
    const sdf = { sdf: true, fontSize: 48, buffer: 6 };
    const textBase = { fontFamily: '-apple-system, "Segoe UI", Roboto, Arial, sans-serif', characterSet: 'auto',
      fontSettings: sdf, outlineWidth: 3, outlineColor: [5, 7, 13, 230], billboard: true };
    const conts = D.continents.filter((c) => state.iso < 0 || c.continent === state.iso);
    out.push(new deck.TextLayer({ ...textBase, id: 'continents', data: conts, visible: rel < 1.0 && state.labelAlpha > 0,
      opacity: state.labelAlpha,
      getPosition: (c) => D.contLabel[c.continent].pos, getText: (c) => D.contLabel[c.continent].text, getSize: FILM ? 11 : 13,
      lineHeight: 1.2, getColor: (c) => [...D.rgb[c.continent].map((v) => Math.round(v + (255 - v) * 0.55)), 255], fontWeight: 700,
      outlineWidth: 5, outlineColor: [3, 4, 9, 255], getTextAnchor: 'middle',
      getAlignmentBaseline: 'center', pickable: false, updateTriggers: { getColor: state.iso } }));
    const tops = D.topics.filter((t) => (state.iso < 0 || t.continent === state.iso) && !(state.hideSuspect && t.flag === 'suspect'));
    out.push(new deck.TextLayer({ ...textBase, id: 'topics', data: tops, visible: rel >= 1.0, pickable: true,
      getPosition: (t) => [t.x * S, t.y * S], getText: (t) => t.label, getSize: (t) => 10 + Math.min(4, Math.log10(t.size)),
      getColor: [230, 236, 250, 230], extensions: [new deck.CollisionFilterExtension()],
      collisionGroup: 'topics', getCollisionPriority: (t) => t.size, collisionTestProps: { sizeScale: 2.4 } }));
    const lms = D.landmarks.filter((l) => D.quarter[l.i] <= state.q);
    out.push(new deck.TextLayer({ ...textBase, id: 'landmarks', data: lms, visible: rel >= 1.9, pickable: true,
      getPosition: (l) => [D.position[l.i * 2], D.position[l.i * 2 + 1]],
      getText: (l) => '✦ ' + (l.title.length > 60 ? l.title.slice(0, 58) + '…' : l.title), getSize: 10,
      getColor: [255, 236, 170, 230], getTextAnchor: 'start', getPixelOffset: [6, 0],
      extensions: [new deck.CollisionFilterExtension()], collisionGroup: 'landmarks', getCollisionPriority: (l) => l.cites,
      updateTriggers: { getPosition: state.q } }));
    return out;
  }

  const hideTip = () => { $('tooltip').hidden = true; state.hover = -1; };
  let raf = 0;
  const render = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => deckgl.setProps({ layers: layers() })); };

  // ------------------------------------------------------------------ meta (titles etc.), loaded in chunks
  function meta(k) { return metaRow(D.order[k]); }
  function metaRow(i) {
    const c = Math.floor(i / D.manifest.meta_chunk);
    if (!metaCache.has(c)) {
      metaCache.set(c, fetch(`${DATA}meta/${String(c).padStart(3, '0')}.json`).then((r) => r.json()));
    }
    return metaCache.get(c).then((rows) => rows[i - c * D.manifest.meta_chunk]);
  }
  const loadAllMeta = () => Promise.all(Array.from({ length: Math.ceil(D.n / D.manifest.meta_chunk) },
    (_, c) => metaRow(c * D.manifest.meta_chunk)));

  // ------------------------------------------------------------------ tooltip + panel
  function pctText(p) {
    if (p <= 0) return 'not yet cited';
    const top = Math.max(1, Math.round(100 - p * 100));
    return `top ${top}% of its cohort`;
  }

  function showTooltip(info) {
    const tip = $('tooltip');
    if (!info.picked) { tip.hidden = true; state.hover = -1; return; }
    const { x, y, layer } = info;
    tip.style.left = Math.min(x + 14, window.innerWidth - 380) + 'px';
    tip.style.top = Math.min(y + 14, window.innerHeight - 160) + 'px';
    if (layer.id === 'topics') {
      const t = info.object;
      tip.innerHTML = `<div class="t">${esc(t.label)}</div><div class="m">${fmt(t.size)} papers · click for details</div>`;
      tip.hidden = false; return;
    }
    if (layer.id === 'gaps') {
      tip.innerHTML = `<div class="t">Sparse region</div><div class="m">Few papers between:<br>${info.object.between_labels.map(esc).join('<br>')}</div>`;
      tip.hidden = false; return;
    }
    const i = layer.id === 'landmarks' ? info.object.i : layer.id === 'org' ? info.object : info.index;
    state.hover = i;
    meta(i).then((m) => {
      if (state.hover !== i) return;
      const t = D.topicById.get(D.topic[i]);
      const badges = [D.flags[i] & FLAG.rising ? 'Rising star' : '', D.flags[i] & FLAG.landmark ? 'Landmark' : '',
                      D.flags[i] & FLAG.selfpub ? 'Self-published' : ''].filter(Boolean).join(' · ');
      tip.innerHTML = `<div class="t">${esc(m[0])}</div>
        <div class="m">${m[1]} · ${fmt(m[4])} citations · ${pctText(D.pct[i] / 255)}</div>
        <div class="m">${esc(m[2])}${m[3] ? ' — ' + esc(m[3]) : ''}</div>
        <div class="m">${esc(t ? t.label : '')}${badges ? ' · ' + badges : ''}</div>`;
      tip.hidden = false;
    });
  }

  function momentumText(m) {
    if (m == null) return ['—', 'too new to measure'];
    if (m >= 1.05) return [`${m.toFixed(1)}×`, 'faster growth than the field'];
    if (m <= 0.95) return [`${m.toFixed(1)}×`, 'losing share of the field'];
    return ['≈1×', 'growing with the field'];
  }

  function openPanel(html) { $('panelBody').innerHTML = html; $('panel').hidden = false; }

  function showTopic(t) {
    const c = D.continents[t.continent], [mv, ml] = momentumText(t.momentum);
    const pill = { hot: '<span class="pill hot">Hot</span>', hot_but_uncited: '<span class="pill hot">Hot but little cited</span>',
      cooling: '<span class="pill">Cooling</span>', mature_influential: '<span class="pill">Mature &amp; influential</span>',
      suspect: '<span class="pill warn">Suspect: paper-mill-like</span>' }[t.flag] || '';
    openPanel(`<div class="kicker">${esc(c ? c.label : '')}</div><h3>${esc(t.label)}</h3>${pill}
      <div class="stats">
        <div class="stat"><b>${fmt(t.size)}</b><span>papers since ${t.first_year}</span></div>
        <div class="stat"><b>${mv}</b><span>${ml} (2026 vs 2025)</span></div>
        <div class="stat"><b>${Math.round(t.mean_pct * 100)}</b><span>average citation percentile</span></div>
        <div class="stat"><b>${Math.round(t.selfpub_share * 100)}%</b><span>self-published</span></div>
      </div>
      <div class="kicker">Keywords</div><p>${t.terms.map(esc).join(', ')}</p>
      <div class="kicker">Representative papers</div><ol>${t.rep_titles.map((r) => `<li>${esc(r)}</li>`).join('')}</ol>
      <p class="hint">Rising stars in this topic: ${t.rising_stars}. Main OpenAlex field: ${esc(t.dominant_subfield)}.</p>`);
  }

  function showPaper(i) {
    state.pinned = i; render();
    meta(i).then((m) => {
      const t = D.topicById.get(D.topic[i]);
      const link = m[5] ? `https://doi.org/${m[5]}` : `https://openalex.org/${m[6]}`;
      openPanel(`<div class="kicker">Paper</div><h3>${esc(m[0])}</h3>
        <p>${esc(m[2])}<br><span class="hint">${esc(m[3])}</span></p>
        <div class="stats">
          <div class="stat"><b>${m[1]}</b><span>published</span></div>
          <div class="stat"><b>${fmt(m[4])}</b><span>citations (${pctText(D.pct[i] / 255)})</span></div>
        </div>
        ${D.flags[i] & FLAG.rising ? '<span class="pill hot">Rising star</span>' : ''}
        ${D.flags[i] & FLAG.landmark ? '<span class="pill">Landmark</span>' : ''}
        ${D.flags[i] & FLAG.selfpub ? '<span class="pill warn">Self-published</span>' : ''}
        <p><a href="${link}" target="_blank" rel="noopener">Open paper ↗</a></p>
        ${t ? `<div class="kicker">Topic</div><p><a href="#" id="toTopic">${esc(t.label)}</a></p>` : ''}`);
      const a = $('toTopic'); if (a) a.onclick = (e) => { e.preventDefault(); showTopic(t); };
    });
  }

  function flyTo(x, y, dz) {
    viewState = { ...viewState, target: [x, y, 0], zoom: z0 + dz, transitionDuration: 900,
                  transitionInterpolator: new deck.LinearInterpolator(['target', 'zoom']) };
    deckgl.setProps({ viewState }); render();
  }

  // ------------------------------------------------------------------ search
  let allMetaLoaded = false;
  function search(qs) {
    const box = $('results'); qs = qs.trim().toLowerCase();
    if (qs.length < 2) { box.innerHTML = ''; return; }
    const tops = D.topics.filter((t) => t.label.toLowerCase().includes(qs) || t.terms.some((w) => w.includes(qs)))
      .sort((a, b) => b.size - a.size).slice(0, 6);
    let html = tops.length ? '<div class="group">Topics</div>' + tops.map((t) =>
      `<div class="item" data-topic="${t.topic}">${esc(t.label)}<small>${fmt(t.size)} papers</small></div>`).join('') : '';
    if (allMetaLoaded) {
      const hits = [];
      metaCache.forEach((p, c) => p.then((rows) => rows.forEach((r, j) => {
        if (r[0].toLowerCase().includes(qs)) hits.push([D.inv[c * D.manifest.meta_chunk + j], r]);
      })));
      Promise.all([...metaCache.values()]).then(() => {
        hits.sort((a, b) => b[1][4] - a[1][4]);
        const ph = hits.slice(0, 12).map(([i, r]) =>
          `<div class="item" data-paper="${i}">${esc(r[0])}<small>${r[1]} · ${fmt(r[4])} citations</small></div>`).join('');
        box.innerHTML = html + (ph ? `<div class="group">Papers (${fmt(hits.length)} matches)</div>` + ph : '<div class="group">No paper titles match</div>');
      });
    } else {
      box.innerHTML = html + '<button id="loadTitles">Also search paper titles (downloads ~30 MB once)</button>';
      $('loadTitles').onclick = () => { $('loadTitles').textContent = 'Loading titles…';
        loadAllMeta().then(() => { allMetaLoaded = true; search($('search').value); }); };
    }
  }
  $('results').addEventListener('click', (e) => {
    const it = e.target.closest('.item'); if (!it) return;
    if (it.dataset.topic) { const t = D.topicById.get(+it.dataset.topic); flyTo(t.x * S, t.y * S, 2.2); showTopic(t); }
    if (it.dataset.paper) { const i = +it.dataset.paper; flyTo(D.position[i * 2], D.position[i * 2 + 1], 3.2); showPaper(i); }
  });

  // ------------------------------------------------------------------ UI wiring
  function updateTimeLabel() {
    const shown = D.cum[state.q];
    $('timeLabel').innerHTML = state.q >= D.qmax ? `<b>All time</b> · ${fmt(shown)} papers`
      : `up to <b>${qLabel(state.q)}</b> · ${fmt(shown)} papers`;
  }

  function buildLegend() {
    const counts = new Uint32Array(D.continents.length);
    for (let i = 0; i < D.n; i++) counts[D.continent[i]]++;
    $('legend').innerHTML = D.continents.map((c, k) => `<li data-c="${k}">
      <span class="sw" style="background:${D.hex[k]};color:${D.hex[k]}"></span>
      <span class="name">${esc(c.label)}</span><span class="n">${fmt(counts[k])}</span></li>`).join('');
    $('legend').onclick = (e) => {
      const li = e.target.closest('li'); if (!li) return;
      const k = +li.dataset.c; state.iso = state.iso === k ? -1 : k;
      document.querySelectorAll('#legend li').forEach((el) => el.classList.toggle('dim', state.iso >= 0 && +el.dataset.c !== state.iso));
      filterValues();
      const c = D.continents[k];
      if (state.iso >= 0) flyTo(c.x * S, c.y * S, 0.7); else flyTo(0, 0, 0);
    };
    const sel = $('org');
    Object.entries(D.orgs).filter(([, v]) => v.length).sort((a, b) => a[0].localeCompare(b[0]))
      .forEach(([k, v]) => sel.insertAdjacentHTML('beforeend', `<option value="${esc(k)}">${esc(k)} (${fmt(v.length)})</option>`));
  }

  function wire() {
    const onToggle = (id, key) => $(id).addEventListener('change', (e) => { state[key] = e.target.checked; filterValues(); render(); });
    onToggle('peerOnly', 'peerOnly'); onToggle('risingOnly', 'risingOnly'); onToggle('hideSuspect', 'hideSuspect');
    $('showGaps').addEventListener('change', (e) => { state.showGaps = e.target.checked; render(); });
    $('org').addEventListener('change', (e) => { state.org = e.target.value; filterValues(); render(); });
    $('time').addEventListener('input', (e) => { state.q = +e.target.value; hideTip(); updateTimeLabel(); render(); });
    let timer = 0;
    $('play').addEventListener('click', () => {
      if (state.playing) { state.playing = false; clearInterval(timer); $('play').textContent = '▶'; render(); return; }
      state.playing = true; $('play').textContent = '❚❚';
      if (state.q >= D.qmax) state.q = D.qmin;
      timer = setInterval(() => {
        state.q += 1; $('time').value = state.q; updateTimeLabel();
        if (state.q >= D.qmax) { state.playing = false; clearInterval(timer); $('play').textContent = '▶'; }
        render();
      }, 420);
    });
    $('panelClose').onclick = () => { $('panel').hidden = true; state.pinned = -1; render(); };
    let deb = 0; $('search').addEventListener('input', (e) => { clearTimeout(deb); deb = setTimeout(() => search(e.target.value), 200); });
  }


  // ------------------------------------------------------------------ film mode (for recording videos)
  const MILESTONES = {                // quarter index (2000 Q1 = 0) -> caption
    69: 'Jun 2017 · The Transformer paper, “Attention Is All You Need”',
    81: 'May 2020 · GPT-3 shows few-shot learning',
    91: 'Nov 2022 · ChatGPT launches',
    92: 'Mar 2023 · GPT-4 is released',
  };
  const FILM_TOP = 78, FILM_BOTTOM = 160;           // room for the title above and the counter below

  function filmBox() {
    const W = window.innerWidth, H = window.innerHeight, m = 12;
    const aspect = FILM_PARAM === 'square' ? 1 : FILM_PARAM === 'vertical' ? 0.8 : 0;
    if (!aspect) return { x: 0, y: 0, w: W, h: H };
    const h = Math.min(H - 2 * m, (W - 2 * m) / aspect), w = h * aspect;
    return { x: (W - w) / 2, y: (H - h) / 2, w, h };
  }

  function setupFilmPage() {
    const b = filmBox();
    document.head.insertAdjacentHTML('beforeend', `<style>
      #sidebar, #timebar, #panel, #tooltip { display: none !important; }
      #map { inset: auto; left: ${b.x}px; top: ${b.y}px; width: ${b.w}px; height: ${b.h}px; }
      #title { top: ${b.y + 20}px; left: ${b.x + b.w / 2}px; }
      #title h1 { font-size: ${Math.round(Math.min(30, b.w / 26))}px; }
      #filmFrame { position: absolute; left: ${b.x - 1}px; top: ${b.y - 1}px; width: ${b.w + 2}px; height: ${b.h + 2}px;
        border: 1px solid rgba(150,175,220,0.10); pointer-events: none; display: ${FILM_PARAM ? 'block' : 'none'}; }
      #filmCounter { position: absolute; left: ${b.x}px; width: ${b.w}px; top: ${b.y + b.h - FILM_BOTTOM + 6}px;
        text-align: center; pointer-events: none; text-shadow: 0 0 18px #000; }
      #filmYear { font-size: ${Math.round(Math.min(64, b.w / 13))}px; font-weight: 200; letter-spacing: 0.08em; color: #f2f5ff;
        line-height: 1; font-variant-numeric: tabular-nums; }
      #filmCount { margin-top: 6px; font-size: ${Math.round(Math.min(18, b.w / 46))}px; color: #aab6d0; letter-spacing: 0.04em;
        font-variant-numeric: tabular-nums; }
      #filmCaption { position: absolute; left: ${b.x}px; width: ${b.w}px; top: ${b.y + b.h - FILM_BOTTOM - 30}px; text-align: center;
        font-size: ${Math.round(Math.min(17, b.w / 50))}px; color: #ffe2a8; opacity: 0; transition: opacity 0.5s;
        pointer-events: none; text-shadow: 0 0 12px #000; padding: 0 16px; }
      #filmCaption.on { opacity: 1; }
      #filmUrl { margin-top: 10px; font-size: ${Math.round(Math.min(14, b.w / 60))}px; color: #8fb8ff; opacity: 0;
        transition: opacity 1.2s; }
      #filmUrl.on { opacity: 1; }
      #filmHint { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
        background: rgba(5,7,13,0.55); color: #d7e0f0; font-size: 15px; letter-spacing: 0.05em; cursor: pointer; z-index: 5; }
    </style>`);
    document.body.insertAdjacentHTML('beforeend', `
      <div id="filmFrame"></div>
      <div id="filmCaption"></div>
      <div id="filmCounter"><div id="filmYear"></div><div id="filmCount"></div>
        <div id="filmUrl">ravishukla1112.github.io/llm-universe</div></div>
      <div id="filmHint">Click or press Space to start · Space pauses · R restarts</div>`);
    return b;
  }

  function startFilm() {
    const step = (q) => (MILESTONES[q] ? 1600 : q < 92 ? 170 : 650);   // quick through the quiet years, slow from 2023
    let timer = 0, shownCount = 0, raf = 0, started = false;
    const setCount = (to, ms) => {                                       // counter rolls smoothly to the new total
      cancelAnimationFrame(raf);
      const from = shownCount, t0 = performance.now();
      const tick = (t) => {
        const k = Math.min(1, (t - t0) / ms); shownCount = Math.round(from + (to - from) * (1 - Math.pow(1 - k, 3)));
        $('filmCount').textContent = `${fmt(shownCount)} papers`;
        if (k < 1) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    };
    const show = (q, ms) => {
      state.q = q; render();
      $('filmYear').textContent = 2000 + Math.floor(q / 4);
      setCount(D.cum[q], Math.max(120, ms * 0.9));
      const cap = MILESTONES[q], el = $('filmCaption');
      if (cap) { el.textContent = cap; el.classList.add('on'); } else el.classList.remove('on');
    };
    const finish = () => {
      state.playing = false; render();
      $('filmCaption').classList.remove('on');
      $('filmYear').textContent = 'All time';
      const t0 = performance.now();
      const fade = (t) => { state.labelAlpha = Math.min(1, (t - t0) / 1500); render(); if (state.labelAlpha < 1) requestAnimationFrame(fade); };
      requestAnimationFrame(fade);
      setTimeout(() => $('filmUrl').classList.add('on'), 900);
    };
    const next = () => {
      if (state.q >= D.qmax) { finish(); return; }
      const q = state.q + 1, ms = step(q);
      show(q, ms);
      timer = setTimeout(next, ms);
    };
    const reset = () => {
      clearTimeout(timer); state.playing = false; state.labelAlpha = 0;
      $('filmUrl').classList.remove('on'); shownCount = 0;
      show(D.qmin, 600);
    };
    const play = () => {
      $('filmHint').style.display = 'none'; document.body.style.cursor = 'none';
      if (!started) { started = true; state.playing = true; timer = setTimeout(next, 1400); return; }  // brief hold on 2017
      if (state.q >= D.qmax) { reset(); started = true; state.playing = true; timer = setTimeout(next, 1400); return; }
      if (state.playing) { state.playing = false; clearTimeout(timer); render(); }
      else { state.playing = true; next(); }
    };
    reset();
    $('filmHint').addEventListener('click', play);
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space') { e.preventDefault(); play(); }
      if (e.key === 'r' || e.key === 'R') { reset(); started = false; $('filmHint').style.display = 'flex'; }
    });
  }

  // ------------------------------------------------------------------ start
  load().then(() => {
    filterValues();
    let target = [0, 0, 0];
    if (FILM) {
      const b = setupFilmPage();
      z0 = Math.log2(Math.min(b.w - 30, b.h - FILM_TOP - FILM_BOTTOM - 30) / (1.7 * S));
      target[1] = -(FILM_BOTTOM - FILM_TOP) / 2 / Math.pow(2, z0);      // centre the map between title and counter
      const px = Math.pow(2, z0), m = 10;
      D.labelBounds = [target[0] - (b.w / 2 - m) / px, target[1] - (b.h / 2 - FILM_BOTTOM - 4) / px,
                       target[0] + (b.w / 2 - m) / px, target[1] + (b.h / 2 - FILM_TOP) / px];
      state.labelAlpha = 0;
    } else {
      z0 = Math.log2(Math.min(window.innerWidth - 320, window.innerHeight) / (2.15 * S));
    }
    placeContinentLabels();
    viewState = { target, zoom: z0, minZoom: z0 - 1, maxZoom: z0 + 7 };
    deckgl = new deck.Deck({
      parent: $('map'), views: new deck.OrthographicView({ flipY: false }), viewState,
      controller: FILM ? false : { inertia: true, scrollZoom: { speed: 0.02, smooth: true } },
      onViewStateChange: ({ viewState: vs }) => {
        const zoomed = !viewState || Math.abs(vs.zoom - viewState.zoom) > 1e-3;
        viewState = vs; deckgl.setProps({ viewState });
        if (zoomed) render();
      },
      onHover: FILM ? null : showTooltip,
      onClick: (info) => {
        hideTip();
        if (!info.picked) return;
        const id = info.layer.id;
        if (id === 'topics') showTopic(info.object);
        else if (id === 'landmarks') showPaper(info.object.i);
        else if (id === 'org') showPaper(info.object);
        else if (id === 'points') showPaper(info.index);
      },
      getCursor: ({ isHovering, isDragging }) => (FILM ? 'none' : isDragging ? 'grabbing' : isHovering ? 'pointer' : 'grab'),
      layers: [],
    });
    $('subtitle').textContent = `${fmt(D.n)} papers on large language models · ${D.topics.length} topics · ${D.continents.length} continents`;
    buildLegend(); wire(); updateTimeLabel(); render();
    if (FILM) startFilm();
    $('loading').classList.add('gone');
    window.__universeReady = true;
    window.__universe = { flyTo, z0: () => z0, deck: deckgl, D };            // handy for testing / deep links
  }).catch((err) => {
    $('loading').textContent = 'Could not load data/ — ' + err.message + ' (serve this folder over http, not file://)';
    console.error(err);
  });
})();
