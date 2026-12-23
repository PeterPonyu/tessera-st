/* The page: draws the mosaic around the inscription, turns the stones when the rounds change, shows what one stone averages,
   and draws the two maps with their curves. */
(() => {
'use strict';
const M = Mosaic, { S, K, ROUNDS, cells, tiles } = M, { sin, cos, min, max, abs, round, floor, hypot, PI } = Math;
const $ = (q) => document.querySelector(q), $$ = (q) => [...document.querySelectorAll(q)], pick = (a) => a[floor(Math.random() * a.length)];
const floorBox = $('.floor'), stones = $('.stones'), over = $('.over'), plate = $('.plate'), pin = $('.pin'), range = $('#n'), calm = matchMedia('(prefers-reduced-motion: reduce)');
const NAMES = ['gold', 'red', 'blue', 'green', 'sky-blue', 'violet'], WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six'];
let n = +range.value, by = 'groups', D = 1, s = 1, X0 = 0, Y0 = 0, w = 0, h = 0, col = {}, shown = [], at = -1, frame = 0;

const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim(), rgb = (x) => [1, 3, 5].map((i) => parseInt(x.slice(i, i + 2), 16)), mix = (a, b, t) => a.map((v, i) => round(v + (b[i] - v) * t));
const shade = (c, v, k = .15) => `rgb(${v > 0 ? mix(c, [255, 255, 255], v * k) : mix(c, [6, 8, 30], -v * k)})`;
const colours = () => { col = { c: Array.from({ length: K }, (_, k) => rgb(css('--c' + k))), grout: css('--grout'), page: css('--page'), ink: css('--ink'), ground: rgb(css('--ground')) }; };
const label = (i, m = n) => (by === 'groups' ? M.groups[m] : M[by])[i];
const poly = (g, P) => { g.beginPath(); P.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.closePath(); };
const grow = (t, k, flat = 1) => t.P.map(([x, y]) => { const l = hypot(x - t.x, y - t.y) || 1; return [t.x + (x - t.x) * (1 + k / l) * flat, t.y + (y - t.y) * (1 + k / l)]; });
function stone(g, t, c, P = t.P) { poly(g, P); g.fillStyle = c; g.fill(); g.beginPath(); g.moveTo(...P[P.length - 1]); g.lineTo(...P[0]); g.lineTo(...P[1]); g.lineWidth = 1.1; g.strokeStyle = 'rgba(255,255,255,.3)'; g.stroke(); }
const fit = (c, a, b) => { c.width = round(a * D); c.height = round(b * D); c.style.height = b + 'px'; return c.getContext('2d'); }, place = (g) => g.setTransform(D * s, 0, 0, D * s, -X0 * s * D, -Y0 * s * D);

/* the floor */
function lay() {
  D = min(3, devicePixelRatio || 1); w = floorBox.clientWidth; const wide = innerWidth >= 900; floorBox.style.height = floorBox.style.paddingBottom = '';
  if (wide) { h = max(w * M.H / M.W, plate.offsetHeight + 96); s = max(w / M.W, h / M.H); X0 = M.W - w / s; Y0 = 0; floorBox.style.height = h + 'px'; } else { s = w < 600 ? .86 : .8; h = round((w < 600 ? 430 : 560) * s); X0 = max(0, 1010 - w / s * .6); Y0 = 14; floorBox.style.paddingBottom = h + 'px'; }
  const g = fit(stones, w, h); fit(over, w, h); g.fillStyle = col.grout; g.fillRect(0, 0, stones.width, stones.height); place(g);
  shown = cells.map((c) => label(c.i)); for (const t of tiles) if (t.x > X0 - S && t.x < X0 + w / s + S && t.y > Y0 - S && t.y < Y0 + h / s + S) t.r < 0 ? stone(g, t, shade(col.ground, t.v, .05)) : stone(g, t, shade(col.c[shown[t.i]], t.v));
  if (wide) rimOfPlate(g); if (at < 0) at = M.around(X0 + w / s * (wide ? .7 : .3), Y0 + h / s * (wide ? .52 : .6), S * 1.5)[0].i; look();
}
const handle = (g, e, m, o) => { g.beginPath(); g.moveTo(e, m - 34); g.lineTo(e + o * 40, m - 72); g.lineTo(e + o * 40, m + 72); g.lineTo(e, m + 34); g.closePath(); };
function rimOfPlate(g) { // one course of dark stones around the inscription, and a handle on either side, as on Roman tablets
  g.setTransform(D, 0, 0, D, 0, 0); const x = plate.offsetLeft, W2 = plate.offsetWidth, H2 = plate.offsetHeight, y = (h - H2) / 2, b = 15, ink = rgb(col.ink); let q = 3; const r = () => { q = (q * 16807) % 2147483647; return q / 2147483647; };
  const bit = (P, c) => { const cx = P.reduce((a, p) => a + p[0], 0) / P.length, cy = P.reduce((a, p) => a + p[1], 0) / P.length, t = { x: cx, y: cy, P }; stone(g, t, c, grow(t, -1.5)); };
  g.fillStyle = col.page; for (const o of [-1, 1]) { const e = o < 0 ? x - b : x + W2 + b, m = y + H2 / 2; handle(g, e, m, o); g.fill(); for (let i = 0; i < 2; i++) for (let k = 0; k < 5; k++) { const f = (u, v) => [e + o * (3 + u * 34), m + (v - .5) * (58 + u * 70)]; bit([f(i / 2, k / 5), f((i + 1) / 2, k / 5), f((i + 1) / 2, (k + 1) / 5), f(i / 2, (k + 1) / 5)], shade(ink, r() * 2 - 1, .16)); } } g.fillStyle = col.page; g.fillRect(x - b - 3, y - b - 3, W2 + 2 * b + 6, H2 + 2 * b + 6);
  const run = (x0, y0, L, up) => { const k = round(L / 17); for (let i = 0; i < k; i++) { const a = L * i / k, z = L * (i + 1) / k; bit(up ? [[x0, y0 + a], [x0 + b, y0 + a], [x0 + b, y0 + z], [x0, y0 + z]] : [[x0 + a, y0], [x0 + z, y0], [x0 + z, y0 + b], [x0 + a, y0 + b]], shade(ink, r() * 2 - 1, .16)); } };
  run(x - b, y - b, W2 + 2 * b, 0); run(x - b, y + H2, W2 + 2 * b, 0); run(x - b, y, H2, 1); run(x + W2, y, H2, 1);
}
function turn() { // stones that change their group are turned over, one after the other
  cancelAnimationFrame(frame); const g = stones.getContext('2d'), old = shown, now = cells.map((c) => label(c.i)), wide = innerWidth >= 900, x1 = wide ? plate.offsetLeft - 60 : 0, x2 = wide ? plate.offsetLeft + plate.offsetWidth + 60 : 0, y1 = plate.offsetTop, H2 = plate.offsetHeight;
  const go = cells.filter((c) => old[c.i] !== now[c.i] && c.x > X0 - S && c.x < X0 + w / s + S && c.y < Y0 + h / s + S && c.y > Y0 - S).map((c) => ({ c, a: old[c.i], b: now[c.i], d: Math.random() * 260 })); shown = now; const t0 = performance.now(), quick = calm.matches; place(g);
  const step = (t) => { let left = false; g.save(); if (wide) { g.setTransform(D, 0, 0, D, 0, 0); g.beginPath(); g.rect(0, 0, w, h); const top = (h - H2) / 2 - 18, m = h / 2; g.rect(x1 + 45, top + 3, x2 - x1 - 90, H2 + 30); for (const o of [-1, 1]) { const e = o < 0 ? x1 + 45 : x2 - 45; g.moveTo(e, m - 34); g.lineTo(e + o * 40, m - 72); g.lineTo(e + o * 40, m + 72); g.lineTo(e, m + 34); g.closePath(); } g.clip('evenodd'); place(g); }
    for (const o of go) { const u = quick ? 1 : (t - t0 - o.d) / 300; if (u < 0) { left = true; continue; } if (o.end) continue; const k = min(1, u), c = o.c; poly(g, grow(c, 1)); g.fillStyle = col.grout; g.fill(); stone(g, c, shade(col.c[k < .5 ? o.a : o.b], c.v), k < 1 ? grow(c, 0, abs(cos(k * PI)) || .05) : c.P); if (k < 1) left = true; else o.end = true; }
    g.restore(); if (left) frame = requestAnimationFrame(step); }; step(t0 + (quick ? 1e4 : 0)); if (!quick) frame = requestAnimationFrame(step);
}

/* one stone and what its average takes in */
function look() {
  const g = over.getContext('2d'), c = cells[at]; g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, over.width, over.height); place(g); const R = M.reach(at, n), top = max(...R.values()), T = [...R].map(([i, p]) => [cells[i], p]); g.lineJoin = 'round';
  for (const [k, l] of [[9.5, col.ink], [4.5, col.page]]) { g.strokeStyle = g.fillStyle = l; g.lineWidth = k; for (const [t] of T) { poly(g, grow(t, 1.2)); g.fill(); g.stroke(); } }
  for (const [t, p] of T) stone(g, t, shade(col.c[M.types[t.i]], t.v), grow(t, -(1 - max(.3, Math.sqrt(p / top))) * S * .5)); g.lineWidth = 2.4; g.strokeStyle = col.ink; poly(g, grow(c, 1.6)); g.stroke();
  pin.style.transform = `translate(${(c.x - X0) * s}px,${(innerWidth >= 900 ? 0 : plate.offsetHeight) + (c.y - Y0) * s}px)`;
  const sum = new Float64Array(K); for (const [t, p] of T) sum[M.types[t.i]] += p; const order = [...sum.keys()].filter((k) => sum[k] > 0).sort((a, b) => sum[b] - sum[a]), N = 28, take = order.map((k) => floor(sum[k] * N)); let rest = N - take.reduce((a, b) => a + b, 0); order.map((k, i) => [sum[k] * N % 1, i]).sort((a, b) => b[0] - a[0]).forEach(([, i]) => { if (rest-- > 0) take[i]++; });
  $('.strip').innerHTML = n ? order.map((k, i) => `<i style="--c:var(--c${k})"></i>`.repeat(take[i])).join('') : `<i style="--c:var(--c${order[0]})"></i>`;
  $('#seen').textContent = n ? `The average of the outlined stone takes in ${T.length} stones. Their cell types, by weight:` : `Without averaging, the outlined stone stands for itself, a ${NAMES[order[0]]} cell:`; pin.setAttribute('aria-valuetext', '');
}
const where = (e) => { const r = stones.getBoundingClientRect(); return [(e.clientX - r.left) / s + X0, (e.clientY - r.top) / s + Y0]; };
const near = (x, y) => { let b = S * 1.6, i = -1; for (const c of M.around(x, y, b)) { const d = hypot(c.x - x, c.y - y); if (d < b) { b = d; i = c.i; } } if (i >= 0 && i !== at) { at = i; look(); } };
over.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') near(...where(e)); }); over.addEventListener('click', (e) => near(...where(e)));
pin.addEventListener('keydown', (e) => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]; if (!d) return; e.preventDefault(); const c = cells[at]; let b = 0, i = -1; for (const j of c.near) { const o = cells[j], l = hypot(o.x - c.x, o.y - c.y); if (!l) continue; const v = ((o.x - c.x) * d[0] + (o.y - c.y) * d[1]) / l; if (v > b) { b = v; i = j; } } if (i >= 0 && b > .6) { at = i; look(); } });

const SAY = ['No averaging. The groups are the cell types, scattered through the tissue.', 'Each stone averages itself and the stones it touches. The layers come through.', 'The average reaches two stones far. Most single cells have sunk into their layer.'];
function state() { $('#nn').textContent = n; $('#state').textContent = SAY[n] || `The average reaches ${WORDS[n]} stones far. The groups are now the regions of the tissue, no longer its cell types.`; range.setAttribute('aria-valuetext', `${WORDS[n]} round${n === 1 ? '' : 's'}`); }
range.addEventListener('input', () => { n = +range.value; if (by !== 'groups') { by = 'groups'; $('[value=groups]').checked = true; } state(); turn(); look(); curves(); });
$$('[name=by]').forEach((r) => r.addEventListener('change', () => { by = r.value; turn(); }));

/* two maps of the same tissue: stones with the same label are joined */
function maps() { $$('.map').forEach((c) => {
  const L = M[c.dataset.by], a = c.clientWidth, z = a < 480 ? .8 : a / 700, b = round(330 * z), x0 = 850, y0 = 108, g = fit(c, a, b); g.setTransform(D * z, 0, 0, D * z, -x0 * z * D, -y0 * z * D); g.fillStyle = col.grout; g.fillRect(x0, y0, a / z, b / z); const T = tiles.filter((t) => t.x > x0 - S && t.x < x0 + a / z + S && t.y > y0 - S && t.y < y0 + b / z + S), big = new Map(T.map((t) => [t, grow(t, 2.5)]));
  for (const k of [8, 0]) for (const t of T) { poly(g, k ? grow(t, k) : big.get(t)); g.fillStyle = t.r < 0 ? shade(col.ground, 0) : `rgb(${col.c[L[t.i]]})`; g.fill(); } g.fillStyle = g.strokeStyle = col.page; g.lineWidth = 1.5; g.lineJoin = 'round';
  for (const t of T) for (const u of T) if (t !== u && t.i >= 0 && (u.i === undefined || u.i > t.i) && hypot(t.x - u.x, t.y - u.y) < S * 2.1 && (u.r < 0 || L[t.i] !== L[u.i])) { let P = big.get(t); const Q = big.get(u); let area = 0; Q.forEach((p, i) => { const q = Q[(i + 1) % Q.length]; area += p[0] * q[1] - q[0] * p[1]; }); const o = area > 0 ? 1 : -1; for (let i = 0; i < Q.length && P.length > 2; i++) { const p = Q[i], q = Q[(i + 1) % Q.length], nx = (q[1] - p[1]) * o, ny = -(q[0] - p[0]) * o; P = M.cut(P, nx, ny, nx * p[0] + ny * p[1]); } if (P.length > 2) { poly(g, P); g.fill(); g.stroke(); } }
}); }

/* the curves */
const same = {}; for (const m of ['regions', 'types']) { const L = M[m], p = new Float64Array(K), hit = new Float64Array(16), all = new Float64Array(16); for (const v of L) p[v] += 1 / L.length; const chance = p.reduce((a, v) => a + v * v, 0); for (let i = 0; i < cells.length; i += 5) for (const o of M.around(cells[i].x, cells[i].y, S * 14.5)) { const d = round(hypot(o.x - cells[i].x, o.y - cells[i].y) / S); if (o.i !== i && d < 15) { all[d]++; if (L[o.i] === L[i]) hit[d]++; } } same[m] = Array.from({ length: 15 }, (_, d) => (d ? (hit[d] / all[d] - chance) / (1 - chance) : 1)); }
function chart(svg, A, B, step, name, mark, most, ends) {
  const W2 = svg.clientWidth || svg.parentNode.clientWidth, H2 = 250, l = 78, r = 14, t = 16, b = 46, X = (i) => l + (W2 - l - r) * i / (A.length - 1), Y = (v) => t + (H2 - t - b) * (1 - max(0, v)), line = (P, c) => `<polyline class="ln ${c}" points="${P.map((v, i) => X(i).toFixed(1) + ',' + Y(v).toFixed(1)).join(' ')}"/>`; svg.setAttribute('viewBox', `0 0 ${W2} ${H2}`); svg.setAttribute('height', H2);
  let o = `<path class="ax" d="M${l} ${Y(0)}H${W2 - r}M${l} ${Y(1)}H${W2 - r}"/><text x="${l - 10}" y="${Y(1) + 5}" text-anchor="end">${most}</text><text x="${l - 10}" y="${Y(0) + 5}" text-anchor="end">chance</text>`;
  for (let i = 0; i < A.length; i += step) o += `<path class="ax" d="M${X(i)} ${Y(0)}v6"/><text x="${X(i)}" y="${Y(0) + 24}" text-anchor="middle">${i}</text>`; o += `<text x="${W2 - r}" y="${H2 - 1}" text-anchor="end">${name}</text>`; if (mark >= 0) o += `<path class="now" d="M${X(mark)} ${Y(1)}V${Y(0)}"/>`;
  svg.innerHTML = o + line(A, '') + line(B, 'ty') + ends(X, Y);
}
function curves() {
  const A = M.withRegions, B = M.withTypes; chart($('#c1'), A, B, 1, 'rounds of averaging', n, 'identical', (X, Y) => `<text x="${X(6)}" y="${Y(A[6]) - 12}" text-anchor="end">with the map of regions</text><text x="${X(6)}" y="${Y(B[6]) - 12}" text-anchor="end">with the map of cell types</text>`); $('#c1').setAttribute('aria-label', 'Line chart. With more rounds of averaging, the agreement with the map of regions rises from low to high, and the agreement with the map of cell types falls from high to low.');
  const P = same.regions, Q = same.types; chart($('#c2'), P, Q, 2, 'distance between two cells, in stones', -1, 'always', (X, Y) => `<text x="${X(3) + 14}" y="${Y(P[3]) - 8}">regions</text><text x="${X(1) + 12}" y="${Y(Q[1]) - 14}">cell types</text>`); $('#c2').setAttribute('aria-label', 'Line chart. On the map of regions, close cells mostly carry the same label and the likeness fades over about ten stones. On the map of cell types it is low even between neighbours.');
}

/* six stones around one, with links as wide as their weight */
$$('.knot').forEach((g) => { const W3 = g.dataset.w.split(',').map(Number), c = ['#f5b726', '#e8515c', '#48cdf2', '#3fc07c', '#d08be6', '#f5b726'], sq = (x, y, r, a) => [0, 1, 2, 3].map((i) => { const u = a + i * PI / 2 + PI / 4; return `${(x + r * cos(u)).toFixed(1)},${(y + r * sin(u)).toFixed(1)}`; }).join(' '); let o = '', q = ''; W3.forEach((v, i) => { const u = i * PI / 3 - PI / 2 + .25, x = 130 + 84 * cos(u), y = 96 + 72 * sin(u); o += `<path d="M130 96L${x.toFixed(1)} ${y.toFixed(1)}" stroke="${W3[0] === W3[1] ? '#fff' : '#f5b726'}" stroke-width="${v * 4}"/>`; q += `<polygon points="${sq(x, y, 23, u)}" fill="${c[i]}"/>`; }); g.innerHTML = `${o}${q}<polygon points="${sq(130, 96, 30, .2)}" fill="#fff"/><text x="130" y="104" text-anchor="middle" font-size="25" font-style="italic" fill="#10163a" font-family="Georgia,serif">i</text>`; });

function all() { colours(); state(); lay(); maps(); curves(); }
all(); document.fonts?.ready.then(() => { lay(); }); let last = innerWidth, wait = 0; addEventListener('resize', () => { if (innerWidth === last) return; last = innerWidth; clearTimeout(wait); wait = setTimeout(() => { at = -1; all(); }, 120); }); addEventListener('zf-theme', all); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', all);
$$('[data-copy]').forEach((b) => b.addEventListener('click', async () => { const o = document.getElementById(b.dataset.copy); try { await navigator.clipboard.writeText(o.textContent.trim()); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren(o); b.textContent = 'Selected'; } setTimeout(() => { b.textContent = 'Copy'; }, 2000); }));
})();
