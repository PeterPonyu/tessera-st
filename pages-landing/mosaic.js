/* A made-up tissue laid as a mosaic: every stone is one cell with a type, a region and a noisy profile of eight genes.
   Averaging each profile with those of the touching stones, again and again, turns groups of cell types into groups of regions.
   Computed here, always from the same random numbers. Nothing in it is data. */
window.Mosaic = (() => {
'use strict';
const { sin, cos, PI, hypot, min, max, floor, sqrt, atan2, log } = Math, TAU = 2 * PI, W = 1600, H = 620, S = 17, K = 6, G = 8, ROUNDS = 6;
let seed = 11;
const rnd = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const nrm = () => sqrt(-2 * log(rnd() + 1e-9)) * cos(TAU * rnd());
const tiles = []; // {P: corners, x, y, r: region (-1 = ground), t: type, v: shade}

/* laying: courses run parallel to the surface of the tissue, and in rings around the islands */
const islands = [[1010, 196, 74, 62, .4], [1392, 330, 92, 70, 2], [742, 402, 64, 54, 4], [236, 430, 80, 60, 1], [1180, 500, 56, 46, 3]];
const rim = ([, , a, b, p], t) => (a * b / hypot(b * cos(t), a * sin(t))) * (1 + .07 * sin(3 * t + p) + .05 * sin(2 * t + 2 * p));
const rings = (I) => Math.round(min(I[2], I[3]) * .95 / S), away = (I, x, y) => { const t = atan2(y - I[1], x - I[0]), R = rim(I, t) * (1 + 1 / rings(I)); return [hypot(x - I[0], y - I[1]) - R, t, R]; };
const cut = (P, nx, ny, c) => { const Q = []; for (let i = 0; i < P.length; i++) { const a = P[i], b = P[(i + 1) % P.length], p = nx * a[0] + ny * a[1] - c, q = nx * b[0] + ny * b[1] - c; if (p <= 0) Q.push(a); if (p < 0 !== q < 0) { const t = p / (p - q); Q.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]); } } return Q; };
const area = (P) => { let s = 0; P.forEach((a, i) => { const b = P[(i + 1) % P.length]; s += a[0] * b[1] - b[0] * a[1]; }); return Math.abs(s) / 2; };
function lay(P, r) { let x = 0, y = 0; for (const p of P) { x += p[0]; y += p[1]; } x /= P.length; y /= P.length; tiles.push({ P: P.map(([a, b]) => { const l = hypot(a - x, b - y) || 1, k = (l - 1.05 - rnd() * .7) / l; return [x + (a - x) * k + (rnd() - .5) * .9, y + (b - y) * k + (rnd() - .5) * .9]; }), x, y, r, v: rnd() * 2 - 1 }); }
// a course along the points L (x, y), S high; closed or open
function course(L, closed, put) {
  const D = [0]; for (let i = 1; i < L.length; i++) D.push(D[i - 1] + hypot(L[i][0] - L[i - 1][0], L[i][1] - L[i - 1][1])); const len = D[D.length - 1], cuts = [closed ? 0 : -rnd() * S]; while (cuts[cuts.length - 1] < len) cuts.push(cuts[cuts.length - 1] + S * (.78 + .5 * rnd()));
  if (closed) { const n = cuts.length - 1, f = len / cuts[n]; for (let i = 0; i <= n; i++) cuts[i] *= f; }
  let k = 0; const at = (s) => { s = min(len, max(0, s)); while (k > 0 && D[k] > s) k--; while (k < D.length - 2 && D[k + 1] < s) k++; const f = (s - D[k]) / (D[k + 1] - D[k] || 1), a = L[k], b = L[k + 1], l = hypot(b[0] - a[0], b[1] - a[1]) || 1, nx = -(b[1] - a[1]) / l * S / 2, ny = (b[0] - a[0]) / l * S / 2, x = a[0] + (b[0] - a[0]) * f, y = a[1] + (b[1] - a[1]) * f; return [[x - nx, y - ny], [x + nx, y + ny]]; };
  for (let i = 1; i < cuts.length; i++) { const a = at(cuts[i - 1]), b = at(cuts[i]); if (cuts[i] - cuts[i - 1] > 4) put([a[0], b[0], b[1], a[1]]); }
}
const surface = (x) => 70 + 34 * sin(x / 210 + 2.1) + 13 * sin(x / 83 + .7);
const layer = (d, x) => { const w = 12 * sin(x / 120 + 1) + 7 * sin(x / 47); return d < 0 ? -1 : d < 84 + w ? 0 : d < 196 - w ? 1 : d < 312 + 1.4 * w ? 2 : d < 440 - w ? 3 : 4; };
const X = 24, first = Array.from({ length: W + 2 * X + 1 }, (_, i) => surface(i - X)); // one point per unit
for (const way of [1, -1]) { // downwards through the tissue, upwards through the ground
  let y = first; for (let j = 0; j < 44; j++) {
    const step = (Y, h) => Y.map((_, i) => { let m = -1e9; for (let d = -floor(h); d <= h; d++) { const v = Y[min(Y.length - 1, max(0, i + d))]; m = max(m, way * v + sqrt(h * h - d * d)); } return way * m; });
    const mid = step(y, S / 2), L = []; for (let i = 0; i < mid.length; i += 4) L.push([i - X, mid[i]]); if (Math.min(...mid) > H + S || Math.max(...mid) < -S) break;
    course(L, false, (P) => { let x = 0, q = 0; for (const p of P) { x += p[0] / 4; q += p[1] / 4; } for (const I of islands) { const [d, t, R] = away(I, x, q); if (d < 15) { P = cut(P, -cos(t), -sin(t), -(I[0] * cos(t) + I[1] * sin(t) + R)); } } if (P.length > 2 && area(P) > S * S * .2) lay(P, way > 0 ? layer((j + .5) * S, x) : -1); });
    y = step(y, S).map((_, i, a) => { let s = 0; for (let d = -5; d <= 5; d++) s += a[min(a.length - 1, max(0, i + d))]; return s / 11; });
  }
}
for (const I of islands) { // rings of stones, the outermost one still in the colours around the island
  const n = rings(I), O = Array.from({ length: 181 }, (_, i) => { const a = i / 180 * TAU, R = rim(I, a); return [R * cos(a), R * sin(a)]; }), D = [0]; for (let i = 1; i < 181; i++) D.push(D[i - 1] + hypot(O[i][0] - O[i - 1][0], O[i][1] - O[i - 1][1]));
  const at = (s, f) => { const u = (s % 1 + 1) % 1 * D[180]; let i = 0; while (D[i + 1] < u) i++; const g = (u - D[i]) / (D[i + 1] - D[i]); return [I[0] + f * (O[i][0] + (O[i + 1][0] - O[i][0]) * g), I[1] + f * (O[i][1] + (O[i + 1][1] - O[i][1]) * g)]; };
  for (let k = -1; k < n; k++) { const a = 1 - k / n, b = 1 - (k + 1) / n, m = k === n - 1 ? 3 : Math.round(D[180] * (a + b) / 2 / S / 1.04), turn = rnd(), cuts = Array.from({ length: m + 1 }, (_, i) => turn + (i + (i && i < m ? (rnd() - .5) * .34 : 0)) / m); for (let i = 0; i < m; i++) { const u = cuts[i], v = cuts[i + 1], P = b > .01 ? [at(u, a), at((u + v) / 2, a), at(v, a), at(v, b), at(u, b)] : [at(u, a), at((2 * u + v) / 3, a), at((u + 2 * v) / 3, a), at(v, a), [I[0], I[1]]], [x, y] = at((u + v) / 2, (a + b) / 2); lay(P, k < 0 ? layer(y - surface(x), x) : 5); } }
}

/* the cells: each region has its own mixture of the six types */
const MIX = [[.56, .08, .1, .1, .06, .1], [.12, .56, .06, .08, .1, .08], [.06, .1, .54, .06, .16, .08], [.08, .06, .12, .56, .08, .1], [.1, .14, .06, .1, .54, .06], [.06, .08, .12, .08, .08, .58]];
const cells = tiles.filter((t) => t.r >= 0), N = cells.length, sig = Array.from({ length: K }, (_, k) => Array.from({ length: G }, (_, g) => (g === k ? 1.5 : 0) + (g >= K ? nrm() * .5 : 0)));
for (const c of cells) { let u = rnd(), k = 0; while (k < K - 1 && (u -= MIX[c.r][k]) > 0) k++; c.t = k; }
const bins = new Map(); cells.forEach((c, i) => { c.i = i; const q = floor(c.x / 40) * 100 + floor(c.y / 40) + 5; (bins.get(q) || bins.set(q, []).get(q)).push(c); });
const around = (x, y, r) => { const o = []; for (let a = floor((x - r) / 40); a <= floor((x + r) / 40); a++) for (let b = floor((y - r) / 40); b <= floor((y + r) / 40); b++) for (const c of bins.get(a * 100 + b + 5) || []) if (hypot(c.x - x, c.y - y) < r) o.push(c); return o; };
for (const c of cells) c.near = around(c.x, c.y, S * 1.58).map((n) => n.i); // the stone itself and those that touch it

/* rounds of averaging, and k-means on what is left; each round starts from the groups of the one before, so colours stay in place */
let Z = Float64Array.from({ length: N * G }, (_, i) => sig[cells[floor(i / G)].t][i % G] + nrm() * .47), lab = Uint8Array.from(cells, (c) => c.t); const groups = [];
for (let n = 0; n <= ROUNDS; n++) {
  if (n) { const Y = new Float64Array(N * G); for (const c of cells) { for (const j of c.near) for (let g = 0; g < G; g++) Y[c.i * G + g] += Z[j * G + g]; for (let g = 0; g < G; g++) Y[c.i * G + g] /= c.near.length; } Z = Y; }
  lab = lab.slice(); for (let turn = 0; turn < 14; turn++) {
    const M = new Float64Array(K * G), m = new Float64Array(K); for (let i = 0; i < N; i++) { m[lab[i]]++; for (let g = 0; g < G; g++) M[lab[i] * G + g] += Z[i * G + g]; } let moved = 0;
    for (let i = 0; i < N; i++) { let b = 0, best = 1e9; for (let k = 0; k < K; k++) { let d = 0; for (let g = 0; g < G; g++) d += (Z[i * G + g] - M[k * G + g] / (m[k] || 1)) ** 2; if (d < best) { best = d; b = k; } } if (b !== lab[i]) { lab[i] = b; moved++; } } if (moved < 9) break;
  }
  groups.push(lab);
}
const two = (n) => n * (n - 1) / 2, agree = (A, B) => { const T = Array.from({ length: K }, () => new Float64Array(K)), a = new Float64Array(K), b = new Float64Array(K); let s = 0, p = 0, q = 0; for (let i = 0; i < N; i++) { T[A[i]][B[i]]++; a[A[i]]++; b[B[i]]++; } for (const r of T) for (const v of r) s += two(v); for (const v of a) p += two(v); for (const v of b) q += two(v); const e = p * q / two(N); return (s - e) / ((p + q) / 2 - e); }; // the adjusted Rand index
const types = Uint8Array.from(cells, (c) => c.t), regions = Uint8Array.from(cells, (c) => c.r);
const reach = (i, n) => { let w = new Map([[i, 1]]); for (let k = 0; k < n; k++) { const v = new Map(); for (const [a, p] of w) for (const j of cells[a].near) v.set(j, (v.get(j) || 0) + p / cells[a].near.length); w = v; } return w; }; // which stones enter the average of stone i after n rounds, and with what weight
return { W, H, S, K, ROUNDS, cut, tiles, cells, groups, types, regions, around, reach, withTypes: groups.map((g) => agree(g, types)), withRegions: groups.map((g) => agree(g, regions)) };
})();
