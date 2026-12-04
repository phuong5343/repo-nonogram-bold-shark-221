'use strict';
// Nonogram solver: exact DP line solving + propagation fixpoint +
// failed-literal / consensus probing + deterministic DFS.
// Budgets are counted in solver steps (line solves / nodes), never wall
// clock, so output is byte-identical across runs.
const fs = require('fs');
const path = require('path');

let steps = 0;
let stepLimit = 0;
let probeStepCap = 0;
let nodes = 0;
let nodeLimit = 0;

function parseClue(s) {
  const t = (s || '').trim();
  if (!t) return [];
  const a = t.split(/\s+/).map(Number);
  if (a.length === 1 && a[0] === 0) return [];
  return a;
}

function parsePuzzle(text) {
  const lines = text.split(/\r?\n/);
  const hw = lines[0].trim().split(/\s+/).map(Number);
  const W = hw[0];
  const H = hw[1];
  const rows = [];
  for (let i = 0; i < H; i++) rows.push(parseClue(lines[1 + i] || '0'));
  const cols = [];
  for (let j = 0; j < W; j++) cols.push(parseClue(lines[1 + H + j] || '0'));
  return { W: W, H: H, rows: rows, cols: cols };
}

// Exact line solver by forward/backward DP over block placements.
// cells: Int8Array (-1 unknown, 0 empty, 1 filled).
// Returns Int8Array of forced values (-1 = not forced), or null if the
// line is contradictory. A cell is forced filled iff it is filled in
// every placement consistent with the known cells, likewise for empty.
function solveLine(clues, cells, cache) {
  const key = clues.join(',') + '|' + cells.join('');
  const hit = cache.get(key);
  if (hit !== undefined) return hit;
  const out = solveLineDP(clues, cells);
  if (cache.size > 20000) cache.clear();
  cache.set(key, out);
  return out;
}

function solveLineDP(clues, cells) {
  const n = cells.length;
  const k = clues.length;
  const canFill = new Array(n);
  const canEmpty = new Array(n);
  for (let i = 0; i < n; i++) {
    canFill[i] = cells[i] !== 0;
    canEmpty[i] = cells[i] !== 1;
  }
  // pref[j][i]: first j blocks fit inside cells 0..i-1.
  const pref = [];
  for (let j = 0; j <= k; j++) pref.push(new Array(n + 1).fill(false));
  pref[0][0] = true;
  for (let i = 1; i <= n; i++) pref[0][i] = pref[0][i - 1] && canEmpty[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clues[j - 1];
    for (let i = 1; i <= n; i++) {
      let ok = false;
      if (canEmpty[i - 1] && pref[j][i - 1]) ok = true;
      if (!ok && i >= len) {
        const s = i - len;
        let blockOk = true;
        for (let t = s; t < i; t++) {
          if (!canFill[t]) { blockOk = false; break; }
        }
        if (blockOk) {
          if (s === 0) ok = pref[j - 1][0];
          else if (canEmpty[s - 1] && pref[j - 1][s - 1]) ok = true;
        }
      }
      pref[j][i] = ok;
    }
  }
  // suff[j][i]: blocks j..k-1 fit inside cells i..n-1.
  const suff = [];
  for (let j = 0; j <= k; j++) suff.push(new Array(n + 1).fill(false));
  suff[k][n] = true;
  for (let i = n - 1; i >= 0; i--) suff[k][i] = suff[k][i + 1] && canEmpty[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clues[j];
    for (let i = n - 1; i >= 0; i--) {
      let ok = false;
      if (canEmpty[i] && suff[j][i + 1]) ok = true;
      if (!ok && i + len <= n) {
        let blockOk = true;
        for (let t = i; t < i + len; t++) {
          if (!canFill[t]) { blockOk = false; break; }
        }
        const e = i + len - 1;
        if (blockOk) {
          if (e === n - 1) ok = suff[j + 1][n];
          else if (canEmpty[e + 1] && suff[j + 1][e + 2]) ok = true;
        }
      }
      suff[j][i] = ok;
    }
  }
  if (!pref[k][n]) return null;
  const forced = new Int8Array(n).fill(-1);
  for (let p = 0; p < n; p++) {
    let canBeFilled = false;
    for (let j = 0; j < k && !canBeFilled; j++) {
      const len = clues[j];
      for (let s = p - len + 1; s <= p; s++) {
        if (s < 0 || s + len > n) continue;
        const e = s + len - 1;
        let blockOk = true;
        for (let t = s; t <= e; t++) {
          if (!canFill[t]) { blockOk = false; break; }
        }
        if (!blockOk) continue;
        const before = (s === 0) ? pref[j][0] : (canEmpty[s - 1] && pref[j][s - 1]);
        if (!before) continue;
        const after = (e === n - 1) ? suff[j + 1][n] : (canEmpty[e + 1] && suff[j + 1][e + 2]);
        if (after) { canBeFilled = true; break; }
      }
    }
    let canBeEmpty = false;
    if (canEmpty[p]) {
      for (let j = 0; j <= k; j++) {
        if (pref[j][p] && suff[j][p + 1]) { canBeEmpty = true; break; }
      }
    }
    if (canBeFilled && !canBeEmpty) forced[p] = 1;
    else if (canBeEmpty && !canBeFilled) forced[p] = 0;
    else if (!canBeFilled && !canBeEmpty) return null;
  }
  return forced;
}

function cloneGrid(g) {
  return g.map(function (r) { return Int8Array.from(r); });
}

function applyLine(g, isRow, idx, forced) {
  let n = 0;
  if (isRow) {
    const row = g[idx];
    for (let i = 0; i < row.length; i++) {
      if (forced[i] !== -1 && row[i] === -1) { row[i] = forced[i]; n++; }
    }
  } else {
    for (let i = 0; i < g.length; i++) {
      if (forced[i] !== -1 && g[i][idx] === -1) { g[i][idx] = forced[i]; n++; }
    }
  }
  return n;
}

// Propagate rows + columns to a fixpoint. Returns false on contradiction,
// true otherwise (may stop early when the step budget is exhausted).
function propagate(g, W, H, rows, cols, cache) {
  let changed = true;
  const colBuf = new Int8Array(H);
  while (changed) {
    changed = false;
    for (let r = 0; r < H; r++) {
      if (steps >= stepLimit) return true;
      steps++;
      const f = solveLine(rows[r], g[r], cache);
      if (f === null) return false;
      if (applyLine(g, true, r, f) > 0) changed = true;
    }
    for (let c = 0; c < W; c++) {
      if (steps >= stepLimit) return true;
      steps++;
      for (let r = 0; r < H; r++) colBuf[r] = g[r][c];
      const f = solveLine(cols[c], colBuf, cache);
      if (f === null) return false;
      if (applyLine(g, false, c, f) > 0) changed = true;
    }
  }
  return true;
}

// Failed-literal + consensus probing: for each unknown cell (most
// constrained first), try both values with propagation. One side
// contradicting forces the other; if both succeed, any cell forced to
// the same value in both trials is adopted. Repeats until a full pass
// makes no progress or the trial budget runs out.
function probe(g, W, H, rows, cols, cache, trialBudget) {
  let trials = 0;
  let progress = true;
  while (progress && trials < trialBudget && steps < probeStepCap) {
    progress = false;
    const cells = [];
    const rowU = new Array(H).fill(0);
    const colU = new Array(W).fill(0);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        if (g[r][c] === -1) { rowU[r]++; colU[c]++; }
      }
    }
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        if (g[r][c] === -1) cells.push([rowU[r] + colU[c], r, c]);
      }
    }
    cells.sort(function (a, b) { return a[0] - b[0]; });
    for (let ci = 0; ci < cells.length; ci++) {
      if (trials >= trialBudget || steps >= probeStepCap) break;
      const r = cells[ci][1];
      const c = cells[ci][2];
      if (g[r][c] !== -1) continue;
      trials++;
      const g1 = cloneGrid(g);
      g1[r][c] = 1;
      if (!propagate(g1, W, H, rows, cols, cache)) {
        g[r][c] = 0;
        propagate(g, W, H, rows, cols, cache);
        progress = true;
        continue;
      }
      const g0 = cloneGrid(g);
      g0[r][c] = 0;
      if (!propagate(g0, W, H, rows, cols, cache)) {
        g[r][c] = 1;
        propagate(g, W, H, rows, cols, cache);
        progress = true;
        continue;
      }
      let adopted = 0;
      for (let rr = 0; rr < H; rr++) {
        for (let cc = 0; cc < W; cc++) {
          if (g[rr][cc] === -1 && g1[rr][cc] !== -1 && g1[rr][cc] === g0[rr][cc]) {
            g[rr][cc] = g1[rr][cc];
            adopted++;
          }
        }
      }
      if (adopted > 0) {
        progress = true;
        propagate(g, W, H, rows, cols, cache);
      }
    }
  }
}

function chooseCell(g, W, H) {
  let best = null;
  let bestU = Infinity;
  for (let r = 0; r < H; r++) {
    let u = 0;
    let first = -1;
    for (let c = 0; c < W; c++) {
      if (g[r][c] === -1) { if (first < 0) first = c; u++; }
    }
    if (u > 0 && u < bestU) { bestU = u; best = [r, first]; }
  }
  for (let c = 0; c < W; c++) {
    let u = 0;
    let first = -1;
    for (let r = 0; r < H; r++) {
      if (g[r][c] === -1) { if (first < 0) first = r; u++; }
    }
    if (u > 0 && u < bestU) { bestU = u; best = [first, c]; }
  }
  return best;
}

// Enumerate all placements of a line consistent with its known cells,
// stopping after `cap` placements. Returns the placements (each an
// Int8Array of 0/1). With few unknown cells the count is small, which is
// exactly when line branching is useful.
function enumPlacements(clues, cells, cap) {
  const n = cells.length;
  const k = clues.length;
  const out = [];
  const cur = new Int8Array(n).fill(0);
  const suffixSum = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) suffixSum[j] = suffixSum[j + 1] + clues[j];
  let calls = 0;
  let aborted = false;
  function rec(j, pos) {
    if (aborted || out.length >= cap) return;
    calls++;
    if (calls > 20000) { aborted = true; return; }
    if (j === k) {
      for (let i = pos; i < n; i++) {
        if (cells[i] === 1) return;
      }
      out.push(Int8Array.from(cur));
      return;
    }
    const len = clues[j];
    // Space still needed after this block: one separator + rest blocks.
    const rest = suffixSum[j + 1] + (k - j - 2 > 0 ? k - j - 2 : 0);
    for (let s = pos; s + len <= n; s++) {
      if (j + 1 < k && s + len + 1 + rest > n) break;
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (cells[i] === 1) { ok = false; break; }
      }
      if (!ok) break;
      for (let i = s; i < s + len; i++) {
        if (cells[i] === 0) { ok = false; break; }
      }
      if (!ok) continue;
      if (s + len < n && cells[s + len] === 1) continue;
      for (let i = s; i < s + len; i++) cur[i] = 1;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = 0;
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  steps += calls;
  if (aborted) return null;
  return out;
}

// Line-placement probing: for each line with few consistent placements,
// try every placement with full propagation; placements that contradict
// are eliminated, and cells equal across all survivors are adopted.
// Stronger than single-cell probing on lines propagation alone stalls on.
function lineProbe(g, W, H, rows, cols, cache, budgetSteps) {
  const startSteps = steps;
  const colBuf = new Int8Array(H);
  let progress = true;
  let passes = 0;
  while (progress && passes < 3 && steps - startSteps < budgetSteps) {
    progress = false;
    passes++;
    for (let r = 0; r < H; r++) {
      if (steps - startSteps >= budgetSteps) break;
      let u = 0;
      for (let c = 0; c < W; c++) if (g[r][c] === -1) u++;
      if (u === 0) continue;
      const pl = enumPlacements(rows[r], g[r], 41);
      if (pl === null || pl.length <= 1 || pl.length >= 41) continue;
      const survivors = [];
      for (let pi = 0; pi < pl.length; pi++) {
        if (steps - startSteps >= budgetSteps) break;
        const g2 = cloneGrid(g);
        applyPlacement(g2, { isRow: true, idx: r }, pl[pi]);
        if (propagate(g2, W, H, rows, cols, cache)) survivors.push(pl[pi]);
      }
      if (survivors.length === 0) return false;
      if (survivors.length < pl.length) {
        for (let i = 0; i < W; i++) {
          if (g[r][i] !== -1) continue;
          let all1 = true;
          let all0 = true;
          for (let si = 0; si < survivors.length; si++) {
            if (survivors[si][i] === 1) all0 = false; else all1 = false;
          }
          if (all1) { g[r][i] = 1; progress = true; }
          else if (all0) { g[r][i] = 0; progress = true; }
        }
        propagate(g, W, H, rows, cols, cache);
      }
    }
    for (let c = 0; c < W; c++) {
      if (steps - startSteps >= budgetSteps) break;
      let u = 0;
      for (let r = 0; r < H; r++) if (g[r][c] === -1) u++;
      if (u === 0) continue;
      for (let r = 0; r < H; r++) colBuf[r] = g[r][c];
      const pl = enumPlacements(cols[c], colBuf, 41);
      if (pl === null || pl.length <= 1 || pl.length >= 41) continue;
      const survivors = [];
      for (let pi = 0; pi < pl.length; pi++) {
        if (steps - startSteps >= budgetSteps) break;
        const g2 = cloneGrid(g);
        applyPlacement(g2, { isRow: false, idx: c }, pl[pi]);
        if (propagate(g2, W, H, rows, cols, cache)) survivors.push(pl[pi]);
      }
      if (survivors.length === 0) return false;
      if (survivors.length < pl.length) {
        for (let i = 0; i < H; i++) {
          if (g[i][c] !== -1) continue;
          let all1 = true;
          let all0 = true;
          for (let si = 0; si < survivors.length; si++) {
            if (survivors[si][i] === 1) all0 = false; else all1 = false;
          }
          if (all1) { g[i][c] = 1; progress = true; }
          else if (all0) { g[i][c] = 0; progress = true; }
        }
        propagate(g, W, H, rows, cols, cache);
      }
    }
  }
  return true;
}

// Pick the row/column (with 1..10 unknown cells) that has the fewest
// consistent placements (>1). Null when no such line exists.
function chooseLineBranch(g, W, H, rows, cols) {
  let best = null;
  let bestCount = Infinity;
  const colBuf = new Int8Array(H);
  for (let r = 0; r < H; r++) {
    let u = 0;
    for (let c = 0; c < W; c++) if (g[r][c] === -1) u++;
    if (u === 0 || u > 10) continue;
    const pl = enumPlacements(rows[r], g[r], 129);
    if (pl === null) continue;
    steps += pl.length;
    if (pl.length > 1 && pl.length < bestCount) {
      bestCount = pl.length;
      best = { isRow: true, idx: r, placements: pl };
      if (bestCount === 2) return best;
    }
  }
  for (let c = 0; c < W; c++) {
    let u = 0;
    for (let r = 0; r < H; r++) if (g[r][c] === -1) u++;
    if (u === 0 || u > 10) continue;
    for (let r = 0; r < H; r++) colBuf[r] = g[r][c];
    const pl = enumPlacements(cols[c], colBuf, 129);
    if (pl === null) continue;
    steps += pl.length;
    if (pl.length > 1 && pl.length < bestCount) {
      bestCount = pl.length;
      best = { isRow: false, idx: c, placements: pl };
      if (bestCount === 2) return best;
    }
  }
  return best;
}

function applyPlacement(g, line, placement) {
  if (line.isRow) {
    const row = g[line.idx];
    for (let i = 0; i < placement.length; i++) row[i] = placement[i];
  } else {
    for (let i = 0; i < placement.length; i++) g[i][line.idx] = placement[i];
  }
}

function dfs(g, W, H, rows, cols, cache) {
  if (nodes >= nodeLimit || steps >= stepLimit) return null;
  nodes++;
  if (!propagate(g, W, H, rows, cols, cache)) return null;
  if (steps >= stepLimit) return null;
  if (isComplete(g)) return g;
  // Branch on a whole line first: one placement commits many cells, so
  // propagation bites far harder than single-cell guessing.
  const line = chooseLineBranch(g, W, H, rows, cols);
  if (line) {
    for (let pi = 0; pi < line.placements.length; pi++) {
      const g2 = cloneGrid(g);
      applyPlacement(g2, line, line.placements[pi]);
      const res = dfs(g2, W, H, rows, cols, cache);
      if (res) return res;
      if (nodes >= nodeLimit || steps >= stepLimit) return null;
    }
    return null;
  }
  const cell = chooseCell(g, W, H);
  if (!cell) return g;
  const r = cell[0];
  const c = cell[1];
  const order = [1, 0];
  for (let oi = 0; oi < order.length; oi++) {
    const g2 = cloneGrid(g);
    g2[r][c] = order[oi];
    const res = dfs(g2, W, H, rows, cols, cache);
    if (res) return res;
    if (nodes >= nodeLimit || steps >= stepLimit) return null;
  }
  return null;
}

function isComplete(g) {
  for (let r = 0; r < g.length; r++) {
    for (let c = 0; c < g[r].length; c++) {
      if (g[r][c] === -1) return false;
    }
  }
  return true;
}

function solvePuzzle(puz) {
  const W = puz.W;
  const H = puz.H;
  const area = W * H;
  const cache = new Map();
  const g = [];
  for (let r = 0; r < H; r++) g.push(new Int8Array(W).fill(-1));
  stepLimit = 150000 + area * 40;
  // Probing is the expensive phase (two full propagations per trial) and
  // can starve DFS, which actually finishes puzzles: cap probing at 35%
  // of the step budget so DFS always keeps the majority.
  probeStepCap = Math.floor(stepLimit * 0.35);
  steps = 0;
  nodeLimit = 4000;
  nodes = 0;
  const trialBudget = Math.min(3000, 300 + Math.floor(area / 2));
  propagate(g, W, H, puz.rows, puz.cols, cache);
  lineProbe(g, W, H, puz.rows, puz.cols, cache, Math.floor(stepLimit * 0.25));
  probe(g, W, H, puz.rows, puz.cols, cache, trialBudget);
  let solved = null;
  if (isComplete(g)) solved = g;
  else solved = dfs(g, W, H, puz.rows, puz.cols, cache);
  const out = solved || g;
  const lines = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += out[r][c] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const ids = fs.readdirSync(inputDir).filter(function (n) {
    try { return fs.statSync(path.join(inputDir, n)).isDirectory(); } catch (e) { return false; }
  }).sort();
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const p = path.join(inputDir, id, 'puzzle.txt');
    if (!fs.existsSync(p)) continue;
    const puz = parsePuzzle(fs.readFileSync(p, 'utf8'));
    const sol = solvePuzzle(puz);
    const od = path.join(outputDir, id);
    fs.mkdirSync(od, { recursive: true });
    fs.writeFileSync(path.join(od, 'solution.txt'), sol);
  }
}

main();
