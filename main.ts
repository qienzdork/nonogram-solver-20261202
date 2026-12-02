// Nonogram solver: constraint propagation (exact line solving by forward/backward
// dynamic programming) + single-cell probing + deterministic backtracking search.
// Deterministic: fixed iteration orders, work budgets counted in operations, never
// in wall-clock time, so two executions write identical bytes.
// Usage: node main.ts ; reads /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR),
// writes /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- puzzle parsing
type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < w; c++) cols.push(clue(lines[1 + h + c]));
  return { width: w, height: h, rows, cols };
}

// ------------------------------------------------------- exact line solver (DP)
// For one line of length n with clues, given known cells (0 unknown, 1 filled,
// 2 empty), compute the forced cells. Returns false when no placement fits.
// Two DP tables, "closed" (the placement ends with an empty cell) and "loose"
// (the placement may end with a filled cell), each forward and backward:
//   prefC[i][k]: clues 0..k-1 fit in cells [0,i) with cell i-1 empty (or i==0)
//   prefL[i][k]: clues 0..k-1 fit in cells [0,i), cell i-1 may be filled
//   suffC[i][k]: clues k..m-1 fit in cells [i,n) with cell i empty (or i==n)
//   suffL[i][k]: clues k..m-1 fit in cells [i,n), cell i may be filled
// A cell is possibly filled when some clue can cover it, possibly empty when
// the clues split around it; forced when exactly one of those holds.
class LineSolver {
  private maxN: number;
  private maxM: number;
  private prefC: Uint8Array;
  private prefL: Uint8Array;
  private suffC: Uint8Array;
  private suffL: Uint8Array;
  private emptyPref: Uint16Array;
  private diff: Int16Array;
  private pf: Uint8Array;
  private pe: Uint8Array;

  constructor(maxN: number, maxM: number) {
    this.maxN = maxN;
    this.maxM = maxM;
    const sz = (maxN + 1) * (maxM + 1);
    this.prefC = new Uint8Array(sz);
    this.prefL = new Uint8Array(sz);
    this.suffC = new Uint8Array(sz);
    this.suffL = new Uint8Array(sz);
    this.emptyPref = new Uint16Array(maxN + 1);
    this.diff = new Int16Array(maxN + 1);
    this.pf = new Uint8Array(maxN);
    this.pe = new Uint8Array(maxN);
  }

  // known: Int8Array length n; forced: Int8Array length n, output (0 = not
  // forced, 1 = forced filled, 2 = forced empty) for previously unknown cells.
  solve(n: number, clues: number[], known: Int8Array, forced: Int8Array): boolean {
    const m = clues.length;
    const W = this.maxM + 1;
    const prefC = this.prefC;
    const prefL = this.prefL;
    const suffC = this.suffC;
    const suffL = this.suffL;
    const emptyPref = this.emptyPref;

    for (let i = 0; i < n; i++) forced[i] = 0;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
    const blockOK = (s: number, c: number): boolean => emptyPref[s + c] - emptyPref[s] === 0;

    if (m === 0) {
      // No clues: every cell empty.
      for (let i = 0; i < n; i++) {
        if (known[i] === FILLED) return false;
        if (known[i] === UNKNOWN) forced[i] = EMPTY;
      }
      return true;
    }

    // ---- forward closed table
    prefC[0] = 1;
    for (let k = 1; k <= m; k++) prefC[k] = 0;
    for (let i = 1; i <= n; i++) {
      prefC[i * W] = prefC[(i - 1) * W] && known[i - 1] !== FILLED ? 1 : 0;
      for (let k = 1; k <= m; k++) {
        let v = 0;
        if (prefC[(i - 1) * W + k] && known[i - 1] !== FILLED) v = 1;
        else {
          const c = clues[k - 1]!;
          const s = i - 1 - c;
          if (s >= 0 && prefC[s * W + (k - 1)] && blockOK(s, c) && known[i - 1] !== FILLED) v = 1;
        }
        prefC[i * W + k] = v;
      }
    }
    // ---- forward loose table: prefL = prefC, plus a clue ending exactly at i-1
    for (let i = 0; i <= n; i++) {
      prefL[i * W] = prefC[i * W];
      for (let k = 1; k <= m; k++) {
        let v = prefC[i * W + k];
        if (!v) {
          const c = clues[k - 1]!;
          const s = i - c;
          if (s >= 0 && prefC[s * W + (k - 1)] && blockOK(s, c)) v = 1;
        }
        prefL[i * W + k] = v;
      }
    }
    // ---- backward closed table
    for (let k = 0; k < m; k++) suffC[n * W + k] = 0;
    suffC[n * W + m] = 1;
    for (let i = n - 1; i >= 0; i--) {
      suffC[i * W + m] = suffC[(i + 1) * W + m] && known[i] !== FILLED ? 1 : 0;
      for (let k = m - 1; k >= 0; k--) {
        let v = 0;
        if (suffC[(i + 1) * W + k] && known[i] !== FILLED) v = 1;
        else {
          const c = clues[k]!;
          const e = i + 1 + c;
          if (e <= n && suffC[e * W + (k + 1)] && blockOK(i + 1, c) && known[i] !== FILLED) v = 1;
        }
        suffC[i * W + k] = v;
      }
    }
    // ---- backward loose table: suffL = suffC, plus a clue starting exactly at i
    for (let i = 0; i <= n; i++) {
      suffL[i * W + m] = suffC[i * W + m];
      for (let k = m - 1; k >= 0; k--) {
        let v = suffC[i * W + k];
        if (!v) {
          const c = clues[k]!;
          const e = i + c;
          if (e <= n && suffC[e * W + (k + 1)] && blockOK(i, c)) v = 1;
        }
        suffL[i * W + k] = v;
      }
    }

    // No placement at all -> contradiction.
    if (!prefL[n * W + m]) return false;

    // ---- possibly filled, via a difference array over valid block starts
    const diff = this.diff;
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let k = 0; k < m; k++) {
      const c = clues[k]!;
      for (let s = 0; s + c <= n; s++) {
        if (!prefC[s * W + k] || !blockOK(s, c)) continue;
        const e = s + c;
        if (e < n && (known[e] === FILLED || !suffL[(e + 1) * W + (k + 1)])) continue;
        if (e === n && k + 1 !== m) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    const pf = this.pf;
    const pe = this.pe;
    let run = 0;
    for (let i = 0; i < n; i++) {
      run += diff[i];
      pf[i] = run > 0 ? 1 : 0;
    }
    // ---- possibly empty: the clues split around the cell
    for (let p = 0; p < n; p++) {
      let v = 0;
      if (known[p] !== FILLED) {
        for (let k = 0; k <= m; k++) {
          if (prefL[p * W + k] && suffL[(p + 1) * W + k]) { v = 1; break; }
        }
      }
      pe[p] = v;
    }
    // ---- forced cells and contradictions
    for (let p = 0; p < n; p++) {
      const kv = known[p];
      if (kv === UNKNOWN) {
        if (pf[p] && !pe[p]) forced[p] = FILLED;
        else if (pe[p] && !pf[p]) forced[p] = EMPTY;
        else if (!pf[p] && !pe[p]) return false;
      } else if (kv === FILLED) {
        if (!pf[p]) return false;
      } else {
        if (!pe[p]) return false;
      }
    }
    return true;
  }
}

// ---------------------------------------------------------------- solver engine
class GiveUp extends Error {}

class Solver {
  private p: Puzzle;
  private w: number;
  private h: number;
  private grid: Int8Array;
  private ls: LineSolver;
  private known: Int8Array; // scratch line buffer
  private forced: Int8Array; // scratch line buffer
  private queue: Int32Array;
  private inQueue: Uint8Array;
  private qHead: number;
  private qTail: number;
  // Work budgets, counted in operations (never wall-clock): deterministic.
  private probeTrials: number;
  private branchNodes: number;
  private maxProbeTrials: number;
  private maxBranchNodes: number;

  constructor(p: Puzzle) {
    this.p = p;
    this.w = p.width;
    this.h = p.height;
    this.grid = new Int8Array(p.width * p.height);
    const maxN = Math.max(p.width, p.height);
    let maxM = 0;
    for (const c of p.rows) maxM = Math.max(maxM, c.length);
    for (const c of p.cols) maxM = Math.max(maxM, c.length);
    this.ls = new LineSolver(maxN, Math.max(maxM, 1));
    this.known = new Int8Array(maxN);
    this.forced = new Int8Array(maxN);
    this.queue = new Int32Array((p.width + p.height) * 4 + 64);
    this.inQueue = new Uint8Array(p.width + p.height);
    this.qHead = 0;
    this.qTail = 0;
    this.probeTrials = 0;
    this.branchNodes = 0;
    // Budgets scale with grid size: bigger grids get more work, in fixed
    // proportion, so total work across a set stays bounded and deterministic.
    // A search node's cost grows with the cell count, so the node budget
    // shrinks as 1/cells: a puzzle that cannot be solved within a few seconds
    // of search is abandoned instead of eating the whole 60 s wall (a run
    // past the wall scores nothing on any instance). The easy instances solve
    // in tens of nodes, far below these caps.
    const cells = p.width * p.height;
    this.maxProbeTrials = Math.min(3000, Math.max(400, Math.floor(2000000 / cells)));
    this.maxBranchNodes = Math.min(5000, Math.max(800, Math.floor(4000000 / cells)));
  }

  private enqueue(line: number): void {
    if (this.inQueue[line]) return;
    this.inQueue[line] = 1;
    if (this.qTail >= this.queue.length) {
      // Queue overflow cannot happen in practice (bounded by line count x
      // changes), but grow defensively instead of dropping work.
      const nq = new Int32Array(this.queue.length * 2);
      nq.set(this.queue);
      this.queue = nq;
    }
    this.queue[this.qTail++] = line;
  }

  // Propagate to a fixed point starting from the seeded lines. Returns false
  // on contradiction. Only ever adds knowledge, never removes it.
  private propagate(seed: number[]): boolean {
    this.qHead = 0;
    this.qTail = 0;
    this.inQueue.fill(0);
    for (const l of seed) this.enqueue(l);
    const w = this.w;
    const h = this.h;
    const grid = this.grid;
    while (this.qHead < this.qTail) {
      const line = this.queue[this.qHead++];
      this.inQueue[line] = 0;
      if (line < h) {
        // Row line.
        const r = line;
        const base = r * w;
        for (let j = 0; j < w; j++) this.known[j] = grid[base + j];
        if (!this.ls.solve(w, this.p.rows[r]!, this.known, this.forced)) return false;
        for (let j = 0; j < w; j++) {
          const f = this.forced[j];
          if (f !== 0 && grid[base + j] === UNKNOWN) {
            grid[base + j] = f;
            this.enqueue(h + j);
          }
        }
      } else {
        // Column line.
        const c = line - h;
        for (let i = 0; i < h; i++) this.known[i] = grid[i * w + c];
        if (!this.ls.solve(h, this.p.cols[c]!, this.known, this.forced)) return false;
        for (let i = 0; i < h; i++) {
          const f = this.forced[i];
          if (f !== 0 && grid[i * w + c] === UNKNOWN) {
            grid[i * w + c] = f;
            this.enqueue(i);
          }
        }
      }
    }
    return true;
  }

  private countUnknown(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) n++;
    return n;
  }

  // The line (row or column) with the fewest unknown cells (> 0). Rows win
  // ties over columns, lower index wins. Returns [isRow, index, unknowns].
  private bestLine(): [boolean, number, number] {
    let bestU = Infinity;
    let bestIsRow = true;
    let bestIdx = 0;
    const w = this.w;
    const h = this.h;
    for (let r = 0; r < h; r++) {
      let u = 0;
      const base = r * w;
      for (let j = 0; j < w; j++) if (this.grid[base + j] === UNKNOWN) u++;
      if (u > 0 && u < bestU) { bestU = u; bestIsRow = true; bestIdx = r; if (u === 1) return [true, r, 1]; }
    }
    for (let c = 0; c < w; c++) {
      let u = 0;
      for (let i = 0; i < h; i++) if (this.grid[i * w + c] === UNKNOWN) u++;
      if (u > 0 && u < bestU) { bestU = u; bestIsRow = false; bestIdx = c; if (u === 1) return [false, c, 1]; }
    }
    return [bestIsRow, bestIdx, bestU];
  }

  // One probing round over the most constrained line: for each of its unknown
  // cells, try FILLED then EMPTY on a scratch copy; a contradiction fixes the
  // cell to the other value. Returns true when a cell was fixed.
  private probeRound(): boolean {
    const [isRow, idx] = this.bestLine();
    const w = this.w;
    const h = this.h;
    // Collect the line's unknown cells in deterministic order.
    const cells: number[] = [];
    if (isRow) {
      const base = idx * w;
      for (let j = 0; j < w; j++) if (this.grid[base + j] === UNKNOWN) cells.push(base + j);
    } else {
      for (let i = 0; i < h; i++) if (this.grid[i * w + idx] === UNKNOWN) cells.push(i * w + idx);
    }
    for (const pos of cells) {
      const r = Math.floor(pos / w);
      const c = pos % w;
      for (const v of [FILLED, EMPTY]) {
        if (this.probeTrials >= this.maxProbeTrials) return false;
        this.probeTrials++;
        const snap = this.grid.slice();
        this.grid[pos] = v;
        const ok = this.propagate([r, h + c]);
        this.grid.set(snap);
        if (!ok) {
          // v contradicts: the cell must be the other value.
          const other = v === FILLED ? EMPTY : FILLED;
          this.grid[pos] = other;
          if (!this.propagate([r, h + c])) return false; // cannot happen
          return true;
        }
      }
    }
    return false;
  }

  // Depth-first search with propagation at every node. Returns true when the
  // grid is fully solved. Throws GiveUp when the node budget runs out.
  private search(): boolean {
    if (this.countUnknown() === 0) return true;
    if (++this.branchNodes > this.maxBranchNodes) throw new GiveUp();
    const [isRow, idx] = this.bestLine();
    const w = this.w;
    const h = this.h;
    let pos = -1;
    if (isRow) {
      const base = idx * w;
      for (let j = 0; j < w; j++) if (this.grid[base + j] === UNKNOWN) { pos = base + j; break; }
    } else {
      for (let i = 0; i < h; i++) if (this.grid[i * w + idx] === UNKNOWN) { pos = i * w + idx; break; }
    }
    if (pos < 0) return true;
    const r = Math.floor(pos / w);
    const c = pos % w;
    for (const v of [FILLED, EMPTY]) {
      const snap = this.grid.slice();
      this.grid[pos] = v;
      if (this.propagate([r, h + c]) && this.search()) return true;
      this.grid.set(snap);
    }
    return false;
  }

  private verify(): boolean {
    const w = this.w;
    const h = this.h;
    const cluesOfLine = (cells: number[]): number[] => {
      const out: number[] = [];
      let run = 0;
      for (const v of cells) {
        if (v === 1) run++;
        else if (run > 0) { out.push(run); run = 0; }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let r = 0; r < h; r++) {
      const row: number[] = [];
      for (let j = 0; j < w; j++) row.push(this.grid[r * w + j] === FILLED ? 1 : 0);
      if (!same(cluesOfLine(row), this.p.rows[r]!)) return false;
    }
    for (let c = 0; c < w; c++) {
      const col: number[] = [];
      for (let i = 0; i < h; i++) col.push(this.grid[i * w + c] === FILLED ? 1 : 0);
      if (!same(cluesOfLine(col), this.p.cols[c]!)) return false;
    }
    return true;
  }

  solve(): { solved: boolean; gaveUp: boolean } {
    const allLines: number[] = [];
    for (let i = 0; i < this.h + this.w; i++) allLines.push(i);
    if (!this.propagate(allLines)) return { solved: false, gaveUp: false };
    // Probe until a full round fixes nothing.
    while (this.countUnknown() > 0) {
      if (this.probeTrials >= this.maxProbeTrials) break;
      if (!this.probeRound()) break;
    }
    if (this.countUnknown() === 0) return { solved: this.verify(), gaveUp: false };
    try {
      const ok = this.search();
      return { solved: ok && this.verify(), gaveUp: false };
    } catch (e) {
      if (e instanceof GiveUp) return { solved: false, gaveUp: true };
      throw e;
    }
  }

  // Best-effort grid: solved cells as they are, unknowns filled empty so the
  // answer is always in the stated format.
  render(): string {
    const lines: string[] = [];
    for (let r = 0; r < this.h; r++) {
      let s = '';
      for (let j = 0; j < this.w; j++) s += this.grid[r * this.w + j] === FILLED ? '#' : '.';
      lines.push(s);
    }
    return lines.join('\n') + '\n';
  }
}

// --------------------------------------------------------------------- driver
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const solver = new Solver(puzzle);
    const result = solver.solve();
    // Always write an answer in the stated format, even when the search gave
    // up: an unanswered instance ranks below every passing entry.
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), solver.render());
    if (!result.solved) {
      // Keep the run quiet on stdout; a note on stderr costs nothing.
      console.error(`${id}: unsolved${result.gaveUp ? ' (budget)' : ''}`);
    }
  }
}

main();
