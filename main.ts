// Rubik's Cube solver for rubiks-cube-solver-01-run-20261129.
//
// My own implementation of Kociemba's two-phase algorithm, written from the
// algorithm's public description. Phase 1 drives the cube into the subgroup
// <U, D, R2, F2, L2, B2> (corners and edges oriented, E-slice edges in the
// E slice); phase 2 solves inside that subgroup. The search is iterative
// deepening over the total length and keeps the shortest solution it finds
// inside a fixed node budget, so it beats a first-solution-only search.
//
// Determinism: the search counts nodes, never the clock; it reads no clock,
// no environment value as a source of variation, and no randomness, so two
// runs on the same set are byte-identical.
//
// Coordinates (all read off the cubie model below):
//   twist  3^7   = 2187   corner orientation
//   flip   2^11  = 2048   edge orientation
//   slice  C(12,4) = 495  which slots hold the four E-slice edges
//   cp     8!    = 40320  corner permutation
//   epUD   8!    = 40320  permutation of the eight U/D-slice edges
//   epE    4!    = 24     permutation of the four E-slice edges
// Pruning tables (breadth-first, built once at start-up):
//   sliceTwist  495*2187, sliceFlip 495*2048, twistFlip 2187*2048 (phase 1)
//   cpE         40320*24, epUDE 40320*24       (phase 2)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// --------------------------------------------------------------- cube model
// Corners URF UFL ULB UBR DFR DLF DBL DRB; edges UR UF UL UB DR DF DL DB FR
// FL BL BR. A face turn lists, for each position, which cubie moves there
// and how it twists (the standard Kociemba model: a clockwise quarter turn
// of the face as seen from outside it).
const CP = [
  [3, 0, 1, 2, 4, 5, 6, 7], [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7], [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7], [0, 1, 3, 7, 4, 5, 2, 6],
];
const CO = [
  [0, 0, 0, 0, 0, 0, 0, 0], [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0], [0, 0, 1, 2, 0, 0, 2, 1],
];
const EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// Facelet positions (0-based) of each corner / edge in the 54-letter
// Kociemba facelet string (faces U, R, F, D, L, B, nine facelets each).
const CF = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EF = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CCOL = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const ECOL = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const FACES = 'URFDLB';

const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// A cube as four plain arrays; a fresh one is solved.
const freshCube = () => ({
  cp: [0, 1, 2, 3, 4, 5, 6, 7],
  co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
  eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
});

// Applies one clockwise quarter turn of face f (0..5) to the cube, in place.
const _tcp = new Array(8), _tco = new Array(8), _tep = new Array(12), _teo = new Array(12);
function turnFace(c, f) {
  const cp = c.cp, co = c.co, ep = c.ep, eo = c.eo;
  const p = CP[f], o = CO[f], q = EP[f], r = EO[f];
  for (let i = 0; i < 8; i++) { _tcp[i] = cp[p[i]]; _tco[i] = (co[p[i]] + o[i]) % 3; }
  for (let i = 0; i < 12; i++) { _tep[i] = ep[q[i]]; _teo[i] = (eo[q[i]] + r[i]) % 2; }
  for (let i = 0; i < 8; i++) { cp[i] = _tcp[i]; co[i] = _tco[i]; }
  for (let i = 0; i < 12; i++) { ep[i] = _tep[i]; eo[i] = _teo[i]; }
}

// Applies move m (face * 3 + power: 0 quarter, 1 half, 2 counter-quarter).
function applyMove(c, m) {
  const f = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) turnFace(c, f);
}

// ------------------------------------------------------- facelets <-> cubie
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = freshCube();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CF[i][ori]] !== 'U' && s[CF[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CF[i][(ori + 1) % 3]];
    const col2 = s[CF[i][(ori + 2) % 3]];
    const j = CCOL.findIndex((cc) => cc[0] === s[CF[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EF[i][0]];
    const b = s[EF[i][1]];
    let j = ECOL.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = ECOL.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  if (toFacelets(c) !== s) return null;
  return c;
}

function toFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CF[i][(n + c.co[i]) % 3]] = CCOL[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EF[i][(n + c.eo[i]) % 2]] = ECOL[c.ep[i]][n];
  return out.join('');
}

// ------------------------------------------------------------- combinatorics
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const Cnk = (n, k) => {
  if (k < 0 || k > n || n < 0) return 0;
  if (k > n - k) k = n - k;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
};

// Lehmer code of a permutation of 0..n-1.
function permIndex(a) {
  const n = a.length;
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) cnt++;
    idx = idx * (n - i) + cnt;
  }
  return idx;
}

// Inverse of permIndex: fills a with the permutation of 0..n-1 at idx.
function permFromIndex(a, idx) {
  const n = a.length;
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const d = (idx / f) | 0;
    idx %= f;
    a[i] = avail.splice(d, 1)[0];
  }
}

// Colexicographic rank of the k-subset c[0] < ... < c[k-1] of {0..n-1}.
function combIndex(c) {
  let r = 0;
  for (let i = 0; i < c.length; i++) r += Cnk(c[i], i + 1);
  return r;
}

// Inverse of combIndex: fills c with the k-subset of {0..n-1} at rank.
function combFromIndex(c, n, rank) {
  const k = c.length;
  for (let i = k - 1; i >= 0; i--) {
    let v = i;
    while (Cnk(v + 1, i + 1) <= rank) v++;
    c[i] = v;
    rank -= Cnk(v, i + 1);
  }
}

// -------------------------------------------------------------- coordinates
// twist: base-3 digits of co[0..6]; flip: base-2 digits of eo[0..10].
const twistGet = (c) => { let v = 0; for (let i = 0; i < 7; i++) v = 3 * v + c.co[i]; return v; };
const twistSet = (c, t) => {
  let parity = 0;
  for (let i = 6; i >= 0; i--) { c.co[i] = t % 3; parity += t % 3; t = (t / 3) | 0; }
  c.co[7] = (3 - (parity % 3)) % 3;
};
const flipGet = (c) => { let v = 0; for (let i = 0; i < 11; i++) v = 2 * v + c.eo[i]; return v; };
const flipSet = (c, f) => {
  let parity = 0;
  for (let i = 10; i >= 0; i--) { c.eo[i] = f % 2; parity += f % 2; f = (f / 2) | 0; }
  c.eo[11] = (2 - (parity % 2)) % 2;
};
// slice: rank of the mirrored positions of the four E-slice edges, so the
// solved cube (E edges in the last four slots) ranks 0.
const sliceGet = (c) => {
  const p = [];
  for (let s = 0; s < 12; s++) if (c.ep[s] >= 8) p.push(s);
  const q = [11 - p[3], 11 - p[2], 11 - p[1], 11 - p[0]];
  return combIndex(q);
};
const sliceSet = (c, s) => {
  const q = [0, 0, 0, 0];
  combFromIndex(q, 12, s);
  const p = [11 - q[3], 11 - q[2], 11 - q[1], 11 - q[0]];
  let k = 0;
  for (let slot = 0; slot < 12; slot++) {
    if (slot === p[0] || slot === p[1] || slot === p[2] || slot === p[3]) {
      c.ep[slot] = 8 + p.indexOf(slot);
    } else {
      c.ep[slot] = k++;
    }
  }
};
// cp: permutation of the eight corners. epUD: permutation of the eight U/D
// edges among the U/D slots (only meaningful inside the subgroup). epE:
// permutation of the four E edges among the E slots (likewise).
const cpGet = (c) => permIndex(c.cp);
const cpSet = (c, v) => permFromIndex(c.cp, v);
const epUDGet = (c) => {
  const ep = c.ep;
  let idx = 0;
  for (let i = 0; i < 8; i++) {
    let cnt = 0;
    for (let j = i + 1; j < 8; j++) if (ep[j] < ep[i]) cnt++;
    idx = idx * (8 - i) + cnt;
  }
  return idx;
};
const epUDSet = (c, v) => {
  const a = [0, 1, 2, 3, 4, 5, 6, 7];
  permFromIndex(a, v);
  for (let i = 0; i < 8; i++) c.ep[i] = a[i];
  c.ep[8] = 8; c.ep[9] = 9; c.ep[10] = 10; c.ep[11] = 11;
};
const epEGet = (c) => {
  const ep = c.ep;
  let idx = 0;
  for (let i = 0; i < 4; i++) {
    let cnt = 0;
    for (let j = i + 1; j < 4; j++) if (ep[8 + j] < ep[8 + i]) cnt++;
    idx = idx * (4 - i) + cnt;
  }
  return idx;
};
const epESet = (c, v) => {
  const a = [0, 1, 2, 3];
  permFromIndex(a, v);
  for (let i = 0; i < 8; i++) c.ep[i] = i;
  for (let i = 0; i < 4; i++) c.ep[8 + i] = 8 + a[i];
};

// ------------------------------------------------------------------- tables
const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_CP = 40320;
const N_EPUD = 40320;
const N_EPE = 24;

/** Phase 2's moves: U, U2, U', R2, F2, D, D2, D', L2, B2. */
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;

// Moves allowed after a move of face `last` (6 = none): never the same face
// twice running, and opposite faces only in the order U D, R L, F B, which
// keeps each move sequence in exactly one of its commuting orders.
const NEXT1 = [];
const NEXT2 = [];
for (let last = 0; last <= 6; last++) {
  const a1 = [];
  for (let f = 0; f < 6; f++) {
    if (last === 6 || (f !== last && f !== last - 3)) for (let p = 0; p < 3; p++) a1.push(f * 3 + p);
  }
  NEXT1.push(a1);
  NEXT2.push(MOVES2.filter((m) => last === 6 || (((m / 3) | 0) !== last && ((m / 3) | 0) !== last - 3)));
}

// Builds a move table of `size` rows x 18 moves with set/get on a scratch
// cube. Four quarter turns of a face restore the cube, so one face pass
// fills all three of its powers; `only` restricts which moves are recorded
// (the rest stay 0 and are never read).
function buildMoveTable(size, setFn, getFn, only) {
  const table = new Int32Array(size * 18);
  const c = freshCube();
  for (let i = 0; i < size; i++) {
    setFn(c, i);
    for (let f = 0; f < 6; f++) {
      for (let k = 0; k < 3; k++) {
        turnFace(c, f);
        const m = f * 3 + k;
        if (!only || only[m]) table[i * 18 + m] = getFn(c);
      }
      turnFace(c, f);
    }
  }
  return table;
}

// Breadth-first pruning table over `size` states; `next(i, m)` is the state
// after move m. -1 means unreached (never happens for the tables built
// here, and -1 only ever underestimates a distance, so it stays safe).
function buildPruneTable(size, moves, next) {
  const table = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  table[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const i = queue[head++];
    const d = table[i];
    for (let k = 0; k < moves.length; k++) {
      const j = next(i, moves[k]);
      if (table[j] === -1) {
        table[j] = d + 1;
        queue[tail++] = j;
      }
    }
  }
  return table;
}

const T = {};
function initTables() {
  if (T.ready) return;
  T.twist = buildMoveTable(N_TWIST, twistSet, twistGet);
  T.flip = buildMoveTable(N_FLIP, flipSet, flipGet);
  T.slice = buildMoveTable(N_SLICE, sliceSet, sliceGet);
  T.cp = buildMoveTable(N_CP, cpSet, cpGet);
  // epUD / epE are only defined inside the subgroup, so only the ten
  // subgroup moves are recorded for them; phase 2 never applies another.
  T.epUD = buildMoveTable(N_EPUD, epUDSet, epUDGet, IN_MOVES2);
  T.epE = buildMoveTable(N_EPE, epESet, epEGet, IN_MOVES2);
  const ALL = Array.from({ length: 18 }, (_, m) => m);
  T.sliceTwist = buildPruneTable(N_SLICE * N_TWIST, ALL, (i, m) => {
    const slice = i % N_SLICE;
    const twist = (i / N_SLICE) | 0;
    return T.twist[twist * 18 + m] * N_SLICE + T.slice[slice * 18 + m];
  });
  T.sliceFlip = buildPruneTable(N_SLICE * N_FLIP, ALL, (i, m) => {
    const slice = i % N_SLICE;
    const flip = (i / N_SLICE) | 0;
    return T.flip[flip * 18 + m] * N_SLICE + T.slice[slice * 18 + m];
  });
  // The twist/flip pair on its own: the third pairwise phase-1 table. It
  // costs a few seconds to build but cuts the phase-1 search roughly 3x,
  // which more than pays for itself over a whole set of ten cubes.
  T.twistFlip = buildPruneTable(N_TWIST * N_FLIP, ALL, (i, m) => {
    const flip = i % N_FLIP;
    const twist = (i / N_FLIP) | 0;
    return T.twist[twist * 18 + m] * N_FLIP + T.flip[flip * 18 + m];
  });
  T.cpE = buildPruneTable(N_CP * N_EPE, MOVES2, (i, m) => {
    const e = i % N_EPE;
    const cp = (i / N_EPE) | 0;
    return T.cp[cp * 18 + m] * N_EPE + T.epE[e * 18 + m];
  });
  T.epUDE = buildPruneTable(N_EPUD * N_EPE, MOVES2, (i, m) => {
    const e = i % N_EPE;
    const epUD = (i / N_EPE) | 0;
    return T.epUD[epUD * 18 + m] * N_EPE + T.epE[e * 18 + m];
  });
  T.ready = true;
}

// ------------------------------------------------------------------- search
const MAX_LEN = 22;
const NODE_BUDGET = 25000000;

const dist1 = (flip, twist, slice) =>
  Math.max(T.sliceFlip[flip * N_SLICE + slice], T.sliceTwist[twist * N_SLICE + slice], T.twistFlip[twist * N_FLIP + flip]);
const dist2 = (cp, epUD, epE) =>
  Math.max(T.cpE[cp * N_EPE + epE], T.epUDE[epUD * N_EPE + epE]);

// The shortest solution of `cube` found within `maxLength` moves and
// `nodes` search nodes. With `first` it stops at its first solution.
// {moves, nodes}; moves is null when none fits.
function solve(cube, { maxLength = MAX_LEN, nodes = NODE_BUDGET, first = false } = {}) {
  initTables();
  const flip0 = flipGet(cube);
  const twist0 = twistGet(cube);
  const slice0 = sliceGet(cube);
  const cp0 = cube.cp.slice();
  const ep0 = cube.ep.slice();

  const path = new Int8Array(64);
  let best = null;
  let bestLen = maxLength + 1;
  let spent = 0;
  let stop = false;

  function phase2(depth, togo, cp, epUD, epE, last) {
    if (++spent > nodes) { stop = true; return false; }
    const h = dist2(cp, epUD, epE);
    if (togo === 0) return h === 0;
    if (h > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1, T.cp[cp * 18 + m], T.epUD[epUD * 18 + m], T.epE[epE * 18 + m], (m / 3) | 0)) return true;
      if (stop) return false;
    }
    return false;
  }

  // The phase-1 path so far reached the subgroup at depth d1: replay it on
  // the cubie arrays to get the phase-2 coordinates, then search phase 2.
  function startPhase2(d1) {
    const c = { cp: cp0.slice(), co: cube.co.slice(), ep: ep0.slice(), eo: cube.eo.slice() };
    for (let i = 0; i < d1; i++) applyMove(c, path[i]);
    const cp = permIndex(c.cp);
    const epUD = epUDGet(c);
    const epE = epEGet(c);
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const d2min = dist2(cp, epUD, epE);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, cp, epUD, epE, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        if (first) stop = true;
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth, togo, flip, twist, slice, last) {
    if (++spent > nodes) { stop = true; return; }
    if (togo === 0) {
      // Only the canonical split counts: the last phase-1 move must not
      // itself be a subgroup move, or the same solution would be found
      // again with the split moved one move later.
      if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]])) startPhase2(depth);
      return;
    }
    if (dist1(flip, twist, slice) > togo) return;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(depth + 1, togo - 1, T.flip[flip * 18 + m], T.twist[twist * 18 + m], T.slice[slice * 18 + m], (m / 3) | 0);
      if (stop) return;
    }
  }

  for (let d1 = 0; d1 < bestLen && !stop; d1++) phase1(0, d1, flip0, twist0, slice0, 6);
  return { moves: best, nodes: Math.min(spent, nodes) };
}

// ------------------------------------------------------------------- driver
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
initTables();
for (const id of readdirSync(I).sort()) {
  const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
  let { moves, nodes } = solve(cube);
  if (moves === null) {
    // Safety net: a plain first-solution search, so an instance is never
    // left unanswered for want of nodes.
    ({ moves, nodes } = solve(cube, { maxLength: 24, nodes: Infinity, first: true }));
  }
  console.error(`${id}: ${moves === null ? 'UNSOLVED' : `${moves.length} moves`}, ${nodes} nodes`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), (moves ?? []).map(moveName).join(' ') + '\n');
}
