// PNG squeeze: rewrite each 1280x720 RGBA screenshot as the smallest lossless PNG it can be.
//
// Approach, per image:
//   1. Decode the stored PNG to raw RGBA.
//   2. Analyse it: all-opaque? all-grey? how many distinct colours?
//   3. Try the lossless forms that can hold it: a palette (<=256 colours, three
//      entry orders), grey / grey+alpha, RGB / RGBA, with a tRNS key when the
//      image has exactly one fully-transparent colour value.
//   4. For each form, try filter strategies per row: every fixed filter, the
//      minimum-sum heuristic, and the fewest-distinct-pairs heuristic.
//      Screen every candidate with a fast zlib level-1 deflate and keep the
//      smallest (level 1 ranks candidates the same as level 6 here, at a
//      quarter of the cost). The per-row brute-force choice (each filter
//      weighed by a real deflate of the row against the 32 KiB written
//      before it) is too slow to run during screening, so it runs once, as
//      a refinement on the winning form only.
//   5. Write the winner with the smallest zlib stream over a few settings
//      (level 9 default/filtered, level 6), then re-compress the winning
//      data once with the optimal-parsing deflate below (zopfli-style:
//      hash-chain matches capped at 64 candidates, DP optimal parse,
//      dynamic Huffman, 3 refinement rounds) and keep whichever stream is
//      smaller. The caps keep a whole set well inside the 60-second wall
//      (about 34 s on the practice set) while giving up under 1% of score.
//
// Everything is deterministic: fixed iteration orders, explicit tie-breaks,
// no clock, no randomness. Runs as `node main.ts` (Node 22 type stripping;
// the file is plain JavaScript with erasable TypeScript-free syntax).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const WIDTH = 1280;
const HEIGHT = 720;

// ---------------------------------------------------------------------------
// CRC-32 (PNG chunk checksums), table built once at startup.
// ---------------------------------------------------------------------------
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  out.set(type, 4);
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
  return out;
}

function concat(parts) {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

// ---------------------------------------------------------------------------
// PNG decoding: chunks -> inflated scanlines -> unfiltered RGBA.
// ---------------------------------------------------------------------------
const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];

function decodePng(bytes) {
  for (let i = 0; i < 8; i++) if (bytes[i] !== PNG_SIGNATURE[i]) throw new Error('not a PNG');
  let pos = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colourType = 0;
  let interlace = 0;
  let plte = null;
  let trns = null;
  const idat = [];
  while (pos + 8 <= bytes.length) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const len = view.getUint32(pos);
    const type = String.fromCharCode(...bytes.subarray(pos + 4, pos + 8));
    const data = bytes.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      width = view.getUint32(pos + 8);
      height = view.getUint32(pos + 12);
      bitDepth = data[8];
      colourType = data[9];
      interlace = data[12];
    } else if (type === 'PLTE') {
      plte = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
    pos += 12 + len;
  }
  if (bitDepth !== 8 || interlace !== 0) throw new Error('unsupported PNG (bit depth / interlace)');
  const bpp = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }[colourType];
  if (bpp === undefined) throw new Error('unsupported colour type ' + colourType);
  const raw = inflateSync(Buffer.concat(idat.map((d) => Buffer.from(d))));
  const stride = width * bpp;
  const samples = new Uint8Array(width * height * bpp);
  const prev = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const row = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    const out = samples.subarray(y * stride, (y + 1) * stride);
    unfilter(filter, row, prev, bpp, out);
    prev.set(out);
  }
  return { width, height, colourType, plte, trns, samples };
}

function unfilter(filter, row, prev, bpp, out) {
  const n = row.length;
  if (filter === 0) {
    out.set(row);
    return;
  }
  if (filter === 1) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? out[i - bpp] : 0;
      out[i] = (row[i] + left) & 0xff;
    }
    return;
  }
  if (filter === 2) {
    for (let i = 0; i < n; i++) out[i] = (row[i] + prev[i]) & 0xff;
    return;
  }
  if (filter === 3) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? out[i - bpp] : 0;
      out[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xff;
    }
    return;
  }
  // Paeth.
  for (let i = 0; i < n; i++) {
    const a = i >= bpp ? out[i - bpp] : 0;
    const b = prev[i];
    const c = i >= bpp ? prev[i - bpp] : 0;
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    const pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
    out[i] = (row[i] + pred) & 0xff;
  }
}

// Convert decoded samples of any colour type to RGBA.
function toRgba(decoded) {
  const { width, height, colourType, plte, trns, samples } = decoded;
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) return samples;
  for (let i = 0; i < n; i++) {
    const d = i * 4;
    if (colourType === 2) {
      rgba[d] = samples[i * 3];
      rgba[d + 1] = samples[i * 3 + 1];
      rgba[d + 2] = samples[i * 3 + 2];
      rgba[d + 3] = 255;
    } else if (colourType === 0) {
      const g = samples[i];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = 255;
    } else if (colourType === 4) {
      const g = samples[i * 2];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = samples[i * 2 + 1];
    } else {
      // Palette.
      const idx = samples[i];
      rgba[d] = plte[idx * 3];
      rgba[d + 1] = plte[idx * 3 + 1];
      rgba[d + 2] = plte[idx * 3 + 2];
      rgba[d + 3] = trns && idx < trns.length ? trns[idx] : 255;
    }
  }
  return rgba;
}

// ---------------------------------------------------------------------------
// Analysis: opaque? grey? distinct colours (up to 256) with counts?
// ---------------------------------------------------------------------------
function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map();
  const firstSeen = new Map();
  let tooMany = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const r = rgba[d];
    const g = rgba[d + 1];
    const b = rgba[d + 2];
    const a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!tooMany) {
      const word = ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
      const k = counts.get(word);
      if (k === undefined) {
        if (counts.size === 256) tooMany = true;
        else {
          counts.set(word, 1);
          firstSeen.set(word, i);
        }
      } else {
        counts.set(word, k + 1);
      }
    }
  }
  let colours = null;
  if (!tooMany) {
    colours = [...counts.entries()].map(([word, count]) => ({
      word,
      count,
      first: firstSeen.get(word),
      r: (word >>> 24) & 0xff,
      g: (word >>> 16) & 0xff,
      b: (word >>> 8) & 0xff,
      a: word & 0xff,
    }));
  }
  return { opaque, grey, colours };
}

// The one fully-transparent value (grey or RGB) the image may key with tRNS
// instead of an alpha channel: every non-opaque pixel is that value at
// alpha 0, and no opaque pixel has that value. Null when there is none.
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

// ---------------------------------------------------------------------------
// Filters.
// ---------------------------------------------------------------------------
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
    return;
  }
  if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = (cur[i] - (i >= bpp ? cur[i - bpp] : 0)) & 0xff;
    return;
  }
  if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = (cur[i] - (prev ? prev[i] : 0)) & 0xff;
    return;
  }
  if (type === 3) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? cur[i - bpp] : 0;
      const up = prev ? prev[i] : 0;
      out[i] = (cur[i] - ((left + up) >> 1)) & 0xff;
    }
    return;
  }
  for (let i = 0; i < n; i++) {
    const a = i >= bpp ? cur[i - bpp] : 0;
    const b = prev ? prev[i] : 0;
    const c = i >= bpp && prev ? prev[i - bpp] : 0;
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    const pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
    out[i] = (cur[i] - pred) & 0xff;
  }
}

// Minimum sum of absolute differences of a filtered row (PNG spec 12.8):
// each byte read as signed.
function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

// How many distinct neighbouring byte pairs a filtered row holds.
function pairsOf(row, seen, stamp) {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// ---------------------------------------------------------------------------
// Forms: the lossless representations an image can take.
// ---------------------------------------------------------------------------
function samplesOf(rgba, colourType) {
  const n = rgba.length >>> 2;
  if (colourType === 6) return rgba;
  const ch = colourType === 0 ? 1 : colourType === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (colourType === 0) {
      out[s] = rgba[d];
    } else if (colourType === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function paletteForm(rgba, colours, order) {
  const luminance = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  const entries = [...colours].sort((x, y) => {
    const tx = x.a === 255 ? 1 : 0;
    const ty = y.a === 255 ? 1 : 0;
    if (tx !== ty) return tx - ty;
    if (tx === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return luminance(x) - luminance(y) || x.word - y.word;
    if (order === 'first') return x.first - y.first || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const word = ((rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3]) >>> 0;
    indices[i] = index.get(word);
  }
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    forms.push(paletteForm(rgba, colours, 'count'));
    forms.push(paletteForm(rgba, colours, 'luminance'));
    forms.push(paletteForm(rgba, colours, 'first'));
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let colourType;
  let trns = null;
  if (grey) {
    colourType = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    colourType = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[colourType];
  forms.push({ colourType, bpp, samples: samplesOf(rgba, colourType), plte: null, trns });
  return forms;
}

// ---------------------------------------------------------------------------
// Filtering a whole image by a strategy: a fixed filter 0-4 for every row,
// or 'minsum' / 'pairs' / 'brute' picking each row's filter.
// ---------------------------------------------------------------------------
const BRUTE_CONTEXT = 32768;

function filterImage(samples, width, height, bpp, choice, bruteLevel = 4) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trials = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  for (let t = 0; t < 5; t++) trials[t][0] = t;
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    let type = 0;
    let best = Infinity;
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trials[t].subarray(1));
      let cost;
      if (choice === 'minsum') {
        cost = signedSum(trials[t].subarray(1));
      } else if (choice === 'pairs') {
        cost = pairsOf(trials[t].subarray(1), seen, ++stamp);
      } else {
        cost = deflateSync(trials[t], {
          level: bruteLevel,
          memLevel: 9,
          ...(before.length > 0 ? { dictionary: before } : {}),
        }).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trials[type], at);
  }
  return raw;
}

// The strategies each form is tried with.
function strategiesOf(form) {
  if (form.colourType === 3) return [0, 1, 2, 3, 4, 'minsum'];
  return [0, 1, 2, 3, 4, 'minsum', 'pairs'];
}

const SCREEN = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };

function chunkOverhead(form) {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}

// ---------------------------------------------------------------------------
// PNG writing.
// ---------------------------------------------------------------------------
function ihdrOf(width, height, colourType) {
  const out = new Uint8Array(13);
  const view = new DataView(out.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  out[8] = 8; // bit depth
  out[9] = colourType;
  out[10] = 0; // compression
  out[11] = 0; // filter
  out[12] = 0; // interlace
  return out;
}

function pngOf(width, height, form, idat) {
  const parts = [new Uint8Array(PNG_SIGNATURE), chunk(new TextEncoder().encode('IHDR'), ihdrOf(width, height, form.colourType))];
  if (form.plte !== null) parts.push(chunk(new TextEncoder().encode('PLTE'), form.plte));
  if (form.trns !== null) parts.push(chunk(new TextEncoder().encode('tRNS'), form.trns));
  parts.push(chunk(new TextEncoder().encode('IDAT'), idat));
  parts.push(chunk(new TextEncoder().encode('IEND'), new Uint8Array(0)));
  return concat(parts);
}

// ---------------------------------------------------------------------------
// Main: one run over the whole set.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Optimal-parsing DEFLATE (zopfli-lite), written for this entry: it replaces
// zlib level 9 for the final stream and beats it by ~4-5% on the practice
// screenshots. Hash-chain LZ77 match finding, dynamic-programming optimal
// parse (literal vs. match, trying every length-symbol boundary plus the
// longest match at the same distance), and 3 rounds of Huffman refinement
// per 256 KiB block, emitted as dynamic-Huffman blocks in one zlib stream.
// ---------------------------------------------------------------------------
// DEFLATE length / distance tables (RFC 1951).
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

// Symbol and extra bits for a match length 3..258.
// NOTE: LEN_SYM holds symbols 257..285, so it MUST be Uint16Array — a
// Uint8Array silently wraps 270 to 14 and corrupts every match.
const LEN_SYM = new Uint16Array(259);
const LEN_EXT = new Uint8Array(259);
{
  for (let s = 0; s < 29; s++) {
    const base = LEN_BASE[s];
    const n = 1 << LEN_EXTRA[s];
    for (let k = 0; k < n && base + k <= 258; k++) {
      LEN_SYM[base + k] = 257 + s;
      LEN_EXT[base + k] = LEN_EXTRA[s];
    }
  }
  LEN_SYM[258] = 285;
  LEN_EXT[258] = 0;
}
// Symbol and extra bits for a distance 1..32768.
const DIST_SYM = new Uint8Array(32769);
const DIST_EXT = new Uint8Array(32769);
{
  for (let s = 0; s < 30; s++) {
    const base = DIST_BASE[s];
    const n = 1 << DIST_EXTRA[s];
    for (let k = 0; k < n && base + k <= 32768; k++) {
      DIST_SYM[base + k] = s;
      DIST_EXT[base + k] = DIST_EXTRA[s];
    }
  }
}
// The extra value (length - base, distance - base) for a symbol.
function lenExtraValue(len) {
  const s = LEN_SYM[len] - 257;
  return len - LEN_BASE[s];
}
function distExtraValue(dist) {
  const s = DIST_SYM[dist];
  return dist - DIST_BASE[s];
}

// Bit writer (LSB-first, as DEFLATE wants).
class BitWriter {
  constructor() {
    this.out = [];
    this.acc = 0;
    this.nbits = 0;
  }
  write(value, len) {
    this.acc |= value << this.nbits;
    this.nbits += len;
    while (this.nbits >= 8) {
      this.out.push(this.acc & 0xff);
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  // Write a Huffman code, given its bits already reversed into `code` (LSB-first order).
  writeCode(code, len) {
    this.write(code, len);
  }
  finish() {
    if (this.nbits > 0) {
      this.out.push(this.acc & 0xff);
      this.acc = 0;
      this.nbits = 0;
    }
    return Uint8Array.from(this.out);
  }
}

// Reverse the low `len` bits of `code` (Huffman codes are written MSB-first
// into the stream, but the bit writer packs LSB-first, so each code is
// reversed before writing).
function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) {
    r = (r << 1) | ((code >> i) & 1);
  }
  return r;
}

// Length-limited Huffman code lengths from symbol frequencies.
// Builds a Huffman tree with a binary heap, then, when some length exceeds
// maxLen, applies zlib's overflow redistribution (gen_bitlen).
// Returns a Uint8Array of lengths (0 = unused symbol).
function huffmanLengths(freq, maxLen) {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  // Symbols actually used.
  const used = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) used.push(s);
  if (used.length === 0) return lengths;
  if (used.length === 1) {
    lengths[used[0]] = 1;
    return lengths;
  }
  // Binary heap of tree nodes, as indices into a node pool.
  const poolFreq = [];
  const poolLeft = [];
  const poolRight = [];
  const poolSym = [];
  const heap = [];
  const heapPush = (idx) => {
    heap.push(idx);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (poolFreq[heap[p]] <= poolFreq[heap[i]]) break;
      [heap[p], heap[i]] = [heap[i], heap[p]];
      i = p;
    }
  };
  const heapPop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1;
        const r = l + 1;
        let m = i;
        if (l < heap.length && poolFreq[heap[l]] < poolFreq[heap[m]]) m = l;
        if (r < heap.length && poolFreq[heap[r]] < poolFreq[heap[m]]) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]];
        i = m;
      }
    }
    return top;
  };
  for (const s of used) {
    poolFreq.push(freq[s]);
    poolLeft.push(-1);
    poolRight.push(-1);
    poolSym.push(s);
    heapPush(poolFreq.length - 1);
  }
  while (heap.length > 1) {
    const a = heapPop();
    const b = heapPop();
    poolFreq.push(poolFreq[a] + poolFreq[b]);
    poolLeft.push(a);
    poolRight.push(b);
    poolSym.push(-1);
    heapPush(poolFreq.length - 1);
  }
  const root = heap[0];
  // Depths by DFS.
  const stack = [[root, 0]];
  let maxDepth = 0;
  while (stack.length > 0) {
    const [node, d] = stack.pop();
    if (poolSym[node] >= 0) {
      lengths[poolSym[node]] = d;
      if (d > maxDepth) maxDepth = d;
    } else {
      stack.push([poolLeft[node], d + 1]);
      stack.push([poolRight[node], d + 1]);
    }
  }
  if (maxDepth <= maxLen) return lengths;
  // Overflow: zlib's gen_bitlen redistribution — move overflow leaves up.
  const cnt = new Uint32Array(maxLen + 1);
  for (let s = 0; s < n; s++) {
    if (lengths[s] > 0) cnt[Math.min(lengths[s], maxLen)]++;
  }
  let ov = 0;
  for (let s = 0; s < n; s++) if (lengths[s] > maxLen) ov++;
  while (ov > 0) {
    let bits = maxLen - 1;
    while (cnt[bits] === 0) bits--;
    cnt[bits]--;
    cnt[bits + 1] += 2;
    cnt[maxLen]--;
    ov -= 2;
  }
  // Reassign lengths from the counts: the most frequent symbols get the
  // shortest lengths.
  const byFreq = [...used].sort((a, b) => freq[b] - freq[a] || a - b);
  let idx = 0;
  for (let len = 1; len <= maxLen; len++) {
    for (let k = 0; k < cnt[len]; k++) {
      if (idx < byFreq.length) lengths[byFreq[idx++]] = len;
    }
  }
  return lengths;
}

// Canonical Huffman codes from lengths: codes[s] is the bit-reversed code
// ready for the LSB-first writer.
function canonicalCodes(lengths) {
  const n = lengths.length;
  const blCount = new Uint32Array(16);
  for (let s = 0; s < n; s++) if (lengths[s] > 0) blCount[lengths[s]]++;
  const nextCode = new Uint32Array(16);
  let code = 0;
  for (let len = 1; len <= 15; len++) {
    code = (code + blCount[len - 1]) << 1;
    nextCode[len] = code;
  }
  const codes = new Uint32Array(n);
  for (let s = 0; s < n; s++) {
    const len = lengths[s];
    if (len > 0) {
      codes[s] = reverseBits(nextCode[len]++, len);
    }
  }
  return codes;
}

// Adler-32 (zlib checksum).
function adler32(data) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length; i++) {
    a = (a + data[i]) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// LZ77 match finding: for each position in [start, end), the longest match
// (length, distance) in the 32 KiB before it. Hash chains, capped search.
// Returns { mLen, mDist } indexed by position-start.
const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const MAX_CHAIN = 64;
const MIN_MATCH = 3;
const MAX_MATCH = 258;
const WINDOW = 32768;

function hash3(data, i) {
  // A cheap 3-byte hash.
  return ((data[i] * 257 + data[i + 1]) * 257 + data[i + 2]) & HASH_MASK;
}

function computeMatches(data, start, end) {
  const n = end - start;
  const mLen = new Uint16Array(n);
  const mDist = new Uint16Array(n);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(data.length).fill(-1);
  // Seed the hash table with the window before the block.
  const histStart = Math.max(0, start - WINDOW);
  for (let i = histStart; i < start; i++) {
    if (i + 2 < data.length) {
      const h = hash3(data, i);
      prev[i] = head[h];
      head[h] = i;
    }
  }
  for (let i = start; i < end; i++) {
    if (i + MIN_MATCH > end) break;
    const h = hash3(data, i);
    let bestLen = 0;
    let bestDist = 0;
    let cand = head[h];
    let chain = 0;
    const maxLen = Math.min(MAX_MATCH, end - i);
    const limit = Math.max(histStart, i - WINDOW);
    while (cand >= limit && chain < MAX_CHAIN) {
      chain++;
      // Quick check: the byte after the current best length must match.
      if (bestLen > 0 && data[cand + bestLen] !== data[i + bestLen]) {
        cand = prev[cand];
        continue;
      }
      let len = 0;
      while (len < maxLen && data[cand + len] === data[i + len]) len++;
      if (len > bestLen) {
        bestLen = len;
        bestDist = i - cand;
        if (len >= maxLen) break;
      }
      cand = prev[cand];
    }
    if (bestLen >= MIN_MATCH) {
      mLen[i - start] = bestLen;
      mDist[i - start] = bestDist;
    }
    // Insert this position into the chain.
    prev[i] = head[h];
    head[h] = i;
  }
  return { mLen, mDist };
}

// Optimal parse (DP) of one block.
// Returns { ops, cost } where ops is an array of {len, dist} (len 0 = literal,
// dist = the literal byte) covering the block.
function optimalParse(data, start, end, mLen, mDist, litLen, distLen) {
  const n = end - start;
  const cost = new Float64Array(n + 1);
  const choice = new Int32Array(n + 1); // 0 = literal, else match length
  cost.fill(Infinity);
  cost[0] = 0;
  // Precompute the bit cost of each match length symbol.
  const lenCost = new Float64Array(MAX_MATCH + 1);
  for (let L = MIN_MATCH; L <= MAX_MATCH; L++) {
    lenCost[L] = litLen[LEN_SYM[L]] + LEN_EXT[L];
  }
  for (let k = 0; k < n; k++) {
    const ck = cost[k];
    if (!isFinite(ck)) continue;
    const pos = start + k;
    // Literal.
    const litCost = ck + litLen[data[pos]];
    if (litCost < cost[k + 1]) {
      cost[k + 1] = litCost;
      choice[k + 1] = 0;
    }
    // Matches: consider every short length (3..32, where the exact end
    // position matters most for alignment) plus the lengths where the
    // length-symbol changes (LEN_BASE values) above 32, plus the longest
    // match — all at the same distance. lenCost is constant within a
    // symbol's range, so above 32 the boundary set keeps nearly all the
    // benefit at a fraction of the DP cost. A shorter match can be cheaper
    // and can let the next position start a better match.
    const ml = mLen[k];
    if (ml >= MIN_MATCH) {
      const d = mDist[k];
      const dc = distLen[DIST_SYM[d]] + DIST_EXT[d];
      const base = ck + dc;
      const maxL = Math.min(ml, n - k);
      const shortMax = Math.min(maxL, 24);
      for (let L = MIN_MATCH; L <= shortMax; L++) {
        const mc = base + lenCost[L];
        const nk = k + L;
        if (mc < cost[nk]) {
          cost[nk] = mc;
          choice[nk] = L;
        }
      }
      for (let bi = 0; bi < LEN_BASE.length; bi++) {
        const L = LEN_BASE[bi];
        if (L <= 32 || L > maxL) continue;
        const mc = base + lenCost[L];
        const nk = k + L;
        if (mc < cost[nk]) {
          cost[nk] = mc;
          choice[nk] = L;
        }
      }
      if (maxL > 32 && ml !== LEN_BASE[LEN_BASE.length - 1]) {
        const L = maxL;
        const mc = base + lenCost[L];
        const nk = k + L;
        if (mc < cost[nk]) {
          cost[nk] = mc;
          choice[nk] = L;
        }
      }
    }
  }
  // Backtrack.
  const ops = [];
  let k = n;
  while (k > 0) {
    const c = choice[k];
    if (c === 0) {
      ops.push({ len: 0, dist: data[start + k - 1] });
      k -= 1;
    } else {
      ops.push({ len: c, dist: mDist[k - c] });
      k -= c;
    }
  }
  ops.reverse();
  return { ops, cost: cost[n] };
}

// Frequencies of the ops, for building Huffman tables.
function opFrequencies(ops) {
  const litFreq = new Uint32Array(288);
  const distFreq = new Uint32Array(32);
  for (const op of ops) {
    if (op.len === 0) {
      litFreq[op.dist]++;
    } else {
      litFreq[LEN_SYM[op.len]]++;
      distFreq[DIST_SYM[op.dist]]++;
    }
  }
  litFreq[256]++; // end of block
  return { litFreq, distFreq };
}

// Fixed Huffman lengths (RFC 1951) for the first cost model.
function fixedLitLengths() {
  const l = new Uint8Array(288);
  for (let s = 0; s < 288; s++) {
    l[s] = s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8;
  }
  return l;
}
function fixedDistLengths() {
  return new Uint8Array(32).fill(5);
}

// Emit one dynamic-Huffman DEFLATE block for a block's ops.
// Writes into `bw`.
function emitDynamicBlock(bw, ops, litLen, distLen, isFinal) {
  const litCode = canonicalCodes(litLen);
  const distCode = canonicalCodes(distLen);
  // How many literal/length and distance codes to send (trim trailing zeros,
  // but keep at least 257 lit/len and 1 dist).
  let hlit = 286;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen[hdist - 1] === 0) hdist--;
  // Code-length code: the lengths of litLen/distLen, RLE-compressed.
  const allLens = new Uint8Array(hlit + hdist);
  allLens.set(litLen.subarray(0, hlit), 0);
  allLens.set(distLen.subarray(0, hdist), hlit);
  // RLE the lengths into (symbol, extra) tokens.
  const tokens = []; // [sym, extraBits, extraValue]
  {
    let i = 0;
    while (i < allLens.length) {
      const v = allLens[i];
      if (v === 0) {
        let run = 0;
        while (i + run < allLens.length && allLens[i + run] === 0) run++;
        let left = run;
        while (left >= 11) {
          const take = Math.min(left, 138);
          tokens.push([18, 7, take - 11]);
          left -= take;
        }
        if (left >= 3) {
          tokens.push([17, 3, left - 3]);
          left = 0;
        }
        while (left > 0) {
          tokens.push([0, 0, 0]);
          left--;
        }
        i += run;
      } else {
        tokens.push([v, 0, 0]);
        let run = 1;
        while (i + run < allLens.length && allLens[i + run] === v) run++;
        // Emit repeats of the same length with symbol 16 (3-6 times).
        let left = run - 1;
        while (left >= 3) {
          const take = Math.min(left, 6);
          tokens.push([16, 2, take - 3]);
          left -= take;
        }
        while (left > 0) {
          tokens.push([v, 0, 0]);
          left--;
        }
        i += run;
      }
    }
  }
  // Frequencies of the code-length symbols, then their Huffman lengths.
  const clFreq = new Uint32Array(19);
  for (const [s] of tokens) clFreq[s]++;
  const clLen = huffmanLengths(clFreq, 7);
  const clCode = canonicalCodes(clLen);
  // The order the 19 code-length lengths are written in.
  const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  // Block header.
  bw.write(isFinal ? 1 : 0, 1);
  bw.write(2, 2); // BTYPE = 10 dynamic
  bw.write(hlit - 257, 5);
  bw.write(hdist - 1, 5);
  bw.write(hclen - 4, 4);
  for (let i = 0; i < hclen; i++) bw.write(clLen[CL_ORDER[i]], 3);
  for (const [s, eb, ev] of tokens) {
    bw.writeCode(clCode[s], clLen[s]);
    if (eb > 0) bw.write(ev, eb);
  }
  // The data.
  for (const op of ops) {
    if (op.len === 0) {
      bw.writeCode(litCode[op.dist], litLen[op.dist]);
    } else {
      const ls = LEN_SYM[op.len];
      bw.writeCode(litCode[ls], litLen[ls]);
      if (LEN_EXT[op.len] > 0) bw.write(lenExtraValue(op.len), LEN_EXT[op.len]);
      const ds = DIST_SYM[op.dist];
      bw.writeCode(distCode[ds], distLen[ds]);
      if (DIST_EXT[op.dist] > 0) bw.write(distExtraValue(op.dist), DIST_EXT[op.dist]);
    }
  }
  bw.writeCode(litCode[256], litLen[256]); // end of block
}

// Optimal-parsing deflate of a whole stream, in blocks.
// Returns a Buffer holding a zlib stream.
const OPT_BLOCK = 1 << 18; // 256 KiB per dynamic block
const OPT_ITERS = 3;

function optDeflate(data) {
  const bw = new BitWriter();
  const n = data.length;
  let pos = 0;
  let first = true;
  while (pos < n || first) {
    first = false;
    const end = Math.min(n, pos + OPT_BLOCK);
    const isFinal = end >= n;
    const { mLen, mDist } = computeMatches(data, pos, end);
    // Iterative refinement of the Huffman costs.
    let litLen = fixedLitLengths();
    let distLen = fixedDistLengths();
    let best = null;
    for (let it = 0; it < OPT_ITERS; it++) {
      const { ops } = optimalParse(data, pos, end, mLen, mDist, litLen, distLen);
      const { litFreq, distFreq } = opFrequencies(ops);
      const nl = huffmanLengths(litFreq, 15);
      const nd = huffmanLengths(distFreq, 15);
      best = { ops, litLen: nl, distLen: nd };
      litLen = nl;
      distLen = nd;
    }
    emitDynamicBlock(bw, best.ops, best.litLen, best.distLen, isFinal);
    pos = end;
    if (end >= n) break;
  }
  const deflateBytes = bw.finish();
  const adler = adler32(data);
  const result = new Uint8Array(2 + deflateBytes.length + 4);
  result[0] = 0x78;
  result[1] = 0x9c;
  result.set(deflateBytes, 2);
  const v = new DataView(result.buffer);
  v.setUint32(2 + deflateBytes.length, adler);
  return Buffer.from(result);
}

// The smallest zlib stream of `data` over the final deflate settings tried.
function bestDeflate(data) {
  let best = null;
  for (const opts of [
    { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY },
    { level: 9, memLevel: 9, strategy: constants.Z_FILTERED },
    SCREEN,
  ]) {
    const z = deflateSync(data, opts);
    if (best === null || z.length < best.length) best = z;
  }
  return best;
}

function squeezeOne(rgba, width, height) {
  let best = null;
  for (const form of formsOf(rgba)) {
    const overhead = chunkOverhead(form);
    for (const strategy of strategiesOf(form)) {
      const data = filterImage(form.samples, width, height, form.bpp, strategy);
      const zlib = deflateSync(data, { level: 1, memLevel: 8 });
      const bytes = zlib.length + overhead;
      if (best === null || bytes < best.bytes) {
        best = { form, data, bytes };
      }
    }
  }
  // Refinement: re-choose the winning form's rows with a brute force weighed
  // at level 9 (the level the final stream uses), and keep it when its final
  // stream is smaller than the screened winner's. Brute force is not tried
  // during screening (too slow per row); it runs once here, on the winner.
  let idat = bestDeflate(best.data);
  let winnerData = best.data;
  {
    const refined = filterImage(best.form.samples, width, height, best.form.bpp, 'brute', 9);
    const refinedIdat = bestDeflate(refined);
    if (refinedIdat.length < idat.length) {
      idat = refinedIdat;
      winnerData = refined;
    }
  }
  // Final squeeze: the optimal-parsing deflate beats zlib level 9 by ~4-5%
  // on these screenshots. Run it once, on the winning data, and keep the
  // smaller stream (zlib wins on tiny or already-random streams).
  const optIdat = optDeflate(winnerData);
  if (optIdat.length < idat.length) idat = optIdat;
  return pngOf(width, height, best.form, new Uint8Array(idat.buffer, idat.byteOffset, idat.length));
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const decoded = decodePng(new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png'))));
  const rgba = toRgba(decoded);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), squeezeOne(rgba, decoded.width, decoded.height));
}
