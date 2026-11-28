// png-squeeze: a lossless PNG re-encoder that writes every 1280x720 RGBA
// screenshot again in as few bytes as it can.
//
// Strategy, per image:
//   1. Decode the stored input PNG to raw RGBA.
//   2. Analyse it: opaque? grey? at most 256 distinct colours? one single
//      fully-transparent colour usable as a tRNS key?
//   3. Try every exact form the image allows: palette (count order and
//      luminance order) when it has at most 256 colours, grey / grey+alpha
//      when every pixel is grey, RGB / RGBA otherwise, with a tRNS key
//      instead of an alpha channel when the image allows it.
//   4. For each form try every filter choice: one fixed filter for all
//      rows, per-row minimum-sum, per-row fewest-distinct-pairs, and
//      per-row brute force (each filter weighed by a real deflate of the
//      row after the 32 KiB already written). Screen every choice with
//      zlib level 6 and keep the two smallest.
//   5. Refine the winner's filters: one more pass over its rows, each row
//      re-chosen by the real deflate cost of the three-row window around
//      it, so a filter that helps the next rows' matches wins.
//   6. Re-deflate the refined stream, the unrefined winner and the
//      runner-up at zlib level 9 under a few settings and keep the
//      smallest complete file.
//
// Deterministic: no clock, no randomness, no environment-dependent choice.
// Everything is budgeted by fixed amounts of work, never by time.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- CRC32
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(buf, start, end) {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

// ---------------------------------------------------------------- PNG io
function chunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  out[4] = type.charCodeAt(0);
  out[5] = type.charCodeAt(1);
  out[6] = type.charCodeAt(2);
  out[7] = type.charCodeAt(3);
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(out, 4, 8 + data.length));
  return out;
}

function pngOf(chunks) {
  const parts = [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])];
  let total = 8;
  for (const [type, data] of chunks) {
    const c = chunk(type, data);
    parts.push(c);
    total += c.length;
  }
  const out = new Uint8Array(total);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8; // bit depth
  d[9] = colourType;
  d[10] = 0; // compression
  d[11] = 0; // filter
  d[12] = 0; // interlace
  return d;
}

const BPP_OF = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(left, up, upLeft) {
  const p = left + up - upLeft;
  const pl = Math.abs(p - left);
  const pa = Math.abs(p - up);
  const pu = Math.abs(p - upLeft);
  if (pl <= pa && pl <= pu) return left;
  if (pa <= pu) return up;
  return upLeft;
}

// Unfilter one row (filter byte already stripped) into `out`.
function unfilter(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
    return;
  }
  if (type === 1) {
    for (let i = 0; i < n; i++) {
      const l = i >= bpp ? out[i - bpp] : 0;
      out[i] = (cur[i] + l) & 0xff;
    }
    return;
  }
  if (type === 2) {
    if (prev === null) {
      out.set(cur);
      return;
    }
    for (let i = 0; i < n; i++) out[i] = (cur[i] + prev[i]) & 0xff;
    return;
  }
  if (type === 3) {
    for (let i = 0; i < n; i++) {
      const l = i >= bpp ? out[i - bpp] : 0;
      const u = prev === null ? 0 : prev[i];
      out[i] = (cur[i] + ((l + u) >> 1)) & 0xff;
    }
    return;
  }
  // type 4: Paeth
  for (let i = 0; i < n; i++) {
    const l = i >= bpp ? out[i - bpp] : 0;
    const u = prev === null ? 0 : prev[i];
    const ul = prev === null || i < bpp ? 0 : prev[i - bpp];
    out[i] = (cur[i] + paeth(l, u, ul)) & 0xff;
  }
}

// Decode any bit-depth-8 non-interlaced PNG to RGBA bytes.
function decodePng(bytes) {
  if (bytes[0] !== 137 || bytes[1] !== 80 || bytes[2] !== 78 || bytes[3] !== 71) {
    throw new Error('not a PNG');
  }
  let off = 8;
  let width = 0;
  let height = 0;
  let colourType = 6;
  let bitDepth = 8;
  const idat = [];
  while (off + 8 <= bytes.length) {
    const len =
      (bytes[off] << 24) | (bytes[off + 1] << 16) | (bytes[off + 2] << 8) | bytes[off + 3];
    const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
    const data = bytes.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      width = (data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3];
      height = (data[4] << 24) | (data[5] << 16) | (data[6] << 8) | data[7];
      bitDepth = data[8];
      colourType = data[9];
      if (bitDepth !== 8 || data[12] !== 0) throw new Error('unsupported IHDR');
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
    off += 12 + len;
  }
  const bpp = BPP_OF[colourType];
  if (bpp === undefined) throw new Error('unsupported colour type ' + colourType);
  const total = idat.reduce((s, d) => s + d.length, 0);
  const joined = new Uint8Array(total);
  let at = 0;
  for (const d of idat) {
    joined.set(d, at);
    at += d.length;
  }
  const raw = inflateSync(joined);
  const stride = width * bpp;
  const rgba = new Uint8Array(width * height * 4);
  // Two row buffers, swapped each row, so no allocation inside the loop.
  let prev = new Uint8Array(stride);
  let cur = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const f = raw[y * (stride + 1)];
    const row = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    unfilter(f, row, y === 0 ? null : prev, bpp, cur);
    const base = y * width * 4;
    if (colourType === 6) {
      rgba.set(cur, base);
    } else if (colourType === 2) {
      for (let x = 0, s = 0, d = base; x < width; x++, s += 3, d += 4) {
        rgba[d] = cur[s];
        rgba[d + 1] = cur[s + 1];
        rgba[d + 2] = cur[s + 2];
        rgba[d + 3] = 255;
      }
    } else if (colourType === 0) {
      for (let x = 0, d = base; x < width; x++, d += 4) {
        rgba[d] = cur[x];
        rgba[d + 1] = cur[x];
        rgba[d + 2] = cur[x];
        rgba[d + 3] = 255;
      }
    } else if (colourType === 4) {
      for (let x = 0, s = 0, d = base; x < width; x++, s += 2, d += 4) {
        rgba[d] = cur[s];
        rgba[d + 1] = cur[s];
        rgba[d + 2] = cur[s];
        rgba[d + 3] = cur[s + 1];
      }
    } else {
      throw new Error('palette input not supported');
    }
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }
  return { rgba, width, height };
}

// ---------------------------------------------------------------- analysis
function analyse(rgba) {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const r = rgba[d];
    const g = rgba[d + 1];
    const b = rgba[d + 2];
    const a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!many) {
      const word = (r | (g << 8) | (b << 16) | (a << 24)) | 0;
      const k = counts.get(word);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(word, 1);
      } else {
        counts.set(word, k + 1);
      }
    }
  }
  let colours = null;
  if (!many) {
    colours = [];
    for (const [word, count] of counts) {
      colours.push({
        word,
        r: word & 0xff,
        g: (word >>> 8) & 0xff,
        b: (word >>> 16) & 0xff,
        a: (word >>> 24) & 0xff,
        count,
      });
    }
  }
  return { opaque, grey, colours };
}

// The one fully-transparent value usable as a tRNS key, or null.
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey
      ? rgba[d]
      : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey
      ? rgba[d]
      : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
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
  const lum = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  const entries = [...colours].sort((x, y) => {
    const tx = x.a === 255 ? 1 : 0;
    const ty = y.a === 255 ? 1 : 0;
    if (tx !== ty) return tx - ty;
    if (tx === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map();
  entries.forEach((c, i) => index.set(c.word, i));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns =
    transparent === 0
      ? null
      : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const word = (rgba[d] | (rgba[d + 1] << 8) | (rgba[d + 2] << 16) | (rgba[d + 3] << 24)) | 0;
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
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) {
      trns = Uint8Array.of(0, (key >>> 16) & 0xff, 0, (key >>> 8) & 0xff, 0, key & 0xff);
    }
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

// ---------------------------------------------------------------- filters
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
    return;
  }
  if (type === 1) {
    for (let i = 0; i < n; i++) {
      const l = i >= bpp ? cur[i - bpp] : 0;
      out[i] = (cur[i] - l) & 0xff;
    }
    return;
  }
  if (type === 2) {
    if (prev === null) {
      out.set(cur);
      return;
    }
    for (let i = 0; i < n; i++) out[i] = (cur[i] - prev[i]) & 0xff;
    return;
  }
  if (type === 3) {
    for (let i = 0; i < n; i++) {
      const l = i >= bpp ? cur[i - bpp] : 0;
      const u = prev === null ? 0 : prev[i];
      out[i] = (cur[i] - ((l + u) >> 1)) & 0xff;
    }
    return;
  }
  for (let i = 0; i < n; i++) {
    const l = i >= bpp ? cur[i - bpp] : 0;
    const u = prev === null ? 0 : prev[i];
    const ul = prev === null || i < bpp ? 0 : prev[i - bpp];
    out[i] = (cur[i] - paeth(l, u, ul)) & 0xff;
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v > 127 ? 256 - v : v;
  }
  return s;
}

const PAIR_SEEN = new Uint32Array(65536);
let pairStamp = 0;

function pairsOf(row) {
  pairStamp++;
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (PAIR_SEEN[pair] !== pairStamp) {
      PAIR_SEEN[pair] = pairStamp;
      n++;
    }
  }
  return n;
}

const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

// Filter `samples` (height rows of width*bpp) by `choice` into a new buffer:
// a fixed filter 0..4, or 'minsum', 'pairs' or 'brute' per row.
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = [];
  for (let t = 0; t < 5; t++) trial.push(new Uint8Array(stride));
  const rowWithByte = new Uint8Array(stride + 1);
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    const out = raw.subarray(at + 1, at + 1 + stride);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, out);
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    const dictOpts = before.length === 0 ? undefined : before;
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t]);
      let cost;
      if (choice === 'minsum') cost = signedSum(trial[t]);
      else if (choice === 'pairs') cost = pairsOf(trial[t]);
      else {
        rowWithByte[0] = t;
        rowWithByte.set(trial[t], 1);
        cost = deflateSync(rowWithByte, {
          level: BRUTE_LEVEL,
          memLevel: 9,
          dictionary: dictOpts,
        }).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw[at] = type;
    filterRow(type, cur, prev, bpp, out);
  }
  return raw;
}

// One more pass over the winner's rows: re-choose each row's filter by the
// real deflate cost of the three-row window around it (dictionary: the 32 KiB
// already written), so a filter that helps the next rows' matches wins.
// A one-row window is myopic and loses; three rows is the sweet spot.
function refineFilters(form, data, width, height) {
  const stride = width * form.bpp;
  const refined = new Uint8Array(data);
  const trial = new Uint8Array(stride);
  const winBuf = new Uint8Array(3 * (stride + 1));
  for (let y = 0; y < height; y++) {
    const cur = form.samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : form.samples.subarray((y - 1) * stride, y * stride);
    const w0 = Math.max(0, y - 1);
    const w1 = Math.min(height - 1, y + 1);
    const winStart = w0 * (stride + 1);
    const winEnd = (w1 + 1) * (stride + 1);
    const winLen = winEnd - winStart;
    const dictStart = Math.max(0, winStart - BRUTE_CONTEXT);
    const dict = refined.subarray(dictStart, winStart);
    const dictOpts = dict.length === 0 ? undefined : dict;
    let bestT = refined[y * (stride + 1)];
    let bestLen = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, form.bpp, trial);
      winBuf.set(refined.subarray(winStart, winEnd));
      winBuf[(y - w0) * (stride + 1)] = t;
      winBuf.set(trial, (y - w0) * (stride + 1) + 1);
      const len = deflateSync(winBuf.subarray(0, winLen), {
        level: 6,
        memLevel: 9,
        dictionary: dictOpts,
      }).length;
      if (len < bestLen) {
        bestLen = len;
        bestT = t;
      }
    }
    if (bestT !== refined[y * (stride + 1)]) {
      refined[y * (stride + 1)] = bestT;
      filterRow(bestT, cur, prev, form.bpp, refined.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)));
    }
  }
  return refined;
}

// ---------------------------------------------------------------- encode
const SCREEN = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };

function chunkOverhead(form) {
  return (
    (form.plte === null ? 0 : 12 + form.plte.length) +
    (form.trns === null ? 0 : 12 + form.trns.length)
  );
}

function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

function encodeImage(rgba, width, height) {
  const forms = formsOf(rgba);
  // Screen every (form, filter choice) at zlib level 6; keep the two best.
  // Palette forms only need unfiltered and minimum-sum: brute force never
  // won for a palette on the practice set, and it costs most of the time.
  const ranked = [];
  for (const form of forms) {
    const choices =
      form.colourType === 3 ? [0, 'minsum'] : [0, 1, 2, 3, 4, 'minsum', 'pairs', 'brute'];
    const overhead = chunkOverhead(form);
    for (const choice of choices) {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + overhead;
      ranked.push({ form, choice, data, bytes });
    }
  }
  ranked.sort((a, b) => a.bytes - b.bytes);
  const best = ranked[0];
  const second = ranked.length > 1 ? ranked[1] : null;
  // Refine the winner's filters, then re-deflate the refined stream, the
  // unrefined winner and the runner-up at level 9 under a few settings
  // and keep the smallest complete file.
  const refined = refineFilters(best.form, best.data, width, height);
  let winner = null;
  const candidates = [
    { form: best.form, data: refined },
    { form: best.form, data: best.data },
  ];
  if (second !== null) candidates.push({ form: second.form, data: second.data });
  for (const cand of candidates) {
    for (const opts of [
      { level: 9, memLevel: 9 },
      { level: 9, memLevel: 9, strategy: constants.Z_FILTERED },
      { level: 9, memLevel: 8 },
    ]) {
      const zlib = deflateSync(cand.data, opts);
      const png = pngOfForm(width, height, cand.form, new Uint8Array(zlib));
      if (winner === null || png.length < winner.length) winner = png;
    }
  }
  return winner;
}

// ---------------------------------------------------------------- main
function main() {
  const ids = readdirSync(INPUT).sort();
  for (const id of ids) {
    const image = decodePng(new Uint8Array(readFileSync(join(INPUT, id, 'image.png'))));
    const png = encodeImage(image.rgba, image.width, image.height);
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'image.png'), png);
  }
}

main();
