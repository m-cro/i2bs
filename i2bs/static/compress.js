// Compressing and converting uploads in the browser, metadata kept.
//
// Loaded by the page on the first upload; the page provides SHRINK_TARGET (the
// most a file may weigh, a little under the server's limit) and STATIC_URL, and
// calls compressImage(file) for every upload.
//
// - The image only ever becomes banners, a few source pixels each, so every upload
//   goes up as a JPEG at quality 0.8 (lower if it must, to fit the limit): JPEGs are
//   re-encoded, and PNGs, WebPs, HEICs and TIFFs converted. A copy is kept only if
//   it saves at least 10% (a JPEG loses a little each time it's re-encoded), and
//   always for formats the server would otherwise have to convert. HEIC and TIFF
//   are decoded with bundled decoders (static/vendor/), fetched only when needed.
// - Nothing is shrunk below what the biggest build can use (BUILD_MAX_W x
//   BUILD_MAX_H source pixels across a whole image), unless it must be, to fit.
// - Canvas pixels are premultiplied, so images with transparent pixels (an alpha
//   channel alone doesn't count: screenshots often have a fully opaque one) and
//   animated or multi-page ones are left as they are unless they're over the limit,
//   and then stay PNG.
// - A canvas re-encode drops all metadata, so the original's EXIF, XMP, IPTC (from
//   JPEGs), comments and PNG text (as JPEG comments, "keyword: text") are copied into
//   the new file. Color profiles are copied only for HEIC and TIFF, whose pixels the
//   bundled decoders leave as they are; the browser converts everything else to sRGB
//   as it decodes it.

const PNG_SIG = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
const KEEP_PNG_CHUNKS = ['tEXt', 'zTXt', 'iTXt', 'eXIf', 'tIME'];
const XMP_JPEG_HEADER = 'http://ns.adobe.com/xap/1.0/\0';
const BITMAP_OPTIONS = { premultiplyAlpha: 'none', colorSpaceConversion: 'none' };
const IOS_CANVAS_PIXELS = 16e6;  // iOS Safari's canvas area cap is about 16.7 megapixels
const LOSSY_QUALITY = 0.8;        // JPEG quality for uploads (0.7 and 0.6 if it must, to fit)
// The most source pixels any build samples: 300 blocks x 3 banners x 10 px across,
// 160 blocks x 20 px down (the server's limits and its per-banner patch size).
const BUILD_MAX_W = 9000, BUILD_MAX_H = 3200;

// ---- bytes ----
const CRC_TABLE = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
function crc32(b) {
  let c = 0xFFFFFFFF;
  for (let i = 0; i < b.length; i++) c = CRC_TABLE[(c ^ b[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}
function concatBytes(parts) {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}
const ascii = (str) => Uint8Array.from(str, ch => ch.charCodeAt(0));
const text = (b, at, n) => String.fromCharCode(...b.subarray(at, at + n));
const view = (b) => new DataView(b.buffer, b.byteOffset, b.byteLength);
async function zlib(data) {
  const stream = new Blob([data]).stream().pipeThrough(new CompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// JPEG segments before the image data: [{marker, start, end}], or null if not a JPEG
function jpegSegments(b) {
  if (b[0] !== 0xFF || b[1] !== 0xD8) return null;
  const segs = [];
  for (let i = 2; i + 4 <= b.length;) {
    if (b[i] !== 0xFF) return null;
    const marker = b[i + 1];
    if (marker === 0xFF) { i++; continue; }  // fill byte
    if (marker === 0xDA || marker === 0xD9) break;  // start of scan / end of image
    const end = i + 2 + ((b[i + 2] << 8) | b[i + 3]);
    segs.push({ marker, start: i, end });
    i = end;
  }
  return segs;
}
// PNG chunks: [{type, start, end}] spanning length, type, data and CRC, or null if not a PNG
function pngChunks(b) {
  if (!PNG_SIG.every((x, i) => b[i] === x)) return null;
  const v = view(b), chunks = [];
  for (let i = 8; i + 12 <= b.length;) {
    const end = i + 12 + v.getUint32(i);
    if (end > b.length) return null;
    chunks.push({ type: text(b, i + 4, 4), start: i, end });
    i = end;
  }
  return chunks;
}
// A JPEG segment, or null if it's over the format's 64 KB segment limit
function jpegSegment(marker, data) {
  const len = data.length + 2;
  return len > 0xFFFF ? null : concatBytes([Uint8Array.of(0xFF, marker, len >> 8, len & 0xFF), data]);
}
function pngChunk(type, data) {
  const body = concatBytes([ascii(type), data]), out = new Uint8Array(body.length + 8), v = view(out);
  v.setUint32(0, data.length); out.set(body, 4); v.setUint32(body.length + 4, crc32(body));
  return out;
}

// ---- EXIF ----
// The EXIF fields a resize affects (orientation, pixel width/height) in a TIFF block at `tiff`
function exifFields(b, tiff) {
  const v = view(b), fields = {};
  let le = true;
  const u16 = (p) => v.getUint16(p, le), u32 = (p) => v.getUint32(p, le);
  const walk = (ifd, depth) => {
    const n = u16(tiff + ifd);
    for (let k = 0; k < n; k++) {
      const e = tiff + ifd + 2 + 12 * k, tag = u16(e);
      if (tag === 0x8769 && depth === 0) walk(u32(e + 8), 1);  // the Exif sub-IFD
      else if (tag === 0x0112 || tag === 0xA002 || tag === 0xA003) fields[tag] = { pos: e + 8, long: u16(e + 2) === 4 };
    }
  };
  try { le = v.getUint16(tiff) === 0x4949; walk(u32(tiff + 4), 0); } catch (_) { /* malformed EXIF: leave it untouched */ }
  return {
    get: (tag) => fields[tag] ? (fields[tag].long ? u32(fields[tag].pos) : u16(fields[tag].pos)) : null,
    set: (tag, x) => { const f = fields[tag]; if (f) f.long ? v.setUint32(f.pos, x, le) : v.setUint16(f.pos, x, le); },
  };
}

// TIFF field types -> bytes per value (BYTE, ASCII, SHORT, LONG, RATIONAL, SBYTE,
// UNDEFINED, SSHORT, SLONG, SRATIONAL, FLOAT, DOUBLE, IFD)
const TIFF_TYPE_SIZES = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4];
const EXIF_POINTERS = [0x8769, 0x8825, 0xA005];  // Exif, GPS and Interop sub-IFDs
// Tags that describe a TIFF file's own pixel layout (sizes, strips, tiles, compression,
// sample format...), or metadata carried separately (XMP, IPTC, Photoshop, ICC).
// Same list as convert.py.
const TIFF_ONLY_TAGS = new Set([
  254, 255, 256, 257, 258, 259, 262, 263, 264, 265, 266, 273, 277, 278, 279, 280, 281, 284, 290, 291,
  292, 293, 317, 318, 319, 320, 321, 322, 323, 324, 325, 330, 332, 334, 338, 339, 340, 341, 347, 529,
  530, 531, 532, 700, 33723, 34377, 34675, 37724,
]);

// A standalone EXIF block (a small TIFF) from parsed IFDs, in the same byte order
function buildExif(le, ifd0) {
  const ifds = [];
  let size = 8;
  const plan = ({ entries, nested }) => {
    const all = entries.map(e => ({ ...e }));
    for (const [tag, sub] of Object.entries(nested)) all.push({ tag: +tag, type: 4, count: 1, sub });
    all.sort((a, b) => a.tag - b.tag);
    const at = size;
    size += 2 + 12 * all.length + 4;
    for (const e of all) if (!e.sub && e.value.length > 4) { e.at = size; size += e.value.length + (e.value.length & 1); }
    ifds.push({ at, all });
    for (const e of all) if (e.sub) e.at = plan(e.sub);
    return at;
  };
  plan(ifd0);
  const out = new Uint8Array(size), v = view(out);
  out.set(le ? [0x49, 0x49, 42, 0] : [0x4D, 0x4D, 0, 42]);
  v.setUint32(4, 8, le);
  for (const { at, all } of ifds) {
    v.setUint16(at, all.length, le);
    all.forEach((e, k) => {
      const p = at + 2 + 12 * k;
      v.setUint16(p, e.tag, le); v.setUint16(p + 2, e.type, le); v.setUint32(p + 4, e.count, le);
      if (e.sub || e.value.length > 4) v.setUint32(p + 8, e.at, le);
      if (!e.sub) out.set(e.value, e.value.length > 4 ? e.at : p + 8);
    });
  }
  return out;
}

// ---- metadata to copy into the new file ----
// [{bytes, tiff, icc}]: `tiff` is the EXIF offset in `bytes` (or -1); `icc` marks a
// color profile, which replaces the canvas's own.
async function metadataBlocks(kind, { exif, xmp, icc }) {
  const blocks = [], jpeg = kind === 'jpeg';
  const add = (bytes, extra) => { if (bytes) blocks.push({ bytes, tiff: -1, ...extra }); };
  if (exif) add(jpeg ? jpegSegment(0xE1, concatBytes([ascii('Exif\0\0'), exif])) : pngChunk('eXIf', exif), { tiff: jpeg ? 10 : 8 });
  if (xmp) {
    add(jpeg ? jpegSegment(0xE1, concatBytes([ascii(XMP_JPEG_HEADER), xmp]))
      : pngChunk('iTXt', concatBytes([ascii('XML:com.adobe.xmp\0\0\0\0\0'), xmp])));  // keyword, uncompressed, no language
  }
  if (icc && text(icc, 16, 4) === 'RGB ') {  // the canvas is RGB; a CMYK or gray profile wouldn't fit
    if (jpeg) {
      const n = Math.ceil(icc.length / 65519);
      for (let k = 0; k < n; k++) {
        add(jpegSegment(0xE2, concatBytes([ascii('ICC_PROFILE\0'), Uint8Array.of(k + 1, n), icc.subarray(k * 65519, (k + 1) * 65519)])), { icc: true });
      }
    } else add(pngChunk('iCCP', concatBytes([ascii('icc\0\0'), await zlib(icc)])), { icc: true });
  }
  return blocks;
}

// A PNG's metadata chunks as JPEG segments: eXIf as EXIF, the XMP packet as XMP,
// other text as comments ("keyword: text"). tIME goes: EXIF has the dates.
async function inflate(data) {
  const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
async function pngBlocksAsJpeg(blocks) {
  let exif = null, xmp = null;
  const comments = [], latin1 = new TextDecoder('latin1'), utf8 = new TextDecoder();
  for (const { bytes } of blocks) {
    const type = text(bytes, 4, 4), data = bytes.subarray(8, bytes.length - 4);
    const nul = data.indexOf(0);
    if (type === 'eXIf') { exif = data; continue; }
    if (nul < 0) continue;
    const keyword = latin1.decode(data.subarray(0, nul));
    try {
      if (type === 'tEXt') comments.push(`${keyword}: ${latin1.decode(data.subarray(nul + 1))}`);
      else if (type === 'zTXt') comments.push(`${keyword}: ${latin1.decode(await inflate(data.subarray(nul + 2)))}`);
      else if (type === 'iTXt') {
        const compressed = data[nul + 1] === 1;
        const lang = data.indexOf(0, nul + 3), translated = data.indexOf(0, lang + 1);
        if (lang < 0 || translated < 0) continue;
        let body = data.subarray(translated + 1);
        if (compressed) body = await inflate(body);
        if (keyword === 'XML:com.adobe.xmp') xmp = body;
        else comments.push(`${keyword}: ${utf8.decode(body)}`);
      }
    } catch (_) { /* a damaged text chunk: leave it out */ }
  }
  const out = await metadataBlocks('jpeg', { exif, xmp });
  const enc = new TextEncoder();
  for (const c of comments) out.push({ bytes: jpegSegment(0xFE, enc.encode(c).subarray(0, 65533)), tiff: -1 });
  return out;
}

// ---- reading each format ----
// Returns what compressImage needs:
//   kind ('jpeg' or 'png') and blocks, for JPEG and PNG (the output format is the input's)
//   or converted: true, raw metadata, lossless and alpha, for formats that get converted
//   w, h: the stored pixel size; onlyToFit: only re-encode if over the limit
//   decode(bytes) for HEIC and TIFF, upright: whether decoded pixels are already upright

function readJpeg(b, segs) {
  const sof = segs.find(s => s.marker >= 0xC0 && s.marker <= 0xCF && ![0xC4, 0xC8, 0xCC].includes(s.marker));
  if (!sof) return null;
  const blocks = segs
    // not APP0 (JFIF, the new file has its own), APP2 (color profile and multi-picture
    // offsets) or APP14 (Adobe color transform): those describe the old encoding
    .filter(s => (s.marker >= 0xE1 && s.marker <= 0xEF && s.marker !== 0xE2 && s.marker !== 0xEE) || s.marker === 0xFE)
    .map(s => {
      const bytes = b.slice(s.start, s.end);
      return { bytes, tiff: s.marker === 0xE1 && text(bytes, 4, 6) === 'Exif\0\0' ? 10 : -1 };
    });
  return { kind: 'jpeg', blocks, w: (b[sof.start + 7] << 8) | b[sof.start + 8], h: (b[sof.start + 5] << 8) | b[sof.start + 6] };
}

function readPng(b, chunks) {
  if (chunks[0]?.type !== 'IHDR') return null;
  const v = view(b);
  const blocks = chunks.filter(c => KEEP_PNG_CHUNKS.includes(c.type))
    .map(c => ({ bytes: b.slice(c.start, c.end), tiff: c.type === 'eXIf' ? 8 : -1 }));
  // Re-encoding would lose frames after the first (APNG). An alpha channel is often
  // fully opaque (screenshots): compressImage checks the pixels before keeping it PNG.
  // 16-bit precision and wide-gamut color don't matter: it all becomes banners.
  const onlyToFit = chunks.some(c => c.type === 'acTL');
  const maybeAlpha = b[25] === 4 || b[25] === 6 || chunks.some(c => c.type === 'tRNS');
  return { kind: 'png', blocks, w: v.getUint32(16), h: v.getUint32(20), onlyToFit, maybeAlpha };
}

function readWebp(b) {
  if (text(b, 0, 4) !== 'RIFF' || text(b, 8, 4) !== 'WEBP') return null;
  const v = view(b);
  let w = 0, h = 0, lossless = false, alpha = false, animated = false, exif = null, xmp = null;
  for (let i = 12; i + 8 <= b.length;) {
    const type = text(b, i, 4), size = v.getUint32(i + 4, true), d = i + 8;
    if (d + size > b.length) return null;
    if (type === 'VP8X') {
      alpha = !!(b[d] & 0x10); animated = !!(b[d] & 0x02);
      w = 1 + (b[d + 4] | b[d + 5] << 8 | b[d + 6] << 16); h = 1 + (b[d + 7] | b[d + 8] << 8 | b[d + 9] << 16);
    } else if (type === 'VP8 ' && !w) {
      w = v.getUint16(d + 6, true) & 0x3FFF; h = v.getUint16(d + 8, true) & 0x3FFF;
    } else if (type === 'VP8L') {
      lossless = true;
      if (!w) { const bits = v.getUint32(d + 1, true); w = (bits & 0x3FFF) + 1; h = ((bits >>> 14) & 0x3FFF) + 1; }
    } else if (type === 'ALPH') alpha = true;
    else if (type === 'EXIF') exif = b.subarray(d, d + size);
    else if (type === 'XMP ') xmp = b.subarray(d, d + size);
    i = d + size + (size & 1);
  }
  if (exif && text(exif, 0, 6) === 'Exif\0\0') exif = exif.subarray(6);  // some writers add the JPEG header
  // The browser decodes WebPs to sRGB, so their color profile no longer applies
  return { converted: true, raw: { exif, xmp }, lossless, maybeAlpha: alpha, w, h, onlyToFit: animated };
}

// ISO base media boxes in b[start, end): [{type, start (of the payload), end}]
function isoBoxes(b, start, end) {
  const v = view(b), boxes = [];
  for (let i = start; i + 8 <= end;) {
    let size = v.getUint32(i), header = 8;
    if (size === 1) { size = Number(v.getBigUint64(i + 8)); header = 16; } else if (size === 0) size = end - i;
    if (size < header || i + size > end) break;
    boxes.push({ type: text(b, i + 4, 4), start: i + header, end: i + size });
    i += size;
  }
  return boxes;
}

// A HEIC's EXIF, XMP and color profile: the items (and colr property) belonging to
// its primary image, found through the meta box's item info, locations and references
function heifMetadata(b) {
  const v = view(b);
  const meta = isoBoxes(b, 0, b.length).find(x => x.type === 'meta');
  if (!meta) return {};
  const kids = isoBoxes(b, meta.start + 4, meta.end), find = (type) => kids.find(k => k.type === type);
  let p = 0;
  const num = (n) => { let x = 0; for (let k = 0; k < n; k++) x = x * 256 + b[p + k]; p += n; return x; };

  const pitm = find('pitm');
  if (pitm) p = pitm.start + 4;
  const primary = pitm ? num(b[pitm.start] ? 4 : 2) : 0;

  const items = new Map();  // id -> {type, contentType}
  const iinf = find('iinf');
  if (iinf) {
    for (const infe of isoBoxes(b, iinf.start + 4 + (b[iinf.start] ? 4 : 2), iinf.end)) {
      const version = b[infe.start];
      if (infe.type !== 'infe' || version < 2) continue;
      p = infe.start + 4;
      const id = num(version === 2 ? 2 : 4);
      p += 2;  // protection index
      const type = text(b, p, 4);
      p += 4;
      const cstring = () => { const s = p; while (p < infe.end && b[p]) p++; return text(b, s, p++ - s); };
      cstring();  // item name
      items.set(id, { type, contentType: type === 'mime' ? cstring() : '' });
    }
  }

  const locations = new Map();  // id -> {method, extents: [[offset, length]]}
  const iloc = find('iloc'), idat = find('idat');
  if (iloc) {
    p = iloc.start;
    const version = b[p];
    p += 4;
    const offsetSize = b[p] >> 4, lengthSize = b[p] & 15, baseSize = b[p + 1] >> 4, indexSize = version ? b[p + 1] & 15 : 0;
    p += 2;
    for (let count = num(version < 2 ? 2 : 4); count > 0; count--) {
      const id = num(version < 2 ? 2 : 4), method = version ? num(2) & 15 : 0;
      num(2);  // data reference index
      const base = num(baseSize), extents = [];
      for (let n = num(2); n > 0; n--) {
        if (version && indexSize) num(indexSize);
        const offset = num(offsetSize);
        extents.push([base + offset, num(lengthSize)]);
      }
      locations.set(id, { method, extents });
    }
  }
  const itemData = (id) => {
    const loc = locations.get(id);
    if (!loc || loc.method > 1 || (loc.method === 1 && !idat)) return null;  // in the file, or in idat
    const origin = loc.method === 1 ? idat.start : 0, end = loc.method === 1 ? idat.end : b.length;
    return concatBytes(loc.extents.map(([offset, length]) => b.subarray(origin + offset, length ? origin + offset + length : end)));
  };

  const describes = new Map();  // metadata item id -> the image item ids it describes
  const iref = find('iref');
  if (iref) {
    const idSize = b[iref.start] ? 4 : 2;
    for (const ref of isoBoxes(b, iref.start + 4, iref.end)) {
      p = ref.start;
      const from = num(idSize), to = [];
      for (let n = num(2); n > 0; n--) to.push(num(idSize));
      if (ref.type === 'cdsc') describes.set(from, to);
    }
  }
  const pick = (test) => {
    const ids = [...items].filter(([, item]) => test(item)).map(([id]) => id);
    return ids.find(id => describes.get(id)?.includes(primary)) ?? ids[0];
  };

  let exif = null;
  const exifId = pick(item => item.type === 'Exif');
  const exifItem = exifId === undefined ? null : itemData(exifId);
  if (exifItem && exifItem.length > 8) {
    exif = exifItem.subarray(4 + view(exifItem).getUint32(0));  // starts with the offset to the TIFF header
    if (text(exif, 0, 6) === 'Exif\0\0') exif = exif.subarray(6);
    if (!['II*\0', 'MM\0*'].includes(text(exif, 0, 4))) exif = null;
  }
  const xmpId = pick(item => item.type === 'mime' && item.contentType === 'application/rdf+xml');
  const xmp = xmpId === undefined ? null : itemData(xmpId);

  let icc = null;
  const iprp = find('iprp');
  if (iprp) {
    const parts = isoBoxes(b, iprp.start, iprp.end), ipco = parts.find(x => x.type === 'ipco'), ipma = parts.find(x => x.type === 'ipma');
    const props = ipco ? isoBoxes(b, ipco.start, ipco.end) : [];
    const profile = (prop) => prop?.type === 'colr' && ['prof', 'rICC'].includes(text(b, prop.start, 4)) ? b.slice(prop.start + 4, prop.end) : null;
    if (ipma) {
      p = ipma.start;
      const version = b[p], wide = b[p + 3] & 1;
      p += 4;
      for (let n = num(4); n > 0 && !icc; n--) {
        const id = num(version ? 4 : 2);
        for (let a = num(1); a > 0; a--) {
          const index = wide ? num(2) & 0x7FFF : num(1) & 0x7F;
          if (id === primary && !icc) icc = profile(props[index - 1]);
        }
      }
    }
    icc ||= props.map(profile).find(Boolean) || null;
  }
  return { exif, xmp, icc };
}

function readHeif(b) {
  const brands = ['heic', 'heix', 'hevc', 'hevx', 'heim', 'heis', 'mif1', 'msf1'];
  if (text(b, 4, 4) !== 'ftyp' || !brands.includes(text(b, 8, 4))) return null;  // AVIF the browser decodes itself
  let raw = {};
  try { raw = heifMetadata(b); } catch (_) { /* unreadable metadata: convert without it */ }
  // libheif applies the image's own rotation and mirroring, which a HEIC's EXIF
  // orientation only repeats
  return { converted: true, raw, lossless: false, alpha: false, w: 0, h: 0, decode: decodeHeif, upright: true };
}

function readTiff(b) {
  const le = text(b, 0, 2) === 'II';
  if (!le && text(b, 0, 2) !== 'MM') return null;
  const v = view(b), u16 = (p) => v.getUint16(p, le), u32 = (p) => v.getUint32(p, le);
  if (u16(2) !== 42) return null;  // BigTIFF (43) isn't supported
  const readIfd = (offset, depth) => {
    const n = u16(offset), entries = [], nested = {};
    for (let k = 0; k < n; k++) {
      const e = offset + 2 + 12 * k, tag = u16(e), type = u16(e + 2), count = u32(e + 4);
      const length = (TIFF_TYPE_SIZES[type] || 0) * count;
      if (!length) continue;
      if (EXIF_POINTERS.includes(tag)) { if (depth < 2) nested[tag] = readIfd(u32(e + 8), depth + 1); continue; }
      const at = length <= 4 ? e + 8 : u32(e + 8);
      if (at + length > b.length) continue;
      entries.push({ tag, type, count, value: b.slice(at, at + Math.max(length, 4)) });
    }
    return { entries, nested, next: u32(offset + 2 + 12 * n) };
  };
  try {
    const ifd0 = readIfd(u32(4), 0);
    const entry = (tag) => ifd0.entries.find(e => e.tag === tag);
    const bytes = (tag) => { const e = entry(tag); return e ? e.value.subarray(0, TIFF_TYPE_SIZES[e.type] * e.count) : null; };
    const values = (tag) => {
      const e = entry(tag);
      if (!e) return [];
      const ev = view(e.value), short = e.type === 3;
      return Array.from({ length: e.count }, (_, k) => short ? ev.getUint16(2 * k, le) : ev.getUint32(4 * k, le));
    };
    const raw = { xmp: bytes(700), icc: bytes(34675) };  // IPTC (33723) has no standard place in a PNG
    const alpha = !!entry(338);  // extra samples
    const deep = values(258).some(x => x > 8);  // bits per sample
    const [w] = values(256), [h] = values(257);
    ifd0.entries = ifd0.entries.filter(e => !TIFF_ONLY_TAGS.has(e.tag));
    if (ifd0.entries.length || Object.keys(ifd0.nested).length) raw.exif = buildExif(le, ifd0);
    // The decoder leaves pixels as stored, so the EXIF orientation still applies
    return { converted: true, raw, lossless: true, alpha, w, h, onlyToFit: alpha || deep || ifd0.next !== 0, decode: decodeTiff, upright: false };
  } catch (_) { return null; }
}

function readMetadata(b) {
  const segs = jpegSegments(b);
  if (segs) return readJpeg(b, segs);
  const chunks = pngChunks(b);
  if (chunks) return readPng(b, chunks);
  return readWebp(b) || readHeif(b) || readTiff(b);
}

// ---- bundled decoders, fetched on first use ----
const loadScript = (src) => new Promise((resolve, reject) => {
  const s = document.createElement('script');
  s.src = src; s.onload = resolve; s.onerror = () => reject(new Error(`Couldn't load ${src}`));
  document.head.appendChild(s);
});
const once = (load) => { let p = null; return () => (p ||= load().catch(err => { p = null; throw err; })); };
const loadLibheif = once(async () => {
  const [wasmBinary] = await Promise.all([
    fetch(STATIC_URL + 'vendor/libheif/libheif.wasm').then(r => {
      if (!r.ok) throw new Error(`Couldn't load the HEIC decoder (${r.status})`);
      return r.arrayBuffer();
    }),
    loadScript(STATIC_URL + 'vendor/libheif/libheif.js'),
  ]);
  return libheif({ wasmBinary });
});
const loadUtif = once(async () => {
  await loadScript(STATIC_URL + 'vendor/utif/pako_inflate.min.js');  // for Deflate-compressed TIFFs
  await loadScript(STATIC_URL + 'vendor/utif/UTIF.js');
  return UTIF;
});

async function decodeHeif(bytes) {
  const lib = await loadLibheif(), decoder = new lib.HeifDecoder();
  const images = decoder.decode(bytes);
  try {
    const image = images.find(i => i.is_primary()) || images[0];
    if (!image) return null;
    const w = image.get_width(), h = image.get_height();
    const out = await new Promise(resolve => image.display({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }, resolve));
    if (!out) return null;
    return { alpha: image.has_alpha_channel(), bitmap: await createImageBitmap(new ImageData(out.data, w, h), BITMAP_OPTIONS) };
  } finally {
    images.forEach(i => i.free());
    if (decoder.decoder) lib.heif_context_free(decoder.decoder);
  }
}

async function decodeTiff(bytes) {
  const lib = await loadUtif();
  const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const [page, ...rest] = lib.decode(buffer);
  if (!page) return null;
  lib.decodeImage(buffer, page, [page, ...rest]);
  const rgba = lib.toRGBA8(page), w = page.width, h = page.height;
  if (!w || !h || rgba.length !== w * h * 4) return null;
  return { bitmap: await createImageBitmap(new ImageData(new Uint8ClampedArray(rgba.buffer, rgba.byteOffset, rgba.length), w, h), BITMAP_OPTIONS) };
}

// ---- writing the new file ----
// The new file with the original's metadata inserted; EXIF patched to match the new pixels
function withMetadata(out, kind, sourceBlocks, w, h, rotated) {
  const blocks = sourceBlocks.map(({ bytes, tiff }) => {
    if (tiff < 0) return bytes;
    const copy = bytes.slice(), exif = exifFields(copy, tiff);
    if (rotated) exif.set(0x0112, 1);  // the pixels are already upright
    exif.set(0xA002, w); exif.set(0xA003, h);
    if (kind === 'png') view(copy).setUint32(copy.length - 4, crc32(copy.subarray(4, copy.length - 4)));
    return copy;
  });
  const ownProfile = sourceBlocks.some(b => b.icc);
  if (kind === 'jpeg') {
    let segs = jpegSegments(out);
    if (ownProfile) {  // drop the canvas's sRGB profile
      const rest = segs.length ? segs[segs.length - 1].end : 2;
      out = concatBytes([out.subarray(0, 2), ...segs.filter(s => s.marker !== 0xE2).map(s => out.subarray(s.start, s.end)), out.subarray(rest)]);
      segs = jpegSegments(out);
    }
    const at = segs[0]?.marker === 0xE0 ? segs[0].end : 2;  // after the canvas's JFIF header
    return concatBytes([out.subarray(0, at), ...blocks, out.subarray(at)]);
  }
  let chunks = pngChunks(out);
  if (ownProfile) {  // drop the canvas's color space chunks
    out = concatBytes([out.subarray(0, 8), ...chunks.filter(c => !['iCCP', 'sRGB', 'gAMA', 'cHRM', 'cICP'].includes(c.type)).map(c => out.subarray(c.start, c.end))]);
    chunks = pngChunks(out);
  }
  const have = new Set(chunks.map(c => c.type));
  const kept = blocks.filter(b => { const type = text(b, 4, 4); return !have.has(type) || ['tEXt', 'zTXt', 'iTXt'].includes(type); });
  const at = chunks.find(c => c.type === 'IDAT').start;  // metadata (eXIf especially) must precede the image data
  return concatBytes([out.subarray(0, at), ...kept, out.subarray(at)]);
}

const canvasBlob = (canvas, type, quality) => new Promise(resolve => canvas.toBlob(resolve, type, quality));

// Whether this browser can hold a w x h canvas (iOS Safari can't above ~16.7 megapixels)
function canvasFits(w, h) {
  const c = document.createElement('canvas');
  try {
    c.width = w; c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) return false;
    ctx.fillRect(w - 1, h - 1, 1, 1);
    return ctx.getImageData(w - 1, h - 1, 1, 1).data[3] === 255;
  } catch (_) { return false; } finally { c.width = c.height = 0; }
}

async function decodeInBrowser(file, meta) {
  const img = new Image(), url = URL.createObjectURL(file);
  try { img.src = url; await img.decode(); } catch (_) { return null; } finally { URL.revokeObjectURL(url); }
  const nw = img.naturalWidth, nh = img.naturalHeight;
  // Browsers draw images upright per their EXIF orientation (not always for WebP);
  // for quarter turns that shows in the size, so check rather than assume
  const block = meta.blocks?.find(b => b.tiff >= 0);
  const exif = meta.raw?.exif ? { bytes: meta.raw.exif, tiff: 0 } : block;
  const orientation = (exif && exifFields(exif.bytes.slice(), exif.tiff).get(0x0112)) || 1;
  const rotated = orientation < 5 || meta.w === meta.h || (nw === meta.h && nh === meta.w);
  return { source: img, rotated };
}

// Whether an image has no transparent pixels, checked on a copy of at most ~1 megapixel:
// shrinking averages alpha, so even one transparent pixel leaves it under 255 there.
function isOpaque(source) {
  const nw = source.naturalWidth || source.width, nh = source.naturalHeight || source.height;
  const k = Math.min(1, Math.sqrt(1e6 / (nw * nh)));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(nw * k)); c.height = Math.max(1, Math.round(nh * k));
  try {
    const ctx = c.getContext('2d');
    ctx.drawImage(source, 0, 0, c.width, c.height);
    const px = ctx.getImageData(0, 0, c.width, c.height).data;
    for (let i = 3; i < px.length; i += 4) if (px[i] !== 255) return false;
    return true;
  } catch (_) { return false; } finally { c.width = c.height = 0; }
}

// A compressed or converted copy of an image with its metadata, under SHRINK_TARGET;
// null if there's no such copy, in which case a file that already fits goes up as it is
async function compressImage(file) {
  const mustShrink = file.size > SHRINK_TARGET;
  const bytes = new Uint8Array(await file.arrayBuffer());
  const meta = readMetadata(bytes);
  if (!meta || (meta.onlyToFit && !mustShrink)) return null;
  let decoded;
  if (meta.decode) {
    const d = await meta.decode(bytes);
    if (!d) return null;
    decoded = { source: d.bitmap, rotated: meta.upright };
    if (d.alpha) {
      meta.alpha = true;
      if (!mustShrink) { d.bitmap.close(); return null; }  // keep the colors under transparent pixels
    }
  } else {
    decoded = await decodeInBrowser(file, meta);
    if (!decoded) return null;
  }
  const { source, rotated } = decoded;
  const canvas = document.createElement('canvas');
  try {
    if (meta.maybeAlpha && !isOpaque(source)) {
      meta.alpha = true;
      if (!mustShrink) return null;  // keep the colors under transparent pixels (the server uses them)
    }
    // Everything becomes a JPEG but what's transparent or animated, which stays PNG.
    const outKind = meta.alpha || meta.onlyToFit ? 'png' : 'jpeg';
    if (meta.converted) meta.blocks = await metadataBlocks(outKind, meta.raw);
    else if (meta.kind === 'png' && outKind === 'jpeg') meta.blocks = await pngBlocksAsJpeg(meta.blocks);
    const changesFormat = meta.converted || meta.kind !== outKind;
    meta.kind = outKind;
    const nw = source.naturalWidth || source.width, nh = source.naturalHeight || source.height;
    let scale = nw * nh <= IOS_CANVAS_PIXELS || canvasFits(nw, nh) ? 1 : Math.min(1, Math.sqrt(IOS_CANVAS_PIXELS / (nw * nh)));
    if (scale < 1 && !mustShrink) return null;  // it already fits: don't trade usable resolution for size
    // Detail no build can use goes, though: either axis down to the most a build samples.
    scale = Math.min(scale, Math.max(Math.min(1, BUILD_MAX_W / nw), Math.min(1, BUILD_MAX_H / nh)));
    const type = outKind === 'jpeg' ? 'image/jpeg' : 'image/png';
    if (mustShrink && outKind === 'png' && file.size > SHRINK_TARGET * 1.5) {
      scale = Math.min(scale, Math.sqrt(SHRINK_TARGET / file.size) * 1.1);
    }
    // Lower JPEG quality before resolution: big builds sample up to ~9000 px across
    const qualities = outKind === 'jpeg' ? (mustShrink ? [LOSSY_QUALITY, 0.7, 0.6] : [LOSSY_QUALITY]) : [undefined];
    for (let attempt = 0; attempt < 8; attempt++) {
      const w = Math.max(1, Math.round(nw * scale)), h = Math.max(1, Math.round(nh * scale));
      canvas.width = w; canvas.height = h;  // one canvas, freed at the end: iOS also caps total canvas memory
      canvas.getContext('2d').drawImage(source, 0, 0, w, h);
      let size = 0;
      for (const q of qualities) {
        const blob = await canvasBlob(canvas, type, q);
        if (!blob) return null;
        const out = withMetadata(new Uint8Array(await blob.arrayBuffer()), outKind, meta.blocks, w, h, rotated);
        if (out.length <= SHRINK_TARGET && (mustShrink || meta.converted || out.length <= 0.9 * file.size)) {
          const name = changesFormat ? (file.name || 'image').replace(/\.[^.]*$/, '') + (outKind === 'jpeg' ? '.jpg' : '.png') : file.name;
          return new File([out], name || (outKind === 'jpeg' ? 'pasted-image.jpg' : 'pasted-image.png'), { type });
        }
        if (!mustShrink) return null;  // it already fits: no lower quality or resolution
        size = out.length;
      }
      scale *= Math.min(0.9, 0.95 * Math.sqrt(SHRINK_TARGET / size));
    }
    return null;
  } finally {
    canvas.width = canvas.height = 0;
    source.close?.();
  }
}
