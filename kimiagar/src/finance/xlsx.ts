// Minimal, dependency-light .xlsx reader: first worksheet → rows of cell values.
// Handles shared strings (incl. rich text runs), inline strings and namespace prefixes (e.g. <x:c>),
// which is what the Saman and Resalat statement files use. No formulas are evaluated (bank files have none).
import { strFromU8, unzipSync } from 'fflate';

export type Cell = string | number | null;

type DomParserCtor = new () => { parseFromString(s: string, type: string): Document };

function parse(xml: string, P: DomParserCtor): Document {
  return new P().parseFromString(xml, 'application/xml');
}

/** All descendants with this local name, whatever the namespace prefix. */
function byName(root: Document | Element, name: string): Element[] {
  return Array.from(root.getElementsByTagNameNS('*', name));
}

function textOf(el: Element): string {
  return byName(el, 't').map((t) => t.textContent ?? '').join('');
}

/** Column letters of a cell reference ("AB12") → zero-based index. */
export function colIndex(ref: string): number {
  const letters = ref.replace(/[^A-Z]/gi, '').toUpperCase();
  let n = 0;
  for (const ch of letters) n = n * 26 + (ch.charCodeAt(0) - 64);
  return n - 1;
}

function resolve(base: string, target: string): string {
  if (target.startsWith('/')) return target.slice(1);
  const parts = base.split('/').slice(0, -1);
  for (const seg of target.split('/')) {
    if (seg === '..') parts.pop(); else if (seg !== '.') parts.push(seg);
  }
  return parts.join('/');
}

export function readXlsx(data: Uint8Array, P: DomParserCtor = DOMParser as unknown as DomParserCtor): { sheetName: string; rows: Cell[][] } {
  let files: Record<string, Uint8Array>;
  try { files = unzipSync(data); } catch { throw new Error('این فایل اکسل (xlsx) معتبر نیست.'); }
  const get = (p: string) => { const f = files[p]; return f ? strFromU8(f) : null; };

  // Workbook → first sheet → its file
  const wbXml = get('xl/workbook.xml');
  if (!wbXml) throw new Error('این فایل اکسل (xlsx) معتبر نیست.');
  const wb = parse(wbXml, P);
  const sheet = byName(wb, 'sheet')[0];
  if (!sheet) throw new Error('فایل اکسل هیچ شیتی ندارد.');
  const sheetName = sheet.getAttribute('name') ?? '';
  const rid = Array.from(sheet.attributes).find((a) => a.localName === 'id')?.value;
  let sheetPath = 'xl/worksheets/sheet1.xml';
  const relsXml = get('xl/_rels/workbook.xml.rels');
  if (rid && relsXml) {
    const rel = byName(parse(relsXml, P), 'Relationship').find((r) => r.getAttribute('Id') === rid);
    if (rel?.getAttribute('Target')) sheetPath = resolve('xl/workbook.xml', rel.getAttribute('Target')!);
  }
  const sheetXml = get(sheetPath) ?? get('xl/worksheets/sheet.xml') ?? get('xl/worksheets/sheet1.xml');
  if (!sheetXml) throw new Error('شیت اول فایل اکسل پیدا نشد.');

  const ssXml = get('xl/sharedStrings.xml');
  const shared = ssXml ? byName(parse(ssXml, P), 'si').map(textOf) : [];

  const rows: Cell[][] = [];
  let nextRow = 0;
  for (const rowEl of byName(parse(sheetXml, P), 'row')) {
    const rAttr = rowEl.getAttribute('r');
    const ri = rAttr ? Number(rAttr) - 1 : nextRow;
    nextRow = ri + 1;
    const row: Cell[] = [];
    let nextCol = 0;
    for (const c of Array.from(rowEl.childNodes).filter((n): n is Element => n.nodeType === 1 && (n as Element).localName === 'c')) {
      const ref = c.getAttribute('r');
      const ci = ref ? colIndex(ref) : nextCol;
      nextCol = ci + 1;
      const t = c.getAttribute('t');
      const v = byName(c, 'v')[0]?.textContent ?? null;
      let val: Cell = null;
      if (t === 's') val = v === null ? null : shared[Number(v)] ?? null;
      else if (t === 'inlineStr') val = byName(c, 'is')[0] ? textOf(byName(c, 'is')[0]) : null;
      else if (t === 'str' || t === 'e') val = v;
      else if (t === 'b') val = v === '1' ? 1 : 0;
      else if (v !== null && v !== '') val = Number.isFinite(Number(v)) ? Number(v) : v;
      row[ci] = val;
    }
    for (let i = 0; i < row.length; i++) if (row[i] === undefined) row[i] = null;
    rows[ri] = row;
  }
  for (let i = 0; i < rows.length; i++) if (!rows[i]) rows[i] = [];
  return { sheetName, rows };
}

/** Simple CSV reader (quotes, commas/semicolons/tabs, BOM). */
export function readCsv(text: string): Cell[][] {
  const t = text.replace(/^\uFEFF/, '');
  const firstLine = t.split(/\r?\n/, 1)[0] ?? '';
  const sep = [',', ';', '\t'].sort((a, b) => firstLine.split(b).length - firstLine.split(a).length)[0];
  const rows: Cell[][] = [];
  let row: Cell[] = [], cur = '', q = false;
  for (let i = 0; i < t.length; i++) {
    const ch = t[i];
    if (q) {
      if (ch === '"' && t[i + 1] === '"') { cur += '"'; i++; } else if (ch === '"') q = false; else cur += ch;
    } else if (ch === '"') q = true;
    else if (ch === sep) { row.push(cur); cur = ''; }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && t[i + 1] === '\n') i++;
      row.push(cur); rows.push(row); row = []; cur = '';
    } else cur += ch;
  }
  if (cur !== '' || row.length) { row.push(cur); rows.push(row); }
  return rows.map((r) => r.map((c) => (c === '' ? null : c)));
}
