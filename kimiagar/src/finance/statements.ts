// Bank statement parsing (Saman, Resalat, or a saved column mapping), normalisation, de-duplication and
// automatic categorisation. Pure functions: tested in statements.test.ts.
import type { Cell } from './xlsx';
import type { Category, CategoryRule, ColumnMapping, Transaction } from './types';
import { jalaliToISO } from '../lib/dates';

// ---------- text & numbers ----------

/** NFKC (fixes Arabic presentation forms), Arabic ي/ك → Persian ی/ک, digits → Latin, single spaces. */
export function normalizeText(s: unknown): string {
  if (s === null || s === undefined) return '';
  return String(s)
    .normalize('NFKC')
    .replace(/[يى]/g, 'ی').replace(/ك/g, 'ک').replace(/ة/g, 'ه')
    .replace(/[۰-۹]/g, (d) => String(d.charCodeAt(0) - 0x06f0))
    .replace(/[٠-٩]/g, (d) => String(d.charCodeAt(0) - 0x0660))
    .replace(/[\u200c\u200f\u200e]/g, (m) => (m === '\u200c' ? '\u200c' : ''))
    .replace(/\s+/g, ' ')
    .trim();
}

/** For name comparison: no spaces / ZWNJ, «?» (lost ی in some bank files) treated as ی. */
export function compactName(s: string): string {
  return normalizeText(s).replace(/\?/g, 'ی').replace(/[\s\u200c]/g, '');
}

export function parseNumber(v: Cell): number {
  if (v === null || v === '') return 0;
  if (typeof v === 'number') return v;
  const s = normalizeText(v).replace(/[,٬\s]/g, '').replace(/٫/g, '.');
  const n = Number(s);
  return Number.isFinite(n) ? n : 0;
}

const r1 = (n: number) => Math.round(n * 10) / 10;
/** Rial → toman (÷10), keeping one decimal like the bank amounts. */
export const rialToToman = (rial: number) => r1(rial / 10);

/** Short stable hash (cyrb53) → hex. */
export function hash(s: string): string {
  let h1 = 0xdeadbeef, h2 = 0x41c6ce57;
  for (let i = 0; i < s.length; i++) {
    const ch = s.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(16).padStart(14, '0');
}

// ---------- formats ----------

export type BankFormat = 'saman' | 'resalat';

export interface RawTx {
  dateJalali: string;     // 1405/09/29
  time: string;           // 11:32:09
  out: number;            // in the file's unit
  in: number;
  balance: number | null;
  rawType: string;
  description: string;
}

export interface ParsedStatement {
  format: BankFormat | 'mapped';
  bank: string;
  identifier: string;      // IBAN / deposit number (may be '')
  unit: 'rial' | 'toman';
  rows: RawTx[];
}

const allText = (rows: Cell[][]) => rows.slice(0, 15).flat().map(normalizeText).join(' | ');

export function detectFormat(rows: Cell[][]): BankFormat | null {
  const head = allText(rows);
  const hasHeader = (names: string[]) => rows.slice(0, 30).some((r) => {
    const cells = r.map(normalizeText);
    return names.every((n) => cells.includes(n));
  });
  if (head.includes('شماره شبا') || hasHeader(['شرح سند', 'نوع تراکنش'])) return 'saman';
  if (head.includes('صورت حساب سپرده') || head.includes('صورت\u200cحساب سپرده') || hasHeader(['کد شعبه', 'توضیحات'])) return 'resalat';
  return null;
}

const DATE_RE = /^(\d{4})\/(\d{1,2})\/(\d{1,2})(?:\s+(\d{1,2}:\d{2}(?::\d{2})?))?/;
function splitDate(v: Cell): { date: string; time: string } | null {
  const m = DATE_RE.exec(normalizeText(v));
  if (!m) return null;
  return { date: `${m[1]}/${m[2].padStart(2, '0')}/${m[3].padStart(2, '0')}`, time: m[4] ?? '' };
}

/** Find the header row containing all `names`; returns its index and a name → column map. */
function findHeader(rows: Cell[][], names: string[]): { index: number; col: (name: string) => number } | null {
  for (let i = 0; i < Math.min(rows.length, 40); i++) {
    const cells = rows[i].map(normalizeText);
    if (names.every((n) => cells.includes(n))) return { index: i, col: (n) => cells.indexOf(n) };
  }
  return null;
}

export function parseSaman(rows: Cell[][]): ParsedStatement {
  const h = findHeader(rows, ['مانده (ریال)', 'برداشت (ریال)', 'واریز (ریال)', 'شرح سند', 'تاریخ']);
  if (!h) throw new Error('ستون‌های صورت‌حساب سامان پیدا نشد.');
  const C = { bal: h.col('مانده (ریال)'), out: h.col('برداشت (ریال)'), in: h.col('واریز (ریال)'), type: h.col('نوع تراکنش'), desc: h.col('شرح سند'), date: h.col('تاریخ') };
  const iban = /IR\d{24}/.exec(allText(rows).replace(/\s/g, ''))?.[0] ?? '';
  const out: RawTx[] = [];
  for (const r of rows.slice(h.index + 1)) {
    const d = splitDate(r[C.date]);
    if (!d) continue; // footer («تاریخ صدور»), blank rows
    out.push({
      dateJalali: d.date, time: d.time, out: parseNumber(r[C.out]), in: parseNumber(r[C.in]), balance: parseNumber(r[C.bal]),
      rawType: normalizeText(C.type >= 0 ? r[C.type] : ''), description: normalizeText(r[C.desc]),
    });
  }
  return { format: 'saman', bank: 'saman', identifier: iban, unit: 'rial', rows: out };
}

/** Resalat descriptions end with «_سند تراکنش کارت» and similar; drop that suffix. */
export function cleanResalatDescription(s: string): string {
  return normalizeText(s).replace(/_[^_]*$/, '').trim();
}

export function parseResalat(rows: Cell[][]): ParsedStatement {
  const h = findHeader(rows, ['تاریخ', 'ساعت', 'توضیحات', 'برداشت', 'واریز', 'مانده']);
  if (!h) throw new Error('ستون‌های صورت‌حساب رسالت پیدا نشد.');
  const C = { date: h.col('تاریخ'), time: h.col('ساعت'), desc: h.col('توضیحات'), out: h.col('برداشت'), in: h.col('واریز'), bal: h.col('مانده'), branch: h.col('شعبه') };
  const deposit = /سپرده\s+([\d.]+)/.exec(allText(rows.slice(0, h.index)))?.[1] ?? '';
  const out: RawTx[] = [];
  for (const r of rows.slice(h.index + 1)) {
    const d = splitDate(r[C.date]);
    if (!d) continue; // «جمع کل واریزها …»
    out.push({
      dateJalali: d.date, time: normalizeText(r[C.time]) || d.time, out: parseNumber(r[C.out]), in: parseNumber(r[C.in]),
      balance: parseNumber(r[C.bal]), rawType: normalizeText(C.branch >= 0 ? r[C.branch] : ''), description: cleanResalatDescription(String(r[C.desc] ?? '')),
    });
  }
  return { format: 'resalat', bank: 'resalat', identifier: deposit, unit: 'rial', rows: out };
}

/** Header signature used to remember a column mapping for an unknown format. */
export function headerSignature(row: Cell[]): string {
  return hash(row.map(normalizeText).filter(Boolean).join('|'));
}

export function parseMapped(rows: Cell[][], headerIndex: number, m: ColumnMapping): ParsedStatement {
  const out: RawTx[] = [];
  for (const r of rows.slice(headerIndex + 1)) {
    const d = splitDate(r[m.cols.date]);
    if (!d) continue;
    out.push({
      dateJalali: d.date, time: m.cols.time !== null ? normalizeText(r[m.cols.time]) : d.time,
      out: Math.abs(parseNumber(r[m.cols.out])), in: Math.abs(parseNumber(r[m.cols.in])),
      balance: m.cols.balance !== null ? parseNumber(r[m.cols.balance]) : null,
      rawType: m.cols.rawType !== null ? normalizeText(r[m.cols.rawType]) : '', description: normalizeText(r[m.cols.description]),
    });
  }
  return { format: 'mapped', bank: m.bank, identifier: m.id, unit: m.unit, rows: out };
}

export function parseStatement(rows: Cell[][]): ParsedStatement | null {
  const f = detectFormat(rows);
  if (f === 'saman') return parseSaman(rows);
  if (f === 'resalat') return parseResalat(rows);
  return null;
}

// ---------- merchant & own transfers ----------

/** «پذیرنده فروشگاه نمونه - …» → «فروشگاه نمونه»; Saman terminal → «پایانه 12345678»; transfers → counterpart name. */
export function extractMerchant(desc: string): string {
  const d = normalizeText(desc);
  const acc = /پذیرنده\s+(.+?)\s+-\s/.exec(d + ' - ');
  if (acc) return acc[1].trim();
  const term = /(پایانه فروش|اینترنت)\s+(\d{5,})/.exec(d);
  if (term) return `${term[1] === 'اینترنت' ? 'درگاه' : 'پایانه'} ${term[2]}`;
  const name = /بنام:\s*([^\d\-:]+?)(?=\s+(?:از|-)|\s*$)/.exec(d);
  if (name) return name[1].trim();
  return '';
}

/**
 * A transfer between the owner's own accounts: charging one's own deposit, card-to-card where the owner's
 * name appears on both sides, or a transfer whose named counterparty is the owner.
 * NOTE: «انتقال به سپرده بلو … بنام: X» with X ≠ owner is a payment to SOMEONE ELSE, not an own transfer.
 */
export function isOwnTransfer(desc: string, ownerNames: string[]): boolean {
  const d = normalizeText(desc);
  if (/شارژ سپرده|افزایش موجودی/.test(d)) return true;
  const owners = ownerNames.map(compactName).filter((o) => o.length >= 4);
  if (!owners.length) return false;
  const compact = compactName(d);
  for (const o of owners) {
    const count = compact.split(o).length - 1;
    if (count >= 2) return true;
    const named = /بنام:\s*([^\d\-:]+?)(?=\s+(?:از|-)|\s*$)/.exec(d)?.[1];
    if (named && compactName(named) === o) return true;
  }
  return false;
}

// ---------- categorisation ----------

function ruleMatches(rule: CategoryRule, tx: Pick<Transaction, 'description' | 'rawType' | 'merchant'>): boolean {
  const text = normalizeText(tx[rule.field]);
  if (!text) return false;
  if (rule.pattern.startsWith('re:')) {
    try { return new RegExp(rule.pattern.slice(3)).test(text); } catch { return false; }
  }
  const p = normalizeText(rule.pattern);
  return !!p && text.includes(p);
}

/** Learned rules first (newest/highest priority), then own-transfer detection, then seed rules, else «سایر». */
export function categorize(tx: Pick<Transaction, 'description' | 'rawType' | 'merchant'>, rules: CategoryRule[], ownerNames: string[], categories?: Category[]): { categoryId: string; isTransferOwn: boolean } {
  const valid = (id: string) => !categories || categories.some((c) => c.id === id);
  const sorted = [...rules].sort((a, b) => (a.source === b.source ? b.priority - a.priority || b.updatedAt - a.updatedAt : a.source === 'learned' ? -1 : 1));
  for (const r of sorted.filter((x) => x.source === 'learned')) {
    if (valid(r.categoryId) && ruleMatches(r, tx)) return { categoryId: r.categoryId, isTransferOwn: r.categoryId === 'own' };
  }
  if (isOwnTransfer(tx.description, ownerNames)) return { categoryId: 'own', isTransferOwn: true };
  for (const r of sorted.filter((x) => x.source === 'seed')) {
    if (valid(r.categoryId) && ruleMatches(r, tx)) return { categoryId: r.categoryId, isTransferOwn: r.categoryId === 'own' };
  }
  return { categoryId: 'misc', isTransferOwn: false };
}

/** Convert parsed rows to transactions (toman, hash id, category). */
export function toTransactions(p: ParsedStatement, accountId: string, batchId: string, rules: CategoryRule[], ownerNames: string[], now: number): Transaction[] {
  const k = p.unit === 'rial' ? rialToToman : (n: number) => r1(n);
  return p.rows.map((row) => {
    const [y, m, d] = row.dateJalali.split('/').map(Number);
    const dateISO = jalaliToISO(y, m, d) ?? '';
    const amountOut = k(row.out), amountIn = k(row.in), balanceAfter = row.balance === null ? null : k(row.balance);
    const id = hash([accountId, dateISO, row.time, amountOut, amountIn, balanceAfter ?? ''].join('|'));
    const merchant = extractMerchant(row.description);
    const cat = categorize({ description: row.description, rawType: row.rawType, merchant }, rules, ownerNames);
    return {
      id, accountId, dateISO, dateJalali: row.dateJalali, time: row.time, amountOut, amountIn, balanceAfter,
      rawType: row.rawType, description: row.description, merchant, ...cat, importBatchId: batchId, manuallyCategorized: false, updatedAt: now,
    };
  }).filter((t) => t.dateISO);
}

/** Newest balance in the statement (by date+time; ties → first in file, as banks list newest first). */
export function latestBalance(txs: Transaction[]): { balance: number; dateISO: string; dateJalali: string } | null {
  let best: Transaction | null = null;
  for (const t of txs) {
    if (t.balanceAfter === null) continue;
    if (!best || `${t.dateISO} ${t.time}` > `${best.dateISO} ${best.time}`) best = t;
  }
  return best ? { balance: best.balanceAfter!, dateISO: best.dateISO, dateJalali: best.dateJalali } : null;
}

/** Account holder name from the statement header (Saman: «نام صاحب حساب: …»), or ''. */
export function extractHolder(rows: Cell[][]): string {
  for (const cell of rows.slice(0, 15).flat()) {
    const t = normalizeText(cell);
    const m = /^نام صاحب حساب\s*:\s*(.+)$/.exec(t);
    if (m) return m[1].trim();
  }
  return '';
}

export const BANK_LABELS: Record<string, string> = { saman: 'بانک سامان', resalat: 'بانک رسالت' };

/** For display only: 16-digit card numbers → «••••1234». Stored data is unchanged. */
export function maskCards(s: string): string {
  return s.replace(/\b\d{12}(\d{4})\b/g, '••••$1');
}
