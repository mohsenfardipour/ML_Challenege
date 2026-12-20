// Toman formatting / parsing for the finance module.
import { num } from '../lib/format';

/** 853496000 → «۸۵۳٬۴۹۶٬۰۰۰» (Persian digits + Arabic thousands separator), rounded to whole toman. */
export function toman(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  const n = Math.round(v);
  const s = Math.abs(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  const out = num((n < 0 ? '-' : '') + s);
  return out.replace(/,/g, '٬');
}

/** Decimal number with the Persian decimal separator «٫» when Persian digits are on. */
const dec = (v: number) => { const s = num(v); return s === String(v) ? s : s.replace('.', '٫'); };

/** Short form for big numbers: ۸۵۳٫۵ میلیون / ۱٫۱۹ میلیارد. */
export function tomanShort(v: number): string {
  const a = Math.abs(v);
  if (a >= 1e9) return `${dec(+(v / 1e9).toFixed(2))} میلیارد`;
  if (a >= 1e6) return `${dec(+(v / 1e6).toFixed(1))} میلیون`;
  return toman(v);
}

/** Parse a typed amount: Persian/Arabic digits, separators (, ٬ space), optional decimals. */
export function parseAmount(s: string): number | null {
  const latin = s
    .replace(/[۰-۹]/g, (d) => String(d.charCodeAt(0) - 0x06f0))
    .replace(/[٠-٩]/g, (d) => String(d.charCodeAt(0) - 0x0660))
    .replace(/[٬,\s\u200e\u200f]/g, '')
    .replace(/٫/g, '.')
    .replace(/[−–]/g, '-')
    .trim();
  if (!/^-?\d+(\.\d+)?$/.test(latin)) return null;
  return Number(latin);
}

export const pct = (v: number | null) => (v === null ? '—' : `${dec(+(v * 100).toFixed(1))}٪`);
