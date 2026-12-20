// Shared bits for the finance screens.
import { useEffect, useState } from 'react';
import { useLiveQuery } from 'dexie-react-hooks';
import { db } from '../../db';
import { parseAmount, toman } from '../../finance/money';
import { num } from '../../lib/format';

export function useFinance() {
  const assets = useLiveQuery(() => db.finAssets.toArray(), []);
  const prices = useLiveQuery(() => db.finPrices.toArray(), []);
  const loans = useLiveQuery(() => db.finLoans.toArray(), []);
  const installments = useLiveQuery(() => db.finInstallments.toArray(), []);
  const ready = assets && prices && loans && installments;
  return { ready: !!ready, assets: assets ?? [], prices: prices ?? [], loans: loans ?? [], installments: installments ?? [] };
}

/** Amount field in toman: accepts Persian digits and separators, shows grouped digits when not focused. */
export function MoneyInput({ value, onChange, placeholder, ariaLabel, allowEmpty = true }: {
  value: number | null; onChange: (v: number | null) => void; placeholder?: string; ariaLabel?: string; allowEmpty?: boolean;
}) {
  const [text, setText] = useState(value === null ? '' : toman(value));
  const [focus, setFocus] = useState(false);
  useEffect(() => { if (!focus) setText(value === null ? '' : toman(value)); }, [value, focus]);
  const bad = text.trim() !== '' && parseAmount(text) === null;
  return (
    <input
      className={`money ${bad ? 'bad' : ''}`} inputMode="decimal" dir="ltr" value={text} placeholder={placeholder} aria-label={ariaLabel}
      onFocus={() => setFocus(true)}
      onBlur={() => setFocus(false)}
      onChange={(e) => {
        setText(e.target.value);
        if (e.target.value.trim() === '') { if (allowEmpty) onChange(null); return; }
        const v = parseAmount(e.target.value);
        if (v !== null) onChange(v);
      }}
    />
  );
}

export const Toman = ({ v, className = '' }: { v: number | null | undefined; className?: string }) => (
  <span className={`toman ${className}`}>{toman(v)} <small>تومان</small></span>
);

export function daysLabel(d: number): string {
  if (d === 0) return 'امروز';
  if (d === 1) return 'فردا';
  if (d > 0) return `${num(d)} روز دیگر`;
  return `${num(-d)} روز گذشته`;
}

export function now() { return Date.now(); }
