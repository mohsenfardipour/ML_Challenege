// Shared pieces for transaction lists: category picker, amount, and the "learn a rule?" prompt.
import { useState } from 'react';
import type { Category, Transaction } from '../../finance/types';
import { CATEGORY_GROUPS } from '../../finance/types';
import { defaultPattern } from '../../finance/importer';
import { toman } from '../../finance/money';

export function CategorySelect({ value, categories, onChange, ariaLabel }: { value: string; categories: Category[]; onChange: (id: string) => void; ariaLabel?: string }) {
  const groups = Object.keys(CATEGORY_GROUPS) as (keyof typeof CATEGORY_GROUPS)[];
  const cat = categories.find((c) => c.id === value);
  return (
    <select className="cat-select" value={value} onChange={(e) => onChange(e.target.value)} aria-label={ariaLabel ?? 'دسته'}
      style={{ borderInlineStartColor: cat?.color }}>
      {groups.map((g) => (
        <optgroup key={g} label={CATEGORY_GROUPS[g]}>
          {categories.filter((c) => c.group === g).sort((a, b) => a.order - b.order).map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
        </optgroup>
      ))}
    </select>
  );
}

export function Amount({ tx }: { tx: Transaction }) {
  if (tx.amountIn > 0) return <span className="amt in">+{toman(tx.amountIn)}</span>;
  return <span className={`amt out ${tx.isTransferOwn ? 'own' : ''}`}>-{toman(tx.amountOut)}</span>;
}

/** After a manual category change: offer to apply it to similar transactions (learned rule). */
export function LearnPrompt({ tx, categoryName, onLearn, onSkip }: {
  tx: Transaction; categoryName: string; onLearn: (pattern: string, field: 'merchant' | 'description') => void; onSkip: () => void;
}) {
  const d = defaultPattern(tx);
  const [pattern, setPattern] = useState(d.pattern);
  return (
    <div className="learn">
      <span>برای تراکنش‌های مشابه هم «{categoryName}» ذخیره شود؟</span>
      <label className="learn-row">
        <small className="muted">{d.field === 'merchant' ? 'پذیرنده / طرف حساب شامل:' : 'شرح شامل:'}</small>
        <input value={pattern} onChange={(e) => setPattern(e.target.value)} />
      </label>
      <div className="actions-row">
        <button className="small" disabled={!pattern.trim()} onClick={() => onLearn(pattern.trim(), d.field === 'merchant' ? 'merchant' : 'description')}>بله، قانون بساز</button>
        <button className="ghost small" onClick={onSkip}>فقط همین</button>
      </div>
    </div>
  );
}
