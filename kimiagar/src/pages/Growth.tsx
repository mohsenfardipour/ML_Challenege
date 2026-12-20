// «رشد»: Star Rewriting, New Experience and Life Balance under one tab (segmented control).
// Old links (#/star, #/experiences, #/balance) still open the matching tab.
import { useEffect } from 'react';
import { Star } from './Star';
import { Experiences } from './Experiences';
import { Balance } from './Balance';

export type GrowthTab = 'star' | 'experiences' | 'balance';
const KEY = 'kimiagar-growth-tab';
const TABS: { id: GrowthTab; label: string }[] = [
  { id: 'star', label: 'ستاره' },
  { id: 'experiences', label: 'تجربه' },
  { id: 'balance', label: 'تعادل' },
];

export function lastGrowthTab(): GrowthTab {
  try {
    const v = localStorage.getItem(KEY);
    if (v === 'star' || v === 'experiences' || v === 'balance') return v;
  } catch { /* storage unavailable */ }
  return 'star';
}

export function Growth({ tab }: { tab: GrowthTab }) {
  useEffect(() => { try { localStorage.setItem(KEY, tab); } catch { /* ignore */ } }, [tab]);
  const pick = (t: GrowthTab) => { if (t !== tab) history.replaceState(null, '', `#/${t}`); window.dispatchEvent(new HashChangeEvent('hashchange')); };
  return (
    <>
      <div className="seg growth-tabs" role="tablist" aria-label="رشد">
        {TABS.map((t) => (
          <button key={t.id} role="tab" aria-selected={tab === t.id} className={tab === t.id ? 'on' : ''} onClick={() => pick(t.id)}>{t.label}</button>
        ))}
      </div>
      {tab === 'star' && <Star />}
      {tab === 'experiences' && <Experiences />}
      {tab === 'balance' && <Balance />}
    </>
  );
}
