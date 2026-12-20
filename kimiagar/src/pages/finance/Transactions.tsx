import { useMemo, useState } from 'react';
import { useLiveQuery } from 'dexie-react-hooks';
import { Card } from '../../components/ui';
import { db } from '../../db';
import { go } from '../../hooks';
import { learnRule, setTxCategory } from '../../finance/importer';
import { normalizeText } from '../../finance/statements';
import type { Transaction } from '../../finance/types';
import { num } from '../../lib/format';
import { toman } from '../../finance/money';
import { Toman } from './common';
import { TxRow } from './Import';
import { LearnPrompt } from './txParts';

export function TransactionsPage() {
  const txs = useLiveQuery(() => db.finTransactions.toArray(), []);
  const categories = useLiveQuery(() => db.finCategories.toArray(), []) ?? [];
  const accounts = useLiveQuery(() => db.finAccounts.toArray(), []) ?? [];
  const [q, setQ] = useState('');
  const [cat, setCat] = useState('');
  const [acc, setAcc] = useState('');
  const [limit, setLimit] = useState(60);
  const [asking, setAsking] = useState<string | null>(null);

  const list = useMemo(() => {
    const nq = normalizeText(q);
    return (txs ?? [])
      .filter((t) => (!cat || t.categoryId === cat) && (!acc || t.accountId === acc))
      .filter((t) => !nq || normalizeText(`${t.description} ${t.merchant}`).includes(nq))
      .sort((a, b) => `${b.dateISO}${b.time}`.localeCompare(`${a.dateISO}${a.time}`));
  }, [txs, q, cat, acc]);

  if (!txs) return <p className="muted">در حال بارگذاری…</p>;
  if (!txs.length) {
    return (
      <Card>
        <p>هنوز تراکنشی وارد نشده.</p>
        <div className="actions-row"><button onClick={() => go('finance/import')}>آپلود صورت‌حساب</button></div>
      </Card>
    );
  }
  const counted = list.filter((t) => !t.isTransferOwn);
  const out = counted.reduce((s, t) => s + t.amountOut, 0);
  const inn = counted.reduce((s, t) => s + t.amountIn, 0);
  const catName = (id: string) => categories.find((c) => c.id === id)?.name ?? id;
  const change = async (t: Transaction, id: string) => { await setTxCategory(t, id); setAsking(t.id); };

  return (
    <>
      <Card>
        <div className="tx-filters">
          <input type="search" placeholder="جست‌وجو در شرح یا پذیرنده" value={q} onChange={(e) => setQ(e.target.value)} />
          <select value={cat} onChange={(e) => setCat(e.target.value)} aria-label="دسته">
            <option value="">همهٔ دسته‌ها</option>
            {[...categories].sort((a, b) => a.order - b.order).map((c) => <option key={c.id} value={c.id}>{c.name} ({num(txs.filter((t) => t.categoryId === c.id).length)})</option>)}
          </select>
          {accounts.length > 1 && (
            <select value={acc} onChange={(e) => setAcc(e.target.value)} aria-label="حساب">
              <option value="">همهٔ حساب‌ها</option>
              {accounts.map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}
            </select>
          )}
        </div>
        <div className="tx-sum">
          <span>{toman(list.length)} تراکنش</span>
          <span>برداشت: <Toman v={out} /></span>
          <span>واریز: <Toman v={inn} /></span>
        </div>
        <p className="muted small-note">انتقال بین حساب‌های خودتان در جمع‌ها شمرده نمی‌شود.</p>
      </Card>
      <Card>
        <ul className="tx-list">
          {list.slice(0, limit).map((t) => (
            <li key={t.id}>
              <TxRow t={t} categories={categories} onChange={(id) => change(t, id)} />
              {asking === t.id && (
                <LearnPrompt tx={t} categoryName={catName(txs.find((x) => x.id === t.id)?.categoryId ?? t.categoryId)}
                  onLearn={async (pattern, field) => { await learnRule(pattern, field, txs.find((x) => x.id === t.id)!.categoryId); setAsking(null); }}
                  onSkip={() => setAsking(null)} />
              )}
            </li>
          ))}
        </ul>
        {list.length > limit && <button className="ghost small" onClick={() => setLimit(limit + 200)}>نمایش بیشتر ({num(list.length - limit)})</button>}
      </Card>
    </>
  );
}
