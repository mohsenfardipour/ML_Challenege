import { useState } from 'react';
import { Card } from '../../components/ui';
import { db, uid } from '../../db';
import { assetValue, netWorth, priceMap, receivableValue, unitPrice } from '../../finance/calc';
import { toman, tomanShort } from '../../finance/money';
import { ASSET_GROUPS, type AssetGroup, type FinAsset, type FinPrice } from '../../finance/types';
import { todayISO } from '../../lib/dates';
import { num } from '../../lib/format';
import { MoneyInput, Toman, useFinance } from './common';

const STALE_MS = 7 * 86400000;
const KARATS = [24, 21, 18];

const blank = (): FinAsset => ({
  id: uid(), name: '', group: 'other', location: '', quantity: null, unit: '', valueMode: 'manual', value: null,
  priceKey: null, factor: 1, accountId: null, note: '', updatedAt: Date.now(),
});

function PriceTable({ prices }: { prices: FinPrice[] }) {
  const save = (p: FinPrice, value: number | null) => value !== null && db.finPrices.put({ ...p, value, updatedAt: Date.now() });
  return (
    <Card>
      <h2>جدول قیمت</h2>
      <p className="muted small-note">ارزش دارایی‌هایی مثل طلای فیزیکی و ارز از این قیمت‌ها حساب می‌شود.</p>
      <ul className="price-list">
        {prices.map((p) => {
          const stale = !p.updatedAt || Date.now() - p.updatedAt > STALE_MS;
          return (
            <li key={p.key}>
              <span>{p.label}</span>
              <MoneyInput value={p.value || null} onChange={(v) => save(p, v)} ariaLabel={p.label} placeholder="قیمت به تومان" />
              <small className={stale ? 'stale' : 'muted'}>
                {p.updatedAt ? (stale ? '⚠️ ' : '') + new Date(p.updatedAt).toLocaleDateString('fa-IR') : 'وارد نشده'}
              </small>
            </li>
          );
        })}
      </ul>
    </Card>
  );
}

function AssetForm({ initial, prices, onClose }: { initial: FinAsset; prices: FinPrice[]; onClose: () => void }) {
  const [a, setA] = useState<FinAsset>(initial);
  const set = (patch: Partial<FinAsset>) => setA((x) => ({ ...x, ...patch }));
  const isNew = !initial.name;
  const save = async () => {
    if (!a.name.trim()) return alert('نام دارایی را بنویسید.');
    await db.finAssets.put({ ...a, name: a.name.trim(), updatedAt: Date.now() });
    onClose();
  };
  const del = async () => { if (confirm(`«${a.name}» حذف شود؟`)) { await db.finAssets.delete(a.id); onClose(); } };
  const preview = assetValue(a, priceMap(prices));
  return (
    <div className="fin-form">
      <label className="field-block"><b>نام</b><input value={a.name} onChange={(e) => set({ name: e.target.value })} placeholder="مثلاً طلای فیزیکی" /></label>
      <div className="form-2">
        <label className="field-block"><b>گروه</b>
          <select value={a.group} onChange={(e) => set({ group: e.target.value as AssetGroup })}>
            {Object.entries(ASSET_GROUPS).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
          </select>
        </label>
        <label className="field-block"><b>محل نگهداری / پلتفرم</b><input value={a.location} onChange={(e) => set({ location: e.target.value })} /></label>
      </div>
      <div className="seg mode" role="radiogroup">
        <button className={a.valueMode === 'manual' ? 'on' : ''} onClick={() => set({ valueMode: 'manual' })}>ارزش را خودم وارد می‌کنم</button>
        <button className={a.valueMode === 'price' ? 'on' : ''} onClick={() => set({ valueMode: 'price', priceKey: a.priceKey ?? 'gold24' })}>مقدار × قیمت روز</button>
      </div>
      {a.valueMode === 'manual' ? (
        <label className="field-block"><b>ارزش فعلی (تومان)</b><MoneyInput value={a.value} onChange={(value) => set({ value })} /></label>
      ) : (
        <div className="form-2">
          <label className="field-block"><b>قیمت از</b>
            <select value={a.priceKey ?? ''} onChange={(e) => set({ priceKey: e.target.value })}>
              {prices.map((p) => <option key={p.key} value={p.key}>{p.label}</option>)}
            </select>
          </label>
          {a.priceKey === 'gold24' && (
            <label className="field-block"><b>عیار</b>
              <select value={Math.round((a.factor || 1) * 24)} onChange={(e) => set({ factor: Number(e.target.value) / 24 })}>
                {KARATS.map((k) => <option key={k} value={k}>{num(k)} عیار</option>)}
              </select>
            </label>
          )}
        </div>
      )}
      <div className="form-2">
        <label className="field-block"><b>مقدار {a.valueMode === 'manual' ? '(اختیاری)' : ''}</b><MoneyInput value={a.quantity} onChange={(quantity) => set({ quantity })} /></label>
        <label className="field-block"><b>واحد</b><input value={a.unit} onChange={(e) => set({ unit: e.target.value })} placeholder="گرم، کیلو، یورو…" /></label>
      </div>
      <label className="field-block"><b>یادداشت</b><input value={a.note} onChange={(e) => set({ note: e.target.value })} /></label>
      <p className="muted">ارزش: <b>{toman(preview)}</b> تومان</p>
      <div className="actions-row">
        <button onClick={save}>{isNew ? 'افزودن' : 'ذخیره'}</button>
        <button className="ghost" onClick={onClose}>انصراف</button>
        {!isNew && <button className="ghost danger" onClick={del}>حذف</button>}
      </div>
    </div>
  );
}

export function AssetsPage({ startNew = false }: { startNew?: boolean }) {
  const f = useFinance();
  const [editing, setEditing] = useState<FinAsset | null>(() => (startNew ? blank() : null));
  if (!f.ready) return <p className="muted">در حال بارگذاری…</p>;
  const pm = priceMap(f.prices);
  const nw = netWorth(f.assets, f.loans, f.installments, f.prices, todayISO());
  const groups = (Object.keys(ASSET_GROUPS) as AssetGroup[]).filter((g) => f.assets.some((a) => a.group === g));

  return (
    <>
      <Card>
        <div className="row-between">
          <div><span className="muted">جمع دارایی‌ها</span><div className="big-num"><Toman v={nw.totalAssets} /></div></div>
          <button onClick={() => setEditing(blank())}>+ دارایی جدید</button>
        </div>
        {editing && !f.assets.some((a) => a.id === editing.id) && <AssetForm initial={editing} prices={f.prices} onClose={() => setEditing(null)} />}
      </Card>

      {groups.map((g) => {
        const val = (a: FinAsset) => receivableValue(a, f.loans, f.installments, todayISO()) ?? assetValue(a, pm);
        const items = f.assets.filter((a) => a.group === g).sort((a, b) => val(b) - val(a));
        return (
          <Card key={g}>
            <div className="row-between"><h2>{ASSET_GROUPS[g]}</h2><b>{tomanShort(nw.byGroup[g] ?? 0)}</b></div>
            <ul className="asset-list">
              {items.map((a) => (
                <li key={a.id}>
                  {a.linkedLoanId ? (
                    <div className="asset-row static">
                      <span className="ar-name"><b>{a.name}</b><small className="muted">{a.location} · برابر ماندهٔ وام</small>
                        <label className="check"><input type="checkbox" checked={!!a.doubtful} onChange={(e) => db.finAssets.put({ ...a, doubtful: e.target.checked, updatedAt: Date.now() })} /> احتمال وصول کم (از ارزش خالص حذف شود)</label>
                      </span>
                      <Toman v={val(a)} />
                    </div>
                  ) : editing?.id === a.id ? (
                    <AssetForm initial={a} prices={f.prices} onClose={() => setEditing(null)} />
                  ) : (
                    <button className="asset-row" onClick={() => setEditing(a)}>
                      <span className="ar-name">
                        <b>{a.name}</b>
                        <small className="muted">
                          {[a.location, a.quantity !== null ? `${num(+a.quantity.toFixed(3))} ${a.unit}` : '',
                            a.valueMode === 'price' ? `× ${toman(unitPrice(a, pm))}` : ''].filter(Boolean).join(' · ')}
                        </small>
                      </span>
                      <Toman v={val(a)} />
                    </button>
                  )}
                </li>
              ))}
            </ul>
          </Card>
        );
      })}

      <PriceTable prices={f.prices} />
    </>
  );
}
