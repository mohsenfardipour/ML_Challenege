// Upload a bank statement → (column mapping if unknown) → preview with categories → save.
import { useMemo, useRef, useState } from 'react';
import { useLiveQuery } from 'dexie-react-hooks';
import { Card } from '../../components/ui';
import { db } from '../../db';
import { go } from '../../hooks';
import { commitImport, finSettings, learnRule, prepareImport, readStatementFile, type PreparedImport } from '../../finance/importer';
import { categorize, headerSignature, maskCards, normalizeText } from '../../finance/statements';
import type { Category, ColumnMapping, Transaction } from '../../finance/types';
import type { Cell } from '../../finance/xlsx';
import { fmtJalali, num } from '../../lib/format';
import { Amount, CategorySelect, LearnPrompt } from './txParts';

type Stage = { kind: 'pick' } | { kind: 'busy' } | { kind: 'map'; rows: Cell[][]; name: string } | { kind: 'preview'; p: PreparedImport };

const FIELDS: { key: keyof ColumnMapping['cols']; label: string; required: boolean }[] = [
  { key: 'date', label: 'تاریخ (شمسی)', required: true },
  { key: 'time', label: 'ساعت', required: false },
  { key: 'out', label: 'برداشت', required: true },
  { key: 'in', label: 'واریز', required: true },
  { key: 'balance', label: 'مانده', required: false },
  { key: 'description', label: 'شرح', required: true },
  { key: 'rawType', label: 'نوع تراکنش', required: false },
];

function MappingForm({ rows, name, onDone }: { rows: Cell[][]; name: string; onDone: (m: ColumnMapping, headerIndex: number) => void }) {
  const guess = Math.max(0, rows.findIndex((r) => r.filter((c) => typeof c === 'string' && c.trim()).length >= 3));
  const [hi, setHi] = useState(guess);
  const header = rows[hi] ?? [];
  const [cols, setCols] = useState<Record<string, number | null>>({});
  const [unit, setUnit] = useState<'rial' | 'toman'>('rial');
  const [bank, setBank] = useState('');
  const ok = FIELDS.every((f) => !f.required || cols[f.key] != null) && bank.trim();
  return (
    <Card>
      <h2>این فرمت را نمی‌شناسم</h2>
      <p className="muted small-note">یک بار ستون‌ها را مشخص کنید؛ دفعه‌های بعد همین فرمت خودکار خوانده می‌شود.</p>
      <label className="field-block"><b>ردیف عنوان ستون‌ها</b>
        <select value={hi} onChange={(e) => setHi(Number(e.target.value))}>
          {rows.slice(0, 25).map((r, i) => <option key={i} value={i}>{num(i + 1)}: {r.filter(Boolean).map(normalizeText).join(' | ').slice(0, 60)}</option>)}
        </select>
      </label>
      <div className="form-2">
        {FIELDS.map((f) => (
          <label key={f.key} className="field-block"><b>{f.label}{f.required ? '' : ' (اختیاری)'}</b>
            <select value={cols[f.key] ?? ''} onChange={(e) => setCols({ ...cols, [f.key]: e.target.value === '' ? null : Number(e.target.value) })}>
              <option value="">—</option>
              {header.map((h, i) => (h === null || h === '' ? null : <option key={i} value={i}>{normalizeText(h)}</option>))}
            </select>
          </label>
        ))}
        <label className="field-block"><b>واحد مبالغ</b>
          <select value={unit} onChange={(e) => setUnit(e.target.value as 'rial' | 'toman')}><option value="rial">ریال</option><option value="toman">تومان</option></select>
        </label>
        <label className="field-block"><b>نام بانک / حساب</b><input value={bank} onChange={(e) => setBank(e.target.value)} placeholder="مثلاً بانک ملت" /></label>
      </div>
      <div className="actions-row">
        <button disabled={!ok} onClick={() => onDone({
          id: headerSignature(header), name, bank: bank.trim(), unit, updatedAt: Date.now(),
          cols: { date: cols.date!, time: cols.time ?? null, out: cols.out!, in: cols.in!, balance: cols.balance ?? null, description: cols.description!, rawType: cols.rawType ?? null },
        }, hi)}>ادامه</button>
        <button className="ghost" onClick={() => go('finance/import')}>انصراف</button>
      </div>
    </Card>
  );
}

function Preview({ p, onSaved }: { p: PreparedImport; onSaved: () => void }) {
  const categories = useLiveQuery(() => db.finCategories.toArray(), []) ?? [];
  const [txs, setTxs] = useState<Transaction[]>(() => [...p.fresh].sort((a, b) => `${b.dateISO}${b.time}`.localeCompare(`${a.dateISO}${a.time}`)));
  const [onlyMisc, setOnlyMisc] = useState(false);
  const [asking, setAsking] = useState<string | null>(null);
  const [limit, setLimit] = useState(80);
  const [saving, setSaving] = useState(false);
  const catName = (id: string) => categories.find((c) => c.id === id)?.name ?? id;
  const shown = useMemo(() => (onlyMisc ? txs.filter((t) => t.categoryId === 'misc') : txs), [txs, onlyMisc]);
  const miscCount = txs.filter((t) => t.categoryId === 'misc').length;
  const dates = p.all.map((t) => t.dateISO).sort();

  const change = (t: Transaction, categoryId: string) => {
    setTxs((all) => all.map((x) => (x.id === t.id ? { ...x, categoryId, isTransferOwn: categoryId === 'own', manuallyCategorized: true } : x)));
    setAsking(t.id);
  };
  const learn = async (t: Transaction, pattern: string, field: 'merchant' | 'description') => {
    const categoryId = txs.find((x) => x.id === t.id)!.categoryId;
    await learnRule(pattern, field, categoryId);
    const [rules, s] = await Promise.all([db.finRules.toArray(), finSettings()]);
    const owners = [...s.ownerNames, ...(p.holder ? [p.holder] : [])];
    setTxs((all) => all.map((x) => (x.manuallyCategorized ? x : { ...x, ...categorize(x, rules, owners) })));
    setAsking(null);
  };
  const save = async () => {
    setSaving(true);
    await commitImport(p, txs);
    onSaved();
  };

  return (
    <>
      <Card>
        <h2>{p.account.name}</h2>
        <div className="import-stats">
          <div><b>{num(p.all.length)}</b><span>کل ردیف‌ها</span></div>
          <div className="new"><b>{num(p.fresh.length)}</b><span>جدید</span></div>
          <div><b>{num(p.duplicates)}</b><span>تکراری</span></div>
        </div>
        {dates.length > 0 && <p className="muted small-note">از {fmtJalali(dates[0])} تا {fmtJalali(dates[dates.length - 1])}</p>}
        {!p.fresh.length && <p>همهٔ تراکنش‌های این فایل قبلاً وارد شده‌اند. با «تأیید» فقط موجودی حساب به‌روز می‌شود.</p>}
        <div className="actions-row">
          <button onClick={save} disabled={saving}>{saving ? 'در حال ذخیره…' : `تأیید و ذخیره${p.fresh.length ? ` (${num(txs.length)})` : ''}`}</button>
          <button className="ghost" onClick={() => go('finance')}>انصراف</button>
        </div>
      </Card>
      {txs.length > 0 && (
        <Card>
          <div className="row-between">
            <h2>تراکنش‌های جدید</h2>
            <label className="check"><input type="checkbox" checked={onlyMisc} onChange={(e) => setOnlyMisc(e.target.checked)} /> فقط «سایر» ({num(miscCount)})</label>
          </div>
          <ul className="tx-list">
            {shown.slice(0, limit).map((t) => (
              <li key={t.id}>
                <TxRow t={t} categories={categories} onChange={(id) => change(t, id)} />
                {asking === t.id && <LearnPrompt tx={t} categoryName={catName(t.categoryId)} onLearn={(pat, f) => learn(t, pat, f)} onSkip={() => setAsking(null)} />}
              </li>
            ))}
          </ul>
          {shown.length > limit && <button className="ghost small" onClick={() => setLimit(limit + 200)}>نمایش بیشتر ({num(shown.length - limit)})</button>}
        </Card>
      )}
    </>
  );
}

export function TxRow({ t, categories, onChange }: { t: Transaction; categories: ReturnType<typeof Array<import('../../finance/types').Category>>; onChange: (id: string) => void }) {
  return (
    <div className={`tx-row ${t.isTransferOwn ? 'own' : ''}`}>
      <div className="tx-main">
        <div className="tx-top"><b className="tx-title">{maskCards(t.merchant || t.rawType || 'تراکنش')}</b><Amount tx={t} /></div>
        <div className="tx-desc muted">{maskCards(t.description)}</div>
        <div className="tx-meta">
          <small className="muted">{fmtJalali(t.dateISO)} · {num(t.time.slice(0, 5))}</small>
          <CategorySelect value={t.categoryId} categories={categories} onChange={onChange} />
        </div>
      </div>
    </div>
  );
}

export function ImportPage() {
  const [stage, setStage] = useState<Stage>({ kind: 'pick' });
  const [err, setErr] = useState('');
  const fileRef = useRef<HTMLInputElement>(null);
  const lastImports = useLiveQuery(() => db.finImports.orderBy('importedAt').reverse().limit(5).toArray(), []) ?? [];
  const accounts = useLiveQuery(() => db.finAccounts.toArray(), []) ?? [];

  const pick = async (file: File) => {
    setErr(''); setStage({ kind: 'busy' });
    try {
      const rows = await readStatementFile(file);
      const p = await prepareImport(rows, file.name);
      setStage(p ? { kind: 'preview', p } : { kind: 'map', rows, name: file.name });
    } catch (e) {
      setErr((e as Error).message); setStage({ kind: 'pick' });
    } finally {
      if (fileRef.current) fileRef.current.value = '';
    }
  };
  const mapped = async (m: ColumnMapping, headerIndex: number) => {
    if (stage.kind !== 'map') return;
    await db.finMappings.put(m);
    try {
      const p = await prepareImport(stage.rows, stage.name, { mapping: m, headerIndex });
      setStage(p ? { kind: 'preview', p } : { kind: 'pick' });
    } catch (e) { setErr((e as Error).message); setStage({ kind: 'pick' }); }
  };

  if (stage.kind === 'map') return <MappingForm rows={stage.rows} name={stage.name} onDone={mapped} />;
  if (stage.kind === 'preview') return <Preview p={stage.p} onSaved={() => go('finance/transactions')} />;

  return (
    <Card>
      <h2>آپلود صورت‌حساب</h2>
      <p className="muted small-note">فایل اکسل (xlsx) یا CSV صورت‌حساب بانک را انتخاب کنید. سامان و رسالت خودکار شناخته می‌شوند؛ تراکنش‌های تکراری خودکار حذف می‌شوند. فایل فقط روی همین دستگاه خوانده می‌شود.</p>
      <div className="actions-row">
        <button onClick={() => fileRef.current?.click()} disabled={stage.kind === 'busy'}>{stage.kind === 'busy' ? 'در حال خواندن…' : 'انتخاب فایل'}</button>
        <input ref={fileRef} type="file" hidden accept=".xlsx,.csv,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,text/csv"
          onChange={(e) => e.target.files?.[0] && pick(e.target.files[0])} />
      </div>
      {err && <p className="msg">خطا: {err}</p>}
      {lastImports.length > 0 && (
        <>
          <h3>آپلودهای اخیر</h3>
          <ul className="simple-list">
            {lastImports.map((b) => (
              <li key={b.id}>
                <span>{new Date(b.importedAt).toLocaleDateString('fa-IR')}</span>
                <span className="muted">{accounts.find((a) => a.id === b.accountId)?.name ?? b.bankFormat} · {num(b.newCount)} جدید از {num(b.rowCount)}</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </Card>
  );
}
