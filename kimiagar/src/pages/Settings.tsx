import { useEffect, useRef, useState } from 'react';
import { useLiveQuery } from 'dexie-react-hooks';
import { db, DEFAULT_FIN_SETTINGS, uid } from '../db';
import { recategorizeAll } from '../finance/importer';
import { DEFAULT_TELEGRAM, generateSecret, saveTelegram, syncTelegram, telegramSetup, telegramTest } from '../finance/telegram';
import { patchSettings, useAllDays, useDims, useSettings } from '../hooks';
import { Card, IntInput, JalaliDateInput, Segmented } from '../components/ui';
import { exportAll, importBackup, undoLastImport, validateBackup, type BackupFile, type ImportMode } from '../lib/backup';
import { saveFile, type SaveResult } from '../pwa';
import { actionsCsv, commitmentsCsv, daysCsv } from '../lib/export';
import { todayISO } from '../lib/dates';
import { num } from '../lib/format';
import type { CommitmentDef, CommitmentKind, Dimension } from '../types';
import { WALK_BLANK } from '../defaults';

const KIND_LABEL: Record<CommitmentKind, string> = {
  simple: 'ساده', multiplier: 'ضرب در تعداد (خیر)', streak: 'روزهای متوالی', star: 'ستاره بازنویسی',
};

/** Swap `order` of item i with its neighbour (dir -1 up, +1 down) and save. */
async function move<T extends { id: string; order: number }>(table: 'commitmentDefs' | 'dimensions', list: T[], i: number, dir: number) {
  const j = i + dir;
  if (j < 0 || j >= list.length) return;
  const a = list[i], b = list[j];
  await db.transaction('rw', db.table(table), async () => {
    await db.table(table).update(a.id, { order: b.order });
    await db.table(table).update(b.id, { order: a.order });
  });
}

function CommitmentEditor() {
  const defs = useLiveQuery(() => db.commitmentDefs.orderBy('order').toArray(), []) ?? [];
  const put = (d: CommitmentDef, patch: Partial<CommitmentDef>) => db.commitmentDefs.put({ ...d, ...patch });
  const max = defs.filter((d) => d.active).reduce((s, d) => s + Math.max(0, d.yesPts), 0);
  return (
    <Card>
      <h2>تعهدات روزانه</h2>
      <p className="muted">
        تغییرات فقط روی روزهای تازه اعمال می‌شود. هر روز قوانین زمان ساخت خودش را نگه می‌دارد
        (در صفحهٔ روز، «اعمال قوانین فعلی» را بزنید). جمع «بله»ها: <b>{num(max)}</b>
      </p>
      <ol className="editor-list">
        {defs.map((d, i) => (
          <li key={d.id} className={d.active ? '' : 'inactive'}>
            <textarea rows={2} value={d.label} onChange={(e) => put(d, { label: e.target.value })} />
            <div className="row-wrap">
              <label>بله <IntInput value={d.yesPts} min={-100} max={100} onChange={(v) => v !== null && put(d, { yesPts: v })} /></label>
              <label>خیر <IntInput value={d.noPts} min={-100} max={100} onChange={(v) => v !== null && put(d, { noPts: v })} /></label>
              <select value={d.kind} onChange={(e) => put(d, { kind: e.target.value as CommitmentKind })}>
                {Object.entries(KIND_LABEL).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
              </select>
              <label className="check"><input type="checkbox" checked={d.active} onChange={(e) => put(d, { active: e.target.checked })} /> فعال</label>
              <button className="ghost small" onClick={() => move('commitmentDefs', defs, i, -1)} aria-label="بالا">▲</button>
              <button className="ghost small" onClick={() => move('commitmentDefs', defs, i, 1)} aria-label="پایین">▼</button>
            </div>
          </li>
        ))}
      </ol>
      <button className="ghost" onClick={() => db.commitmentDefs.add({
        id: uid(), order: (defs.at(-1)?.order ?? 0) + 1, label: 'تعهد جدید', yesPts: 5, noPts: 0, kind: 'simple', active: true,
      })}>افزودن تعهد</button>
    </Card>
  );
}

function DimensionEditor() {
  const dims = useDims();
  const put = (d: Dimension, patch: Partial<Dimension>) => db.dimensions.put({ ...d, ...patch });
  return (
    <Card>
      <h2>ابعاد زندگی و دسته‌ها</h2>
      <ol className="editor-list">
        {dims.map((d, i) => (
          <li key={d.id} className={d.active ? '' : 'inactive'}>
            <div className="row-wrap">
              <input value={d.name} onChange={(e) => put(d, { name: e.target.value })} />
              <select value={d.kind} onChange={(e) => put(d, { kind: e.target.value as Dimension['kind'] })}>
                <option value="dimension">بُعد زندگی</option>
                <option value="category">دستهٔ جدا</option>
              </select>
              <label className="check"><input type="checkbox" checked={d.active} onChange={(e) => put(d, { active: e.target.checked })} /> فعال</label>
              <button className="ghost small" onClick={() => move('dimensions', dims, i, -1)} aria-label="بالا">▲</button>
              <button className="ghost small" onClick={() => move('dimensions', dims, i, 1)} aria-label="پایین">▼</button>
            </div>
          </li>
        ))}
      </ol>
      <button className="ghost" onClick={() => db.dimensions.add({ id: uid(), name: 'جدید', order: (dims.at(-1)?.order ?? 0) + 1, active: true, kind: 'dimension' })}>افزودن</button>
    </Card>
  );
}

function BackupSection() {
  const settings = useSettings();
  const days = useAllDays() ?? [];
  const dims = useDims();
  const fileRef = useRef<HTMLInputElement>(null);
  const [msg, setMsg] = useState('');
  const [retry, setRetry] = useState<null | { name: string; content: string; mime: string; isBackup: boolean }>(null);
  const stamp = todayISO();

  const done = async (r: SaveResult, f: { name: string; content: string; mime: string; isBackup: boolean }) => {
    if (r === 'needs-tap') { setRetry(f); setMsg(''); return; }
    setRetry(null);
    if (r === 'cancelled') return setMsg('ذخیره لغو شد.');
    if (f.isBackup) await patchSettings({ lastBackupAt: Date.now() });
    setMsg(f.isBackup ? 'فایل پشتیبان ساخته شد. آن را جای امنی نگه دارید (مثلاً Files یا Saved Messages تلگرام).' : 'فایل ساخته شد.');
  };
  const save = async (name: string, content: string, mime: string, isBackup = false) => {
    const f = { name, content, mime, isBackup };
    await done(await saveFile(name, content, mime), f);
  };
  const backup = async () => {
    const b = await exportAll();
    await save(`kimiagar-backup-${stamp}.json`, JSON.stringify(b, null, 1), 'application/json', true);
  };

  const [pending, setPending] = useState<null | { b: BackupFile; counts: Record<string, number> }>(null);
  const snapshot = useLiveQuery(() => db.snapshots.get('before-import'), []);
  const panelRef = useRef<HTMLDivElement>(null);
  const msgRef = useRef<HTMLParagraphElement>(null);
  // Bring the choice panel / result message into view (they sit below the fold on phones).
  useEffect(() => { if (pending) panelRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' }); }, [pending]);
  useEffect(() => { if (msg) msgRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' }); }, [msg]);

  // Step 1: read and check the file, then let the person choose how to import it.
  const pick = async (file: File) => {
    try {
      const b = JSON.parse(await file.text()) as BackupFile;
      setPending({ b, counts: validateBackup(b) });
      setMsg('');
    } catch (e) {
      setMsg(`خطا: ${(e as Error).message}`);
    } finally {
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  // Step 2: import (merge by default). A snapshot is always saved first, so it can be undone.
  const runImport = async (mode: ImportMode) => {
    if (!pending) return;
    if (mode === 'replace' && !confirm('همهٔ اطلاعات این دستگاه (از جمله تنظیمات و برنامه‌ریزی‌ها) با محتوای فایل جایگزین می‌شود. مطمئن هستید؟')) return;
    try {
      const stats = await importBackup(pending.b, mode);
      setPending(null);
      setMsg(stats
        ? `ادغام انجام شد ✓ — روز جدید: ${num(stats.daysAdded)} · روز به‌روزشده از فایل: ${num(stats.daysUpdated)} · روزِ جدیدترِ همین دستگاه که حفظ شد: ${num(stats.daysKept)} · موارد دیگر اضافه‌شده: ${num(stats.othersAdded)}. تنظیمات این دستگاه دست نخورد.`
        : 'جایگزینی کامل انجام شد ✓');
    } catch (e) {
      setMsg(`خطا: ${(e as Error).message}`);
    }
  };

  const undo = async () => {
    if (!confirm('اطلاعات به وضعیتِ دقیقاً قبل از آخرین «وارد کردن» برگردد؟')) return;
    setMsg((await undoLastImport()) ? 'برگردانده شد ✓ — اطلاعات مثل قبل از آخرین وارد کردن است.' : 'چیزی برای برگرداندن نیست.');
  };

  return (
    <Card>
      <h2>پشتیبان و خروجی</h2>
      <p className="muted">
        همهٔ اطلاعات فقط روی همین دستگاه است. گوشی و کامپیوتر همگام نمی‌شوند؛ برای انتقال، پشتیبان بگیرید و در دستگاه دیگر «وارد کردن از فایل» را بزنید؛ اطلاعات دو دستگاه با هم ادغام می‌شود.
        {settings.lastBackupAt && <> آخرین پشتیبان: {new Date(settings.lastBackupAt).toLocaleDateString('fa-IR')}</>}
      </p>
      <div className="actions-row">
        <button onClick={backup}>پشتیبان‌گیری (JSON)</button>
        <button className="ghost" onClick={() => fileRef.current?.click()}>وارد کردن از فایل…</button>
        <input ref={fileRef} type="file" accept="application/json,.json,text/plain" hidden onChange={(e) => e.target.files?.[0] && pick(e.target.files[0])} />
      </div>
      {pending && (
        <div className="import-panel" ref={panelRef}>
          <p>
            <b>فایل پشتیبان آماده است.</b> روزها: {num(pending.counts.days)} · تمرین ستاره: {num(pending.counts.starExercises)} ·
            تجربه‌ها: {num(pending.counts.experiences)} · رضایت‌ها: {num(pending.counts.dimRatings)}
            {(pending.counts.finAssets + pending.counts.finLoans + pending.counts.finInstallments + pending.counts.finTransactions) > 0 && (
              <><br />مالی — دارایی: {num(pending.counts.finAssets)} · وام: {num(pending.counts.finLoans)} · قسط: {num(pending.counts.finInstallments)}{pending.counts.finTransactions > 0 && <> · تراکنش: {num(pending.counts.finTransactions)}</>}</>
            )}
            <br /><span className="muted">ساخته‌شده در: {new Date(pending.b.exportedAt).toLocaleString('fa-IR')}</span>
          </p>
          <button onClick={() => runImport('merge')}>ادغام با اطلاعات این دستگاه (پیشنهادی)</button>
          <p className="muted small-note">
            چیزی پاک نمی‌شود. از هر روز، نسخه‌ای که آخرین بار ویرایش شده می‌ماند؛ تنظیمات و برنامه‌ریزی‌های این دستگاه حفظ می‌شوند و فقط موارد تازهٔ فایل اضافه می‌شوند.
          </p>
          <div className="actions-row">
            <button className="ghost small" onClick={() => runImport('replace')}>جایگزینی کامل با فایل</button>
            <button className="ghost small" onClick={() => setPending(null)}>انصراف</button>
          </div>
        </div>
      )}
      {snapshot && !pending && (
        <p className="muted small-note">
          آخرین وارد کردن: {new Date(snapshot.at).toLocaleString('fa-IR')} — <button className="ghost small" onClick={undo}>برگرداندن آخرین وارد کردن</button>
        </p>
      )}
      <div className="actions-row">
        <button className="ghost small" onClick={() => save(`kimiagar-days-${stamp}.csv`, daysCsv(days), 'text/csv')}>CSV روزها</button>
        <button className="ghost small" onClick={() => save(`kimiagar-actions-${stamp}.csv`, actionsCsv(days, dims), 'text/csv')}>CSV اقدام‌ها</button>
        <button className="ghost small" onClick={() => save(`kimiagar-commitments-${stamp}.csv`, commitmentsCsv(days), 'text/csv')}>CSV تعهدات</button>
      </div>
      {retry && (
        <p className="msg">
          فایل آماده است. <button onClick={async () => done(await saveFile(retry.name, retry.content, retry.mime), retry)}>ذخیره / ارسال فایل</button>
        </p>
      )}
      {msg && <p className="msg" ref={msgRef}>{msg}</p>}
    </Card>
  );
}

function FinanceSettings() {
  const fs = useLiveQuery(() => db.finSettings.get('main'), []);
  const rules = useLiveQuery(() => db.finRules.where('source').equals('learned').toArray(), []) ?? [];
  const cats = useLiveQuery(() => db.finCategories.toArray(), []) ?? [];
  const [names, setNames] = useState<string | null>(null);
  const [msg, setMsg] = useState('');
  const text = names ?? (fs?.ownerNames ?? []).join('\n');
  const saveNames = async () => {
    const ownerNames = text.split('\n').map((x) => x.trim()).filter(Boolean);
    const cur = (await db.finSettings.get('main')) ?? DEFAULT_FIN_SETTINGS;
    await db.finSettings.put({ ...cur, ownerNames, updatedAt: Date.now() });
    const n = await recategorizeAll();
    setNames(null); setMsg(`ذخیره شد؛ ${num(n)} تراکنش دوباره دسته‌بندی شد.`);
  };
  return (
    <Card>
      <h2>مالی</h2>
      <label className="field-block"><b>نام صاحب حساب‌ها</b>
        <span className="muted small-note"> (هر خط یک نام؛ برای تشخیص انتقال بین حساب‌های خودتان. از صورت‌حساب سامان خودکار برداشته می‌شود و فقط روی همین دستگاه می‌ماند.)</span>
        <textarea rows={2} value={text} onChange={(e) => setNames(e.target.value)} />
      </label>
      {names !== null && <button className="small" onClick={saveNames}>ذخیره</button>}
      <h3>قانون‌های یادگرفته ({num(rules.length)})</h3>
      {!rules.length && <p className="muted small-note">وقتی دستهٔ یک تراکنش را عوض کنید و «قانون بساز» را بزنید، اینجا می‌آید.</p>}
      <ul className="simple-list">
        {rules.sort((a, b) => b.updatedAt - a.updatedAt).map((r) => (
          <li key={r.id}>
            <span>«{r.pattern}» ← {cats.find((c) => c.id === r.categoryId)?.name ?? r.categoryId}</span>
            <button className="ghost small" onClick={async () => { await db.finRules.delete(r.id); const n = await recategorizeAll(); setMsg(`حذف شد؛ ${num(n)} تراکنش دوباره دسته‌بندی شد.`); }}>حذف</button>
          </li>
        ))}
      </ul>
      {msg && <p className="msg">{msg}</p>}
    </Card>
  );
}

/** Text field that keeps what you type locally (no lost characters) and saves every change in the background. */
function SavedInput({ value, onSave, ...rest }: { value: string; onSave: (v: string) => void } & Omit<React.InputHTMLAttributes<HTMLInputElement>, 'value' | 'onChange'>) {
  const [text, setText] = useState(value);
  const [focus, setFocus] = useState(false);
  useEffect(() => { if (!focus) setText(value); }, [value, focus]);
  return <input {...rest} value={text} onFocus={() => setFocus(true)} onBlur={() => setFocus(false)} onChange={(e) => { setText(e.target.value); onSave(e.target.value.trim()); }} />;
}

function TelegramSettingsCard() {
  const fs = useLiveQuery(() => db.finSettings.get('main'), []);
  const t = { ...DEFAULT_TELEGRAM, ...(fs?.telegram ?? {}) };
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(false);
  const run = async (label: string, f: () => Promise<{ ok: boolean; error?: string }>) => {
    setBusy(true); setMsg('');
    const r = await f();
    setBusy(false);
    setMsg(r.ok ? `${label}: انجام شد ✓` : `${label}: ${r.error}`);
  };
  const copy = async () => { try { await navigator.clipboard.writeText(t.secret); setMsg('رمز کپی شد.'); } catch { /* ignore */ } };
  return (
    <Card>
      <h2>یادآور تلگرام</h2>
      <p className="muted small-note">
        فقط فهرست اقساط پرداخت‌نشده (نام وام، شماره، مبلغ، سررسید) و تاریخ آخرین آپلود صورت‌حساب به Worker شما فرستاده می‌شود؛
        هیچ تراکنش، موجودی یا دارایی‌ای فرستاده نمی‌شود. راهنمای راه‌اندازی: فایل telegram-worker/README.fa.md در گیت‌هاب.
      </p>
      <label className="field-block"><b>نشانی Worker</b>
        <SavedInput dir="ltr" value={t.workerUrl} placeholder="https://kimiagar-bot.xxxx.workers.dev" onSave={(workerUrl) => saveTelegram({ workerUrl })} />
      </label>
      <label className="field-block"><b>رمز همگام‌سازی (SYNC_SECRET)</b>
        <div className="row-gap">
          <SavedInput dir="ltr" value={t.secret} onSave={(secret) => saveTelegram({ secret })} />
          {!t.secret ? <button className="small" onClick={() => saveTelegram({ secret: generateSecret() })}>ساختن رمز</button>
            : <button className="ghost small" onClick={copy}>کپی</button>}
        </div>
      </label>
      <div className="actions-row"><button className="ghost small" disabled={busy || !t.workerUrl || !t.secret} onClick={() => run('اتصال بات', telegramSetup)}>اتصال بات</button></div>
      <label className="field-block"><b>شناسهٔ گفتگو (از /start در بات)</b>
        <SavedInput dir="ltr" inputMode="numeric" value={t.chatId} onSave={(chatId) => saveTelegram({ chatId })} />
      </label>
      <label className="check"><input type="checkbox" checked={t.enabled} onChange={(e) => saveTelegram({ enabled: e.target.checked, lastSyncHash: null })} /> یادآورها روشن باشد (همگام‌سازی خودکار)</label>
      <div className="actions-row">
        <button className="small" disabled={busy || !t.chatId} onClick={() => run('همگام‌سازی', () => syncTelegram(true))}>همگام‌سازی الان</button>
        <button className="ghost small" disabled={busy || !t.chatId} onClick={() => run('پیام آزمایشی', async () => { const s = await syncTelegram(true); return s.ok ? telegramTest() : s; })}>ارسال پیام آزمایشی</button>
      </div>
      <p className="muted small-note">
        {t.lastSyncAt ? `آخرین همگام‌سازی: ${new Date(t.lastSyncAt).toLocaleString('fa-IR')}` : 'هنوز همگام‌سازی نشده.'}
        {t.lastError && <span className="err"> · خطا: {t.lastError}</span>}
      </p>
      {msg && <p className="msg">{msg}</p>}
    </Card>
  );
}

export function Settings() {
  const s = useSettings();
  return (
    <div className="page settings">
      <h1>تنظیمات</h1>
      <Card>
        <label className="field-inline"><b>نام کیمیاگر:</b><input value={s.name} onChange={(e) => patchSettings({ name: e.target.value })} /></label>
        <label className="field-inline"><b>تاریخ شروع دوره:</b><JalaliDateInput value={s.courseStart} onChange={(courseStart) => patchSettings({ courseStart })} allowEmpty /></label>
        <label className="field-inline"><b>طول دوره (روز):</b><IntInput value={s.courseLength} min={1} max={999} onChange={(v) => v && patchSettings({ courseLength: v })} /></label>
        <div className="field-inline"><b>سقف امتیاز کارت‌ها:</b>
          {s.cardMax.map((m, i) => (
            <IntInput key={i} value={m} min={0} max={100} ariaLabel={`سقف کارت ${i + 1}`}
              onChange={(v) => v !== null && patchSettings({ cardMax: s.cardMax.map((x, j) => (j === i ? v : x)) })} />
          ))}
        </div>
        <label className="field-inline"><b>جای خالی ردیف پیاده‌روی («{WALK_BLANK}»):</b><input value={s.walkBlank} onChange={(e) => patchSettings({ walkBlank: e.target.value })} /></label>
        <label className="field-inline"><b>فاصلهٔ تجربهٔ جدید (روز):</b><IntInput value={s.expIntervalDays} min={1} max={365} onChange={(v) => v && patchSettings({ expIntervalDays: v })} /></label>
        <div className="field-inline"><b>ارقام:</b>
          <Segmented clearable={false} value={s.digits} onChange={(digits) => digits && patchSettings({ digits })}
            options={[{ value: 'fa', label: '۱۲۳' }, { value: 'latin', label: '123' }]} />
        </div>
      </Card>
      <BackupSection />
      <FinanceSettings />
      <TelegramSettingsCard />
      <CommitmentEditor />
      <DimensionEditor />
      <p className="muted small-note app-version">نسخهٔ برنامه: {__APP_BUILD__}</p>
    </div>
  );
}
