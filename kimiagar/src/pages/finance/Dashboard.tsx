import { useMemo } from 'react';
import { Card } from '../../components/ui';
import { go } from '../../hooks';
import { db } from '../../db';
import { daysFrom, forOthers, loanStatus, netWorth, setInstallmentPaid, upcomingInstallments } from '../../finance/calc';
import { pct, tomanShort } from '../../finance/money';
import { ASSET_GROUPS } from '../../finance/types';
import type { Installment } from '../../finance/types';
import { todayISO } from '../../lib/dates';
import { fmtJalali, num } from '../../lib/format';
import { Toman, daysLabel, useFinance } from './common';
import { useLiveQuery } from 'dexie-react-hooks';
import { daysSince } from '../../finance/importer';

export async function markPaid(inst: Installment, paid: boolean) {
  await db.transaction('rw', db.finLoans, db.finInstallments, async () => {
    const loan = await db.finLoans.get(inst.loanId);
    if (!loan) return;
    const t = todayISO();
    const r = setInstallmentPaid(loan, inst, paid, t, Date.now());
    await db.finLoans.put(r.loan);
    await db.finInstallments.put(r.inst);
  });
}

/** «Last statement upload: X days ago»; the upload button stands out after 7 days. */
function DataStatus() {
  const s = useLiveQuery(() => db.finSettings.get('main'), []);
  const d = daysSince(s?.lastImportAt ?? null);
  const stale = d === null || d > 7;
  return (
    <Card className={stale ? 'data-status stale' : 'data-status'}>
      <div className="row-between">
        <span>{d === null ? 'هنوز صورت‌حسابی آپلود نشده.' : `آخرین آپلود صورت‌حساب: ${d === 0 ? 'امروز' : `${num(d)} روز پیش`}`}</span>
        <button className={stale ? 'small' : 'ghost small'} onClick={() => go('finance/import')}>آپلود صورت‌حساب</button>
      </div>
    </Card>
  );
}

export function FinanceDashboard() {
  const f = useFinance();
  const today = todayISO();
  const nw = useMemo(() => netWorth(f.assets, f.loans, f.installments, f.prices, today), [f.assets, f.loans, f.installments, f.prices, today]);
  if (!f.ready) return <p className="muted">در حال بارگذاری…</p>;

  if (!f.assets.length && !f.loans.length) {
    return (
      <Card>
        <h2>شروع</h2>
        <p>هنوز دارایی یا وامی ثبت نشده. دو راه دارید:</p>
        <ol className="steps">
          <li>اگر فایل اطلاعات اولیهٔ مالی دارید: <b>تنظیمات ← وارد کردن از فایل… ← ادغام</b>.</li>
          <li>یا دارایی‌ها را خودتان اضافه کنید.</li>
        </ol>
        <div className="actions-row"><button onClick={() => go('finance/assets')}>افزودن دارایی</button></div>
        <p className="muted small-note">همهٔ اطلاعات مالی فقط روی همین دستگاه ذخیره می‌شود.</p>
      </Card>
    );
  }

  const upcoming = upcomingInstallments(f.installments, today, 7);
  const loanName = (id: string) => f.loans.find((l) => l.id === id)?.name ?? '';
  const groups = Object.entries(nw.byGroup).sort((a, b) => b[1] - a[1]);

  return (
    <>
      <DataStatus />
      <Card className="networth">
        <div className="nw-label">ارزش خالص</div>
        <div className="nw-value"><Toman v={nw.netWorth} /></div>
        <div className="nw-grid">
          <div><span className="muted">دارایی‌ها</span><b>{tomanShort(nw.totalAssets)}</b></div>
          <div><span className="muted">بدهی‌ها</span><b>{tomanShort(nw.totalDebts)}</b></div>
          <div><span className="muted">بدهی به دارایی</span><b>{pct(nw.debtRatio)}</b></div>
        </div>
        {(() => { const o = forOthers(f.loans, f.installments, today); return o.count > 0 && (
          <p className="small-note for-other">بدهی‌هایی که برای دیگران گرفته‌اید: <b>{tomanShort(o.debt)}</b>{o.overdueReceivable > 0 && <> · طلب معوق: <b>{tomanShort(o.overdueReceivable)}</b></>}</p>
        ); })()}
        {nw.estimatedDebts > 0 && (
          <p className="muted small-note">{tomanShort(nw.estimatedDebts)} از بدهی‌ها «تخمینی» است (مانده‌ی چند وام هنوز وارد نشده). <a href="#/finance/loans">تکمیل در وام‌ها</a></p>
        )}
      </Card>

      <Card>
        <h2>اقساط ۷ روز آینده</h2>
        {!upcoming.length && <p className="muted">قسطی در ۷ روز آینده نیست.</p>}
        <ul className="inst-list">
          {upcoming.map((i) => {
            const d = daysFrom(today, i.dueISO);
            const loan = f.loans.find((l) => l.id === i.loanId);
            return (
              <li key={i.id} className={d < 0 ? 'overdue' : ''}>
                <div className="il-main">
                  <b>{loanName(i.loanId)}</b> <span className="muted">قسط {num(i.number)}</span>
                  <div className="il-sub"><Toman v={i.amount} /> · {fmtJalali(i.dueISO)} · <span className="il-days">{daysLabel(d)}</span></div>
                  {loan?.autoDeductAfterDays != null && (
                    <div className="il-warn">⚠️ {num(loan.autoDeductAfterDays)} روز بعد از سررسید خودکار از دارایی کسر می‌شود.</div>
                  )}
                </div>
                <button className="small" onClick={() => markPaid(i, true)}>پرداخت شد</button>
              </li>
            );
          })}
        </ul>
      </Card>

      <Card>
        <h2>ترکیب دارایی‌ها</h2>
        <ul className="group-list">
          {groups.map(([g, v]) => (
            <li key={g}>
              <span>{ASSET_GROUPS[g as keyof typeof ASSET_GROUPS] ?? g}</span>
              <span className="gl-bar"><i style={{ width: `${nw.totalAssets ? (v / nw.totalAssets) * 100 : 0}%` }} /></span>
              <b>{tomanShort(v)}</b>
            </li>
          ))}
        </ul>
        <div className="actions-row">
          <button className="ghost small" onClick={() => go('finance/assets')}>دارایی‌ها</button>
          <button className="ghost small" onClick={() => go('finance/loans')}>وام‌ها ({num(f.loans.filter((l) => loanStatus(l, f.installments, today).debt > 0).length)})</button>
        </div>
      </Card>
    </>
  );
}
