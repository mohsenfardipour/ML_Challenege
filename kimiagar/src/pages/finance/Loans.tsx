import { useState } from 'react';
import { Card, IntInput, JalaliDateInput } from '../../components/ui';
import { db } from '../../db';
import { daysFrom, loanStatus } from '../../finance/calc';
import { tomanShort } from '../../finance/money';
import { LOAN_KINDS, type Installment, type Loan } from '../../finance/types';
import { todayISO } from '../../lib/dates';
import { fmtJalali, num } from '../../lib/format';
import { MoneyInput, Toman, daysLabel, useFinance } from './common';
import { markPaid } from './Dashboard';
import { go } from '../../hooks';

function LoanEditor({ loan, onClose }: { loan: Loan; onClose: () => void }) {
  const [l, setL] = useState(loan);
  const set = (p: Partial<Loan>) => setL((x) => ({ ...x, ...p }));
  const save = async () => { await db.finLoans.put({ ...l, updatedAt: Date.now() }); onClose(); };
  const del = async () => {
    if (!confirm(`«${l.name}» و همهٔ اقساطش حذف شود؟`)) return;
    await db.transaction('rw', db.finLoans, db.finInstallments, db.finAssets, async () => {
      await db.finInstallments.where('loanId').equals(l.id).delete();
      await db.finAssets.filter((a) => a.linkedLoanId === l.id).delete();
      await db.finLoans.delete(l.id);
    });
    onClose();
  };
  return (
    <div className="fin-form">
      <div className="form-2">
        <label className="field-block"><b>مانده‌ی واقعی (تومان)</b>
          <MoneyInput value={l.remaining} onChange={(remaining) => set({ remaining })} placeholder="نامعلوم = اصل وام حساب می‌شود" />
        </label>
        <label className="field-block"><b>مبلغ هر قسط</b><MoneyInput value={l.installmentAmount} onChange={(installmentAmount) => set({ installmentAmount })} /></label>
      </div>
      <div className="form-2">
        <label className="field-block"><b>اصل وام</b><MoneyInput value={l.principal} onChange={(principal) => set({ principal })} /></label>
        <label className="field-block"><b>سررسید نهایی</b><JalaliDateInput value={l.finalDueISO} onChange={(finalDueISO) => set({ finalDueISO })} allowEmpty /></label>
      </div>
      <div className="form-2">
        <label className="field-block"><b>اقساط پرداخت‌شده</b><IntInput value={l.paidCount} min={0} max={999} onChange={(v) => set({ paidCount: v ?? 0 })} /></label>
        <label className="field-block"><b>کل اقساط</b><IntInput value={l.totalCount} min={0} max={999} onChange={(totalCount) => set({ totalCount })} /></label>
      </div>
      <label className="field-block"><b>برداشت خودکار بعد از چند روز تأخیر؟</b>
        <IntInput value={l.autoDeductAfterDays} min={0} max={90} onChange={(autoDeductAfterDays) => set({ autoDeductAfterDays })} />
      </label>
      <label className="field-block"><b>وثیقه</b><input value={l.collateralNote} onChange={(e) => set({ collateralNote: e.target.value })} /></label>
      <label className="field-block"><b>یادداشت</b><input value={l.note} onChange={(e) => set({ note: e.target.value })} /></label>
      <div className="actions-row"><button onClick={save}>ذخیره</button><button className="ghost" onClick={onClose}>انصراف</button><button className="ghost danger" onClick={del}>حذف وام</button></div>
    </div>
  );
}

export function LoansPage() {
  const f = useFinance();
  const [open, setOpen] = useState<string | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  if (!f.ready) return <p className="muted">در حال بارگذاری…</p>;
  const today = todayISO();
  const rows = f.loans.map((l) => ({ l, s: loanStatus(l, f.installments, today) }))
    .sort((a, b) => (a.s.next?.dueISO ?? '9999').localeCompare(b.s.next?.dueISO ?? '9999'));
  const total = rows.reduce((s, r) => s + r.s.debt, 0);

  if (!rows.length) return <Card><p className="muted">هنوز وامی ثبت نشده.</p><button onClick={() => go('finance/loans/new')}>+ وام جدید</button></Card>;

  const toggleReceived = async (i: Installment, v: boolean) =>
    db.finInstallments.put({ ...i, receivedFromBeneficiary: v, receivedAtISO: v ? today : null, updatedAt: Date.now() });

  return (
    <>
      <Card>
        <div className="row-between">
          <div><span className="muted">جمع بدهی‌ها</span><div className="big-num"><Toman v={total} /></div></div>
          <button onClick={() => go('finance/loans/new')}>+ وام جدید</button>
        </div>
      </Card>
      {rows.map(({ l, s }) => {
        const insts = f.installments.filter((i) => i.loanId === l.id).sort((a, b) => a.number - b.number);
        const progress = l.totalCount ? Math.min(1, l.paidCount / l.totalCount) : null;
        return (
          <Card key={l.id} className={s.overdue.length ? 'loan overdue' : 'loan'}>
            <div className="row-between">
              <div>
                <h2>{l.name}</h2>
                <small className="muted">{[l.lender, LOAN_KINDS[l.kind]].filter(Boolean).join(' · ')}</small>
                {l.beneficiary === 'other' && <div className="for-other">برای {l.beneficiaryName}</div>}
              </div>
              <div className="loan-debt">
                <Toman v={s.debt} />
                {s.estimated && <span className="badge">تخمینی</span>}
              </div>
            </div>
            {progress !== null && (
              <div className="loan-progress" aria-label="پیشرفت بازپرداخت">
                <span className="lp-bar"><i style={{ width: `${progress * 100}%` }} /></span>
                <small>{num(l.paidCount)} از {num(l.totalCount!)} قسط</small>
              </div>
            )}
            {s.next && (
              <p className={s.overdue.length ? 'loan-next overdue' : 'loan-next'}>
                {s.overdue.length ? `⚠️ ${num(s.overdue.length)} قسط معوق — ` : 'قسط بعدی: '}
                <Toman v={s.next.amount} /> · {fmtJalali(s.next.dueISO)} ({daysLabel(daysFrom(today, s.next.dueISO))})
              </p>
            )}
            {!s.next && l.finalDueISO && <p className="muted">سررسید نهایی: {fmtJalali(l.finalDueISO)}</p>}
            {l.autoDeductAfterDays != null && <p className="il-warn">⚠️ {num(l.autoDeductAfterDays)} روز بعد از سررسید، خودکار از دارایی کسر می‌شود.</p>}
            {s.estimated && <p className="muted small-note">مانده و قسط این وام هنوز وارد نشده؛ تا آن موقع اصل وام ({tomanShort(l.principal ?? 0)}) حساب می‌شود.</p>}
            {l.collateralNote && <p className="muted small-note">وثیقه: {l.collateralNote}</p>}

            <div className="actions-row">
              {insts.length > 0 && <button className="ghost small" onClick={() => setOpen(open === l.id ? null : l.id)}>{open === l.id ? 'بستن اقساط' : `اقساط (${num(insts.length)})`}</button>}
              <button className="ghost small" onClick={() => setEditing(editing === l.id ? null : l.id)}>ویرایش</button>
            </div>
            {editing === l.id && <LoanEditor loan={l} onClose={() => setEditing(null)} />}
            {open === l.id && (
              <ul className="inst-table">
                {insts.map((i) => {
                  const d = daysFrom(today, i.dueISO);
                  return (
                    <li key={i.id} className={!i.paid && d < 0 ? 'overdue' : i.paid ? 'paid' : ''}>
                      <label className="check">
                        <input type="checkbox" checked={i.paid} onChange={(e) => markPaid(i, e.target.checked)} />
                        <span>قسط {num(i.number)}</span>
                      </label>
                      <span>{fmtJalali(i.dueISO)}</span>
                      <Toman v={i.amount} />
                      {l.beneficiary === 'other' && (
                        <label className="check recv"><input type="checkbox" checked={!!i.receivedFromBeneficiary} onChange={(e) => toggleReceived(i, e.target.checked)} /> دریافت از {l.beneficiaryName}</label>
                      )}
                      {i.note && <small className="muted">{i.note}</small>}
                    </li>
                  );
                })}
              </ul>
            )}
          </Card>
        );
      })}
    </>
  );
}
