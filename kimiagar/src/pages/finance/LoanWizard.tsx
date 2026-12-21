// «وام جدید»: one question per screen, then a summary with the generated (editable) installment table.
import { useMemo, useState } from 'react';
import { useLiveQuery } from 'dexie-react-hooks';
import { Card, IntInput, JalaliDateInput } from '../../components/ui';
import { db, uid } from '../../db';
import { go } from '../../hooks';
import { buildSchedule, installmentPayment } from '../../finance/calc';
import { toman } from '../../finance/money';
import { LENDER_SUGGESTIONS, LOAN_KINDS, type Installment, type Loan, type LoanKind } from '../../finance/types';
import { addDays, isoToJalali, jalaliToISO, monthLength, todayISO } from '../../lib/dates';
import { fmtJalali, num } from '../../lib/format';
import { MoneyInput } from './common';

const DATES = { toJalali: isoToJalali, fromJalali: jalaliToISO, monthLen: monthLength };
type Plan = NonNullable<Loan['repaymentPlan']>;
const PLANS: Record<Plan, string> = { same: 'هر ماه همان مبلغ قسط را می‌دهد', custom: 'مبلغ دیگری می‌دهد', lumpsum: 'یکجا در یک تاریخ مشخص', unknown: 'نامشخص' };

interface W {
  beneficiary: 'self' | 'other'; beneficiaryName: string; repaymentPlan: Plan;
  lender: string; kind: LoanKind; principal: number | null; rial: boolean;
  totalCount: number | null; paidCount: number | null;
  knowAmount: boolean; installmentAmount: number | null; interestRate: number | null;
  firstDueISO: string; intervalMonths: number;
  autoDeductAfterDays: number | null; latePenaltyRate: number | null;
  collateralNote: string; collateralAssetId: string;
  name: string;
}

const STEP_TITLES: Record<string, string> = {
  who: 'این وام برای کیست؟', other: 'برای چه کسی؟', lender: 'وام‌دهنده', kind: 'نوع وام', principal: 'مبلغ اصل وام',
  counts: 'تعداد اقساط', amount: 'مبلغ هر قسط', due: 'سررسید اقساط', late: 'تأخیر', collateral: 'وثیقه (اختیاری)', summary: 'خلاصه و تأیید',
};

export function LoanWizard() {
  const assets = useLiveQuery(() => db.finAssets.toArray(), []) ?? [];
  const [w, setW] = useState<W>({
    beneficiary: 'self', beneficiaryName: '', repaymentPlan: 'same', lender: '', kind: 'bank', principal: null, rial: false,
    totalCount: null, paidCount: 0, knowAmount: true, installmentAmount: null, interestRate: null,
    firstDueISO: addDays(todayISO(), 30), intervalMonths: 1, autoDeductAfterDays: null, latePenaltyRate: null,
    collateralNote: '', collateralAssetId: '', name: '',
  });
  const set = (p: Partial<W>) => setW((x) => ({ ...x, ...p }));
  const steps = useMemo(() => ['who', ...(w.beneficiary === 'other' ? ['other'] : []), 'lender', 'kind', 'principal', 'counts', 'amount', 'due', 'late', 'collateral', 'summary'], [w.beneficiary]);
  const [i, setI] = useState(0);
  const step = steps[Math.min(i, steps.length - 1)];

  const principalToman = w.principal === null ? null : w.rial ? w.principal / 10 : w.principal;
  const remainingCount = Math.max(0, (w.totalCount ?? 0) - (w.paidCount ?? 0));
  const computed = !w.knowAmount && principalToman && w.totalCount ? installmentPayment(principalToman, w.kind === 'qardh' && w.interestRate === null ? 4 : (w.interestRate ?? 0), w.totalCount) : null;
  const amount = w.knowAmount ? w.installmentAmount : computed === null ? null : Math.round(computed);

  const [rows, setRows] = useState<Installment[] | null>(null);
  const loanId = useMemo(() => uid(), []);
  const schedule = rows ?? (amount && remainingCount ? buildSchedule({ loanId, firstDueISO: w.firstDueISO, startNumber: (w.paidCount ?? 0) + 1, count: remainingCount, amount, intervalMonths: w.intervalMonths }, DATES, Date.now()) : []);

  const valid: Record<string, boolean> = {
    who: true, other: w.beneficiaryName.trim().length > 0, lender: w.lender.trim().length > 0, kind: true,
    principal: !!principalToman && principalToman > 0,
    counts: !!w.totalCount && w.totalCount > 0 && (w.paidCount ?? 0) >= 0 && (w.paidCount ?? 0) <= w.totalCount,
    amount: !!amount && amount > 0, due: !!w.firstDueISO, late: true, collateral: true, summary: schedule.length > 0 || remainingCount === 0,
  };
  const next = () => {
    if (step === 'collateral' && !w.name) set({ name: `${LOAN_KINDS[w.kind]} ${w.lender}`.trim() });
    setRows(null);
    setI(Math.min(i + 1, steps.length - 1));
  };

  const save = async () => {
    const now = Date.now();
    const remaining = schedule.reduce((s, x) => s + x.amount, 0) || principalToman;
    const loan: Loan = {
      id: loanId, name: w.name.trim() || `${LOAN_KINDS[w.kind]} ${w.lender}`, lender: w.lender.trim(), kind: w.kind,
      principal: principalToman, remaining, installmentAmount: amount, paidCount: w.paidCount ?? 0, totalCount: w.totalCount,
      finalDueISO: schedule.length ? schedule[schedule.length - 1].dueISO : null,
      autoDeductAfterDays: w.autoDeductAfterDays, collateralNote: w.collateralNote.trim(), collateralAssetId: w.collateralAssetId || null,
      note: '', updatedAt: now, beneficiary: w.beneficiary, beneficiaryName: w.beneficiary === 'other' ? w.beneficiaryName.trim() : undefined,
      repaymentPlan: w.beneficiary === 'other' ? w.repaymentPlan : undefined,
      interestRate: w.knowAmount ? null : (w.kind === 'qardh' && w.interestRate === null ? 4 : w.interestRate), latePenaltyRate: w.latePenaltyRate,
    };
    await db.transaction('rw', db.finLoans, db.finInstallments, db.finAssets, async () => {
      await db.finLoans.put(loan);
      await db.finInstallments.bulkPut(schedule.map((r) => ({ ...r, loanId, updatedAt: now })));
      if (w.beneficiary === 'other') {
        await db.finAssets.put({
          id: uid(), name: `طلب از ${loan.beneficiaryName}`, group: 'receivable', location: loan.name, quantity: null, unit: '',
          valueMode: 'manual', value: null, priceKey: null, factor: 1, accountId: null, note: 'برابر ماندهٔ وام؛ خودکار', updatedAt: now,
          linkedLoanId: loanId, doubtful: false,
        });
      }
    });
    go('finance/loans');
  };

  const chips = (items: string[], value: string, pick: (v: string) => void) => (
    <div className="chips wrap">{items.map((x) => <button key={x} type="button" className={`chip ${value === x ? 'on' : ''}`} onClick={() => pick(x)}>{x}</button>)}</div>
  );
  const choice = <T extends string>(opts: [T, string][], value: T, pick: (v: T) => void) => (
    <div className="choice-list" role="radiogroup">
      {opts.map(([k, l]) => <button key={k} role="radio" aria-checked={value === k} className={value === k ? 'on' : ''} onClick={() => pick(k)}>{l}</button>)}
    </div>
  );

  return (
    <Card className="wizard">
      <div className="wz-progress"><span>مرحلهٔ {num(i + 1)} از {num(steps.length)}</span><span className="wz-bar"><i style={{ width: `${((i + 1) / steps.length) * 100}%` }} /></span></div>
      <h2>{STEP_TITLES[step]}</h2>

      {step === 'who' && choice([['self', 'برای خودم'], ['other', 'برای شخص دیگری گرفته‌ام (به اسم من، پولش را او استفاده می‌کند)']], w.beneficiary, (beneficiary) => set({ beneficiary }))}
      {step === 'other' && (
        <>
          <label className="field-block"><b>اسم او</b><input value={w.beneficiaryName} onChange={(e) => set({ beneficiaryName: e.target.value })} /></label>
          <b>اقساط را چطور به تو برمی‌گرداند؟</b>
          {choice(Object.entries(PLANS) as [Plan, string][], w.repaymentPlan, (repaymentPlan) => set({ repaymentPlan }))}
          <p className="muted small-note">کل بدهی به اسم شما ثبت می‌شود و هم‌زمان یک «طلب از {w.beneficiaryName || 'او'}» به همان اندازه؛ پس ارزش خالص تغییر نمی‌کند ولی ریسکش دیده می‌شود.</p>
        </>
      )}
      {step === 'lender' && (
        <>
          <input value={w.lender} onChange={(e) => set({ lender: e.target.value })} placeholder="مثلاً بانک ملت" aria-label="وام‌دهنده" />
          {chips(LENDER_SUGGESTIONS, w.lender, (lender) => set({ lender }))}
        </>
      )}
      {step === 'kind' && choice(Object.entries(LOAN_KINDS) as [LoanKind, string][], w.kind, (kind) => set({ kind }))}
      {step === 'principal' && (
        <>
          <div className="seg mode"><button className={!w.rial ? 'on' : ''} onClick={() => set({ rial: false })}>تومان</button><button className={w.rial ? 'on' : ''} onClick={() => set({ rial: true })}>ریال</button></div>
          <MoneyInput value={w.principal} onChange={(principal) => set({ principal })} ariaLabel="مبلغ اصل وام" placeholder={w.rial ? 'به ریال' : 'به تومان'} />
          {w.rial && principalToman ? <p className="muted">= {toman(principalToman)} تومان</p> : null}
        </>
      )}
      {step === 'counts' && (
        <div className="form-2">
          <label className="field-block"><b>تعداد کل اقساط</b><IntInput value={w.totalCount} min={1} max={600} onChange={(totalCount) => set({ totalCount })} /></label>
          <label className="field-block"><b>پرداخت‌شده تا امروز</b><IntInput value={w.paidCount} min={0} max={600} onChange={(paidCount) => set({ paidCount: paidCount ?? 0 })} /></label>
        </div>
      )}
      {step === 'amount' && (
        <>
          {choice([['yes', 'مبلغ قسط را می‌دانم'], ['no', 'نمی‌دانم؛ از نرخ سود حساب کن']] as ['yes' | 'no', string][], w.knowAmount ? 'yes' : 'no', (v) => set({ knowAmount: v === 'yes' }))}
          {w.knowAmount ? (
            <label className="field-block"><b>مبلغ هر قسط (تومان)</b><MoneyInput value={w.installmentAmount} onChange={(installmentAmount) => set({ installmentAmount })} /></label>
          ) : (
            <>
              <label className="field-block"><b>نرخ سود سالانه (٪)</b>
                <MoneyInput value={w.interestRate} onChange={(interestRate) => set({ interestRate })} placeholder={w.kind === 'qardh' ? 'قرض‌الحسنه: کارمزد ۴٪' : 'مثلاً ۲۳'} />
              </label>
              {amount ? <p>قسط ماهانه (اقساط مساوی): <b>{toman(amount)}</b> تومان</p> : <p className="muted small-note">اصل وام و تعداد اقساط را در مرحله‌های قبل وارد کنید.</p>}
            </>
          )}
        </>
      )}
      {step === 'due' && (
        <>
          <label className="field-block"><b>سررسید اولین قسطِ باقی‌مانده</b><JalaliDateInput value={w.firstDueISO} onChange={(v) => v && set({ firstDueISO: v })} /></label>
          <label className="field-block"><b>فاصلهٔ اقساط</b>
            <select value={w.intervalMonths} onChange={(e) => set({ intervalMonths: Number(e.target.value) })}>
              <option value={1}>ماهانه</option><option value={2}>هر ۲ ماه</option><option value={3}>هر ۳ ماه</option><option value={6}>هر ۶ ماه</option>
            </select>
          </label>
        </>
      )}
      {step === 'late' && (
        <>
          <label className="field-block"><b>بعد از چند روز تأخیر خودکار برداشت می‌شود؟</b>
            <span className="muted small-note"> (مثلاً کاریزما: ۳ روز؛ اگر ندارد خالی بگذارید)</span>
            <IntInput value={w.autoDeductAfterDays} min={0} max={90} onChange={(autoDeductAfterDays) => set({ autoDeductAfterDays })} />
          </label>
          <label className="field-block"><b>نرخ جریمهٔ تأخیر (٪، اختیاری)</b><MoneyInput value={w.latePenaltyRate} onChange={(latePenaltyRate) => set({ latePenaltyRate })} /></label>
        </>
      )}
      {step === 'collateral' && (
        <>
          <label className="field-block"><b>توضیح وثیقه</b><input value={w.collateralNote} onChange={(e) => set({ collateralNote: e.target.value })} placeholder="مثلاً طرح مس" /></label>
          <label className="field-block"><b>کدام دارایی در گرو است؟</b>
            <select value={w.collateralAssetId} onChange={(e) => set({ collateralAssetId: e.target.value })}>
              <option value="">— هیچ‌کدام —</option>
              {assets.filter((a) => a.group !== 'receivable').map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}
            </select>
          </label>
        </>
      )}
      {step === 'summary' && (
        <>
          <label className="field-block"><b>نام وام</b><input value={w.name} onChange={(e) => set({ name: e.target.value })} /></label>
          <ul className="summary-list">
            <li><span>وام‌دهنده</span><b>{w.lender} · {LOAN_KINDS[w.kind]}</b></li>
            {w.beneficiary === 'other' && <li><span>برای</span><b>{w.beneficiaryName} ({PLANS[w.repaymentPlan]})</b></li>}
            <li><span>اصل وام</span><b>{toman(principalToman)} تومان</b></li>
            <li><span>اقساط</span><b>{num(w.paidCount ?? 0)} از {num(w.totalCount ?? 0)} پرداخت‌شده · {num(remainingCount)} مانده</b></li>
            <li><span>مانده (جمع اقساط)</span><b>{toman(schedule.reduce((s, x) => s + x.amount, 0))} تومان</b></li>
            {w.autoDeductAfterDays != null && <li><span>برداشت خودکار</span><b>{num(w.autoDeductAfterDays)} روز بعد از سررسید</b></li>}
          </ul>
          {schedule.length > 0 && (
            <>
              <h3>جدول اقساط <small className="muted">(قابل ویرایش)</small></h3>
              <ul className="sched">
                {schedule.map((r, k) => (
                  <li key={r.id}>
                    <span>قسط {num(r.number)}</span>
                    <JalaliDateInput value={r.dueISO} onChange={(v) => v && setRows(schedule.map((x, j) => (j === k ? { ...x, dueISO: v } : x)))} />
                    <MoneyInput value={r.amount} onChange={(v) => v !== null && setRows(schedule.map((x, j) => (j === k ? { ...x, amount: v } : x)))} ariaLabel={`مبلغ قسط ${r.number}`} allowEmpty={false} />
                  </li>
                ))}
              </ul>
              <p className="muted small-note">آخرین سررسید: {fmtJalali(schedule[schedule.length - 1].dueISO)}</p>
            </>
          )}
        </>
      )}

      <div className="actions-row wz-nav">
        {step === 'summary'
          ? <button onClick={save} disabled={!valid.summary}>ثبت وام</button>
          : <button onClick={next} disabled={!valid[step]}>بعدی</button>}
        {i > 0 && <button className="ghost" onClick={() => { setRows(null); setI(i - 1); }}>قبلی</button>}
        <button className="ghost small" onClick={() => go('finance/loans')}>انصراف</button>
      </div>
    </Card>
  );
}
