// Pure finance calculations (no DB, no UI). Tested in calc.test.ts.
import type { FinAsset, FinPrice, Installment, Loan } from './types';

const DAY = 86400000;

export function priceMap(prices: FinPrice[]): Map<string, FinPrice> {
  return new Map(prices.map((p) => [p.key, p]));
}

/** Current value of an asset in toman (price × quantity × factor, or the manual value). */
export function assetValue(a: FinAsset, prices: Map<string, FinPrice>): number {
  if (a.valueMode === 'price') {
    const p = a.priceKey ? prices.get(a.priceKey) : undefined;
    return (a.quantity ?? 0) * (p?.value ?? 0) * (a.factor || 1);
  }
  return a.value ?? 0;
}

/** Unit price implied by the asset (for display): price×factor, or value/quantity. */
export function unitPrice(a: FinAsset, prices: Map<string, FinPrice>): number | null {
  if (a.valueMode === 'price') return (prices.get(a.priceKey ?? '')?.value ?? 0) * (a.factor || 1);
  return a.quantity ? (a.value ?? 0) / a.quantity : null;
}

export interface LoanStatus {
  debt: number;            // amount counted as debt
  estimated: boolean;      // remaining unknown → principal used
  unpaid: Installment[];   // sorted by due date
  next: Installment | null;
  overdue: Installment[];  // unpaid and due before today
}

export function loanStatus(loan: Loan, installments: Installment[], todayISO: string): LoanStatus {
  const mine = installments.filter((i) => i.loanId === loan.id).sort((a, b) => a.dueISO.localeCompare(b.dueISO) || a.number - b.number);
  const unpaid = mine.filter((i) => !i.paid);
  const estimated = loan.remaining === null;
  const debt = loan.remaining ?? loan.principal ?? unpaid.reduce((s, i) => s + i.amount, 0);
  return { debt: Math.max(0, debt), estimated, unpaid, next: unpaid[0] ?? null, overdue: unpaid.filter((i) => i.dueISO < todayISO) };
}

export interface NetWorth {
  totalAssets: number;
  totalDebts: number;
  netWorth: number;
  debtRatio: number | null;          // debts / assets
  byGroup: Record<string, number>;   // asset group → total
  estimatedDebts: number;            // part of debts that is an estimate
}

export function netWorth(assets: FinAsset[], loans: Loan[], installments: Installment[], prices: FinPrice[], todayISO: string): NetWorth {
  const pm = priceMap(prices);
  const byGroup: Record<string, number> = {};
  let totalAssets = 0;
  for (const a of assets) {
    const v = receivableValue(a, loans, installments, todayISO) ?? assetValue(a, pm);
    totalAssets += v;
    byGroup[a.group] = (byGroup[a.group] ?? 0) + v;
  }
  let totalDebts = 0, estimatedDebts = 0;
  for (const l of loans) {
    const s = loanStatus(l, installments, todayISO);
    totalDebts += s.debt;
    if (s.estimated) estimatedDebts += s.debt;
  }
  return { totalAssets, totalDebts, netWorth: totalAssets - totalDebts, debtRatio: totalAssets > 0 ? totalDebts / totalAssets : null, byGroup, estimatedDebts };
}

/** Unpaid installments due within `days` days from today, plus all overdue ones (overdue first). */
export function upcomingInstallments(installments: Installment[], todayISO: string, days = 7): Installment[] {
  const t = Date.parse(todayISO);
  const end = t + days * DAY;
  return installments
    .filter((i) => !i.paid && Date.parse(i.dueISO) <= end)
    .sort((a, b) => a.dueISO.localeCompare(b.dueISO));
}

/**
 * Mark an installment paid/unpaid and keep the loan in step: a known `remaining` goes down (or back up)
 * by the installment amount and `paidCount` follows. Returns the updated pair.
 */
export function setInstallmentPaid(loan: Loan, inst: Installment, paid: boolean, nowISO: string, now: number): { loan: Loan; inst: Installment } {
  if (inst.paid === paid) return { loan, inst };
  const sign = paid ? -1 : 1;
  return {
    inst: { ...inst, paid, paidAtISO: paid ? nowISO : null, updatedAt: now },
    loan: {
      ...loan,
      remaining: loan.remaining === null ? null : Math.max(0, loan.remaining + sign * inst.amount),
      paidCount: Math.max(0, loan.paidCount - sign),
      updatedAt: now,
    },
  };
}

/** Days from today to an ISO date (negative = past). */
export function daysFrom(todayISO: string, iso: string): number {
  return Math.round((Date.parse(iso) - Date.parse(todayISO)) / DAY);
}

// ---------- Phase 6: new loans, receivables ----------

/**
 * Value of a «طلب از اشخاص» linked to a loan taken for someone else: equal to that loan's remaining debt
 * (so net worth is unchanged), or 0 when marked «احتمال وصول کم». null if the asset isn't such a receivable.
 */
export function receivableValue(a: FinAsset, loans: Loan[], installments: Installment[], todayISO: string): number | null {
  if (!a.linkedLoanId) return null;
  const loan = loans.find((l) => l.id === a.linkedLoanId);
  if (!loan || a.doubtful) return 0;
  return loanStatus(loan, installments, todayISO).debt;
}

/** Equal-installment payment: P·r / (1 − (1+r)^−n), r = annual% / 12. Rate 0 → P / n. */
export function installmentPayment(principal: number, annualRatePct: number, count: number): number {
  if (count <= 0) return 0;
  const r = annualRatePct / 100 / 12;
  if (r === 0) return principal / count;
  return (principal * r) / (1 - Math.pow(1 + r, -count));
}

/** ISO date + n Jalali months, keeping the day of month (clamped to the month length, e.g. 31 → 30). */
export function addJalaliMonths(iso: string, n: number, toJalali: (iso: string) => { jy: number; jm: number; jd: number },
  fromJalali: (y: number, m: number, d: number) => string | null, monthLen: (y: number, m: number) => number, day?: number): string {
  const j = toJalali(iso);
  const idx = j.jy * 12 + (j.jm - 1) + n;
  const y = Math.floor(idx / 12), m = (idx % 12) + 1;
  return fromJalali(y, m, Math.min(day ?? j.jd, monthLen(y, m)))!;
}

export interface ScheduleInput {
  loanId: string;
  firstDueISO: string;     // due date of the first REMAINING installment
  startNumber: number;     // its number (paidCount + 1)
  count: number;           // how many remaining installments
  amount: number;          // each installment
  lastAmount?: number | null;
  intervalMonths: number;  // 1 = monthly
}

export function buildSchedule(x: ScheduleInput, dates: { toJalali: Parameters<typeof addJalaliMonths>[2]; fromJalali: Parameters<typeof addJalaliMonths>[3]; monthLen: Parameters<typeof addJalaliMonths>[4] }, now: number): Installment[] {
  const day = dates.toJalali(x.firstDueISO).jd;
  return Array.from({ length: Math.max(0, x.count) }, (_, k) => ({
    id: `${x.loanId}-${x.startNumber + k}`,
    loanId: x.loanId,
    number: x.startNumber + k,
    dueISO: k === 0 ? x.firstDueISO : addJalaliMonths(x.firstDueISO, k * x.intervalMonths, dates.toJalali, dates.fromJalali, dates.monthLen, day),
    amount: k === x.count - 1 && x.lastAmount ? x.lastAmount : x.amount,
    paid: false, paidAtISO: null, note: '', updatedAt: now,
  }));
}

/** Loans taken for others: total debt and installments due that the person hasn't paid back yet. */
export function forOthers(loans: Loan[], installments: Installment[], todayISO: string): { debt: number; overdueReceivable: number; count: number } {
  const theirs = loans.filter((l) => l.beneficiary === 'other');
  let debt = 0, overdueReceivable = 0;
  for (const l of theirs) {
    debt += loanStatus(l, installments, todayISO).debt;
    overdueReceivable += installments.filter((i) => i.loanId === l.id && i.dueISO <= todayISO && !i.receivedFromBeneficiary).reduce((s, i) => s + i.amount, 0);
  }
  return { debt, overdueReceivable, count: theirs.length };
}
