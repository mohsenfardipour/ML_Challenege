import { describe, expect, it } from 'vitest';
import { assetValue, loanStatus, netWorth, priceMap, setInstallmentPaid, upcomingInstallments } from './calc';
import { parseAmount, toman } from './money';
import type { FinAsset, FinPrice, Installment, Loan } from './types';

// Synthetic numbers only (no real personal data in the public repository).
const prices: FinPrice[] = [
  { key: 'gold24', label: 'طلا', value: 40_000_000, updatedAt: 0 },
  { key: 'EUR', label: 'یورو', value: 100_000, updatedAt: 0 },
];
const asset = (p: Partial<FinAsset>): FinAsset => ({
  id: Math.random().toString(), name: 'x', group: 'other', location: '', quantity: null, unit: '', valueMode: 'manual',
  value: null, priceKey: null, factor: 1, accountId: null, note: '', updatedAt: 0, ...p,
});
const loan = (p: Partial<Loan>): Loan => ({
  id: 'L', name: 'وام', lender: '', kind: 'bank', principal: null, remaining: null, installmentAmount: null, paidCount: 0,
  totalCount: null, finalDueISO: null, autoDeductAfterDays: null, collateralNote: '', collateralAssetId: null, note: '', updatedAt: 0, ...p,
});
const inst = (n: number, dueISO: string, amount: number, paid = false, loanId = 'L'): Installment => ({
  id: `${loanId}-${n}`, loanId, number: n, dueISO, amount, paid, paidAtISO: null, note: '', updatedAt: 0,
});

describe('asset values', () => {
  const pm = priceMap(prices);
  it('manual value', () => expect(assetValue(asset({ value: 1_500_000 }), pm)).toBe(1_500_000));
  it('18-karat gold = grams × 24k price × 18/24', () =>
    expect(assetValue(asset({ valueMode: 'price', priceKey: 'gold24', quantity: 5, factor: 18 / 24 }), pm)).toBe(150_000_000));
  it('currency = amount × rate', () => expect(assetValue(asset({ valueMode: 'price', priceKey: 'EUR', quantity: 2000 }), pm)).toBe(200_000_000));
  it('missing price counts as 0, not NaN', () => expect(assetValue(asset({ valueMode: 'price', priceKey: 'USD', quantity: 10 }), pm)).toBe(0));
});

describe('loans and net worth', () => {
  const today = '2026-12-20';
  it('known remaining is the debt; unknown remaining uses the principal and is marked estimated', () => {
    expect(loanStatus(loan({ remaining: 30_000_000, principal: 50_000_000 }), [], today)).toMatchObject({ debt: 30_000_000, estimated: false });
    expect(loanStatus(loan({ principal: 50_000_000 }), [], today)).toMatchObject({ debt: 50_000_000, estimated: true });
  });
  it('net worth = assets − debts; ratio and estimated part', () => {
    const nw = netWorth(
      [asset({ group: 'cash', value: 100_000_000 }), asset({ group: 'currency', valueMode: 'price', priceKey: 'EUR', quantity: 1000 })],
      [loan({ id: 'A', remaining: 40_000_000 }), loan({ id: 'B', principal: 10_000_000 })],
      [], prices, today,
    );
    expect(nw).toMatchObject({ totalAssets: 200_000_000, totalDebts: 50_000_000, netWorth: 150_000_000, debtRatio: 0.25, estimatedDebts: 10_000_000 });
    expect(nw.byGroup).toEqual({ cash: 100_000_000, currency: 100_000_000 });
  });
  it('overdue and next installment', () => {
    const s = loanStatus(loan({ remaining: 3 }), [inst(2, '2026-12-25', 1), inst(1, '2026-12-14', 1), inst(3, '2027-01-25', 1, true)], today);
    expect(s.next?.number).toBe(1);
    expect(s.overdue.map((i) => i.number)).toEqual([1]);
    expect(s.unpaid).toHaveLength(2);
  });
  it('upcoming 7 days includes overdue, excludes paid and later ones', () => {
    const list = upcomingInstallments([inst(1, '2026-12-14', 1), inst(2, '2026-12-26', 1), inst(3, '2026-12-28', 1), inst(4, '2026-12-22', 1, true)], today);
    expect(list.map((i) => i.number)).toEqual([1, 2]);
  });
  it('paying an installment lowers remaining and raises paidCount; undo restores both', () => {
    const l = loan({ remaining: 10_000_000, paidCount: 1 });
    const i = inst(2, '2026-12-25', 2_500_000);
    const paid = setInstallmentPaid(l, i, true, today, 1);
    expect(paid.loan).toMatchObject({ remaining: 7_500_000, paidCount: 2 });
    expect(paid.inst).toMatchObject({ paid: true, paidAtISO: today });
    const back = setInstallmentPaid(paid.loan, paid.inst, false, today, 2);
    expect(back.loan).toMatchObject({ remaining: 10_000_000, paidCount: 1 });
    expect(setInstallmentPaid(loan({ remaining: null }), i, true, today, 1).loan.remaining).toBeNull(); // estimate stays estimate
  });
});

describe('money', () => {
  it('formats toman with Persian digits and separators', () => expect(toman(853_496_000.4)).toBe('۸۵۳٬۴۹۶٬۰۰۰'));
  it('negative', () => expect(toman(-1500)).toBe('-۱٬۵۰۰'));
  it('parses Persian digits and separators', () => {
    expect(parseAmount('۲۳٬۰۱۵٬۷۸۵')).toBe(23_015_785);
    expect(parseAmount('1,500.5')).toBe(1500.5);
    expect(parseAmount('abc')).toBeNull();
  });
});

describe('short amounts', async () => {
  const { tomanShort, pct } = await import('./money');
  it('uses the Persian decimal separator', () => {
    expect(tomanShort(1_189_389_733)).toBe('۱٫۱۹ میلیارد');
    expect(tomanShort(335_912_179)).toBe('۳۳۵٫۹ میلیون');
    expect(pct(0.2824)).toBe('۲۸٫۲٪');
  });
});

describe('new loans (phase 6)', async () => {
  const { installmentPayment, buildSchedule, receivableValue, forOthers } = await import('./calc');
  const { isoToJalali, jalaliToISO, monthLength } = await import('../lib/dates');
  const dates = { toJalali: isoToJalali, fromJalali: jalaliToISO, monthLen: monthLength };
  it('equal installment from annual rate (standard annuity formula)', () => {
    expect(Math.round(installmentPayment(12_000_000, 0, 12))).toBe(1_000_000);
    // 100M, 23% yearly, 36 months ≈ 3,870,9xx
    expect(Math.round(installmentPayment(100_000_000, 23, 36))).toBeGreaterThan(3_870_000);
    expect(Math.round(installmentPayment(100_000_000, 23, 36))).toBeLessThan(3_872_000);
    // qardh-al-hasaneh fee 4%
    expect(Math.round(installmentPayment(49_000_000, 4, 24))).toBe(2_127_821); // checked independently
  });
  it('schedule: monthly on the same Jalali day, clamped to month length; last amount editable', () => {
    const s = buildSchedule({ loanId: 'L', firstDueISO: jalaliToISO(1405, 6, 31)!, startNumber: 3, count: 4, amount: 100, lastAmount: 90, intervalMonths: 1 }, dates, 0);
    expect(s.map((i) => i.number)).toEqual([3, 4, 5, 6]);
    expect(s.map((i) => { const j = isoToJalali(i.dueISO); return `${j.jm}/${j.jd}`; })).toEqual(['6/31', '7/30', '8/30', '9/30']);
    expect(s.map((i) => i.amount)).toEqual([100, 100, 100, 90]);
    expect(new Set(s.map((i) => i.id)).size).toBe(4);
    // year rollover
    const y = buildSchedule({ loanId: 'Y', firstDueISO: jalaliToISO(1405, 11, 10)!, startNumber: 1, count: 3, amount: 1, intervalMonths: 1 }, dates, 0);
    expect(y.map((i) => isoToJalali(i.dueISO))).toEqual([{ jy: 1405, jm: 11, jd: 10 }, { jy: 1405, jm: 12, jd: 10 }, { jy: 1406, jm: 1, jd: 10 }]);
  });
  it('a loan for someone else leaves net worth unchanged (debt + equal receivable); doubtful removes the receivable', () => {
    const l = loan({ id: 'O', remaining: 30_000_000, beneficiary: 'other', beneficiaryName: 'علی' });
    const recv = asset({ group: 'receivable', linkedLoanId: 'O' });
    const before = netWorth([asset({ value: 100_000_000 })], [], [], prices, '2026-12-20').netWorth;
    const after = netWorth([asset({ value: 100_000_000 }), recv], [l], [], prices, '2026-12-20');
    expect(after.netWorth).toBe(before);
    expect(after.totalDebts).toBe(30_000_000);
    expect(receivableValue({ ...recv, doubtful: true }, [l], [], '2026-12-20')).toBe(0);
    expect(netWorth([asset({ value: 100_000_000 }), { ...recv, doubtful: true }], [l], [], prices, '2026-12-20').netWorth).toBe(70_000_000);
  });
  it('for-others summary: debt and unpaid-back installments that are due', () => {
    const l = loan({ id: 'O', remaining: 3_000, beneficiary: 'other' });
    const ins = [inst(1, '2026-12-10', 1000, true, 'O'), inst(2, '2026-12-20', 1000, false, 'O'), { ...inst(3, '2027-01-20', 1000, false, 'O') }];
    ins[0].receivedFromBeneficiary = true;
    expect(forOthers([l], ins, '2026-12-20')).toEqual({ debt: 3_000, overdueReceivable: 1000, count: 1 });
  });
});
