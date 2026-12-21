import { describe, expect, it } from 'vitest';
import { dailyMessages, nextWeekText, tehranToday, weeklyUploadReminder, type SyncedInstallment } from './reminders';

const inst = (p: Partial<SyncedInstallment>): SyncedInstallment => ({
  id: 'x', loan: 'وام نمونه', number: 1, total: 6, dueISO: '2026-12-27', amount: 23_015_785, autoDeductAfterDays: null, ...p,
});
const today = '2026-12-24';
const msgs = (p: Partial<SyncedInstallment>, t = today) => dailyMessages([inst(p)], t);

describe('daily installment reminders (fake dates)', () => {
  it('3 days, 1 day and the due day', () => {
    expect(msgs({ dueISO: '2026-12-27' })[0]).toContain('۳ روز دیگر');
    expect(msgs({ dueISO: '2026-12-25' })[0]).toContain('فردا');
    expect(msgs({ dueISO: '2026-12-24' })[0]).toContain('امروز');
    expect(msgs({ dueISO: '2026-12-26' })).toHaveLength(0); // 2 days: no message
    expect(msgs({ dueISO: '2026-12-31' })).toHaveLength(0);
  });
  it('message format: name, number, amount, Jalali date, auto-deduct warning', () => {
    const m = msgs({ dueISO: '2026-12-27', autoDeductAfterDays: 3, number: 1, total: 6 })[0];
    expect(m).toContain('⏰ یادآوری قسط');
    expect(m).toContain('وام نمونه — قسط ۱ از ۶');
    expect(m).toContain('۲۳٬۰۱۵٬۷۸۵ تومان');
    expect(m).toContain('۱۴۰۵/۱۰/۰۶');
    expect(m).toContain('۳ روز بعد از سررسید، خودکار از دارایی کسر می‌شود');
  });
  it('auto-deduct loans: urgent warnings after the due date until the deduction day', () => {
    const due = '2026-12-24';
    const m1 = msgs({ dueISO: due, autoDeductAfterDays: 3 }, '2026-12-25')[0];
    const m2 = msgs({ dueISO: due, autoDeductAfterDays: 3 }, '2026-12-26')[0];
    const m3 = msgs({ dueISO: due, autoDeductAfterDays: 3 }, '2026-12-27')[0];
    expect(m1).toContain('🚨 فوری');
    expect(m1).toContain('۲ روز دیگر مبلغ از دارایی کسر می‌شود');
    expect(m2).toContain('فردا مبلغ از دارایی کسر می‌شود');
    expect(m3).toContain('امروز مبلغ از دارایی کسر می‌شود');
    expect(msgs({ dueISO: due, autoDeductAfterDays: 3 }, '2026-12-28')).toHaveLength(0); // already deducted
  });
  it('other loans: daily overdue message', () => {
    expect(msgs({ dueISO: '2026-12-14' })[0]).toContain('❗ قسط معوق');
    expect(msgs({ dueISO: '2026-12-14' })[0]).toContain('۱۰ روز گذشته');
  });
  it('loans for someone else: follow-up on the due day and weekly after', () => {
    const p = { forName: 'علی', received: false, autoDeductAfterDays: 3 };
    expect(msgs({ ...p, dueISO: '2026-12-24' }).some((m) => m.includes('👤 پیگیری طلب') && m.includes('علی'))).toBe(true);
    expect(msgs({ ...p, dueISO: '2026-12-17' }).some((m) => m.includes('پیگیری طلب'))).toBe(true);  // 7 days later
    expect(msgs({ ...p, dueISO: '2026-12-20' }).some((m) => m.includes('پیگیری طلب'))).toBe(false); // 4 days later
    expect(msgs({ ...p, received: true, dueISO: '2026-12-24' }).some((m) => m.includes('پیگیری طلب'))).toBe(false);
    // paid to the bank but not paid back: only the follow-up, no payment reminder
    const paidOnly = msgs({ ...p, paid: true, dueISO: '2026-12-24' });
    expect(paidOnly).toHaveLength(1);
    expect(paidOnly[0]).toContain('پیگیری طلب');
  });
});

describe('weekly upload reminder and /next', () => {
  const now = Date.parse('2026-12-25T14:30:00Z');
  it('only when the last upload is older than 7 days (or never)', () => {
    expect(weeklyUploadReminder(now - 3 * 86400000, now)).toBeNull();
    expect(weeklyUploadReminder(now - 9 * 86400000, now, 'https://example.org/app')).toContain('۹ روز از آخرین آپلود');
    expect(weeklyUploadReminder(null, now)).toContain('هنوز صورت‌حسابی آپلود نشده');
  });
  it('/next lists the coming 7 days with a total', () => {
    const t = nextWeekText([inst({ dueISO: '2026-12-27', amount: 1000 }), inst({ id: 'y', dueISO: '2026-12-30', amount: 500 }), inst({ id: 'z', dueISO: '2027-02-01' })], today);
    expect(t).toContain('جمع: ۱٬۵۰۰ تومان');
    expect(t.split('\n•').length - 1).toBe(2);
    expect(nextWeekText([], today)).toContain('قسطی ندارید');
  });
  it('Tehran date (UTC+3:30)', () => {
    expect(tehranToday(Date.parse('2026-12-24T20:29:00Z'))).toBe('2026-12-24');
    expect(tehranToday(Date.parse('2026-12-24T20:31:00Z'))).toBe('2026-12-25');
  });
});
