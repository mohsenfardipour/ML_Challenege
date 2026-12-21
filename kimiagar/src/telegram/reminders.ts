// Telegram reminder rules (pure; shared by the PWA tests and the Cloudflare Worker bundle).
// Only installment dates/amounts and loan names are ever sent to the Worker — never transactions or balances.
import { fmtJalali, num } from '../lib/format';
import { toman } from '../finance/money';

export interface SyncedInstallment {
  id: string;
  loan: string;                     // loan name
  number: number;
  total: number | null;             // total installments of the loan
  dueISO: string;
  amount: number;                   // toman
  autoDeductAfterDays: number | null;
  forName?: string;                 // loan taken for someone else
  received?: boolean;               // that person paid this installment back
  paid?: boolean;                   // already paid to the bank (sent only to follow up a loan for someone else)
}

export interface SyncPayload {
  v: 1;
  installments: SyncedInstallment[]; // unpaid only
  lastImportAt: number | null;       // last bank statement upload (ms)
  appUrl?: string;
  chatId?: string;
  sentAt: number;
}

const DAY = 86400000;
export const daysBetween = (fromISO: string, toISO: string) => Math.round((Date.parse(toISO) - Date.parse(fromISO)) / DAY);

/** Today's date in Tehran (UTC+3:30, no daylight saving since 2022). */
export function tehranToday(now: number): string {
  return new Date(now + 3.5 * 3600 * 1000).toISOString().slice(0, 10);
}

function header(i: SyncedInstallment) {
  return `${i.loan} — قسط ${num(i.number)}${i.total ? ` از ${num(i.total)}` : ''}`;
}
const when = (d: number) => (d === 0 ? 'امروز' : d === 1 ? 'فردا' : d > 0 ? `${num(d)} روز دیگر` : `${num(-d)} روز گذشته`);

/** All messages for one day (sent at 9:00 Tehran). */
export function dailyMessages(installments: SyncedInstallment[], today: string): string[] {
  const out: string[] = [];
  for (const i of [...installments].sort((a, b) => a.dueISO.localeCompare(b.dueISO))) {
    const d = daysBetween(today, i.dueISO); // days until due (negative = overdue)
    const auto = i.autoDeductAfterDays;
    const autoLine = auto != null ? `\n⚠️ ${num(auto)} روز بعد از سررسید، خودکار از دارایی کسر می‌شود.` : '';

    if (i.paid) { /* paid to the bank: only the follow-up below may apply */ }
    else if (d === 3 || d === 1 || d === 0) {
      out.push(`⏰ یادآوری قسط\n${header(i)}\nمبلغ: ${toman(i.amount)} تومان\nسررسید: ${fmtJalali(i.dueISO)} (${when(d)})${autoLine}`);
    } else if (d < 0 && auto != null && -d <= auto) {
      const left = auto + d; // days until automatic deduction
      out.push(`🚨 فوری — قسط پرداخت نشده\n${header(i)}\nمبلغ: ${toman(i.amount)} تومان · سررسید ${fmtJalali(i.dueISO)} (${when(d)})\n${left === 0 ? 'امروز' : left === 1 ? 'فردا' : `${num(left)} روز دیگر`} مبلغ از دارایی کسر می‌شود.`);
    } else if (d < 0 && auto == null) {
      out.push(`❗ قسط معوق\n${header(i)}\nمبلغ: ${toman(i.amount)} تومان · سررسید ${fmtJalali(i.dueISO)} (${when(d)})`);
    }

    // loan taken for someone else: they haven't paid this installment back
    if (i.forName && !i.received && d <= 0 && (d === 0 || -d % 7 === 0)) {
      out.push(`👤 پیگیری طلب\n${i.forName} قسط ${num(i.number)} «${i.loan}» (${toman(i.amount)} تومان) را هنوز نداده.`);
    }
  }
  return out;
}

/** Friday 18:00: remind the weekly review if the last statement upload is older than 7 days. */
export function weeklyUploadReminder(lastImportAt: number | null, now: number, appUrl?: string): string | null {
  const days = lastImportAt ? Math.floor((now - lastImportAt) / DAY) : null;
  if (days !== null && days <= 7) return null;
  return `🗓️ مرور مالی هفتگی (۱۰ دقیقه)\n${days === null ? 'هنوز صورت‌حسابی آپلود نشده.' : `${num(days)} روز از آخرین آپلود صورت‌حساب گذشته.`}\nصورت‌حساب سامان و رسالت را بگیرید و در کیمیاگر آپلود کنید.${appUrl ? `\n${appUrl}` : ''}`;
}

/** /next: installments due in the next 7 days (and overdue). */
export function nextWeekText(installments: SyncedInstallment[], today: string): string {
  const list = installments.filter((i) => !i.paid && daysBetween(today, i.dueISO) <= 7).sort((a, b) => a.dueISO.localeCompare(b.dueISO));
  if (!list.length) return '✅ در ۷ روز آینده قسطی ندارید.';
  const total = list.reduce((s, i) => s + i.amount, 0);
  return `📋 اقساط ۷ روز آینده\n${list.map((i) => `• ${header(i)}: ${toman(i.amount)} — ${fmtJalali(i.dueISO)} (${when(daysBetween(today, i.dueISO))})`).join('\n')}\nجمع: ${toman(total)} تومان`;
}
