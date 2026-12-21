// App ↔ Telegram reminder Worker. Sends ONLY unpaid installments (loan name, number, amount, due date) and the
// last statement-upload time. Never transactions, balances or assets.
import { db, DEFAULT_FIN_SETTINGS } from '../db';
import type { Installment, Loan, TelegramSettings } from './types';
import type { SyncPayload } from '../telegram/reminders';
import { hash } from './statements';

export const DEFAULT_TELEGRAM: TelegramSettings = { workerUrl: '', secret: '', chatId: '', enabled: false, lastSyncAt: null, lastSyncHash: null, lastError: null };

export function generateSecret(len = 32): string {
  const abc = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
  const bytes = crypto.getRandomValues(new Uint8Array(len));
  return Array.from(bytes, (b) => abc[b % abc.length]).join('');
}

export function buildPayload(loans: Loan[], installments: Installment[], lastImportAt: number | null, chatId: string, appUrl: string): SyncPayload {
  const byId = new Map(loans.map((l) => [l.id, l]));
  const list = installments.filter((i) => {
    const l = byId.get(i.loanId);
    return l && (!i.paid || (l.beneficiary === 'other' && !i.receivedFromBeneficiary));
  }).map((i) => {
    const l = byId.get(i.loanId)!;
    return {
      id: i.id, loan: l.name, number: i.number, total: l.totalCount, dueISO: i.dueISO, amount: Math.round(i.amount),
      autoDeductAfterDays: l.autoDeductAfterDays, paid: i.paid || undefined,
      forName: l.beneficiary === 'other' ? l.beneficiaryName : undefined, received: l.beneficiary === 'other' ? !!i.receivedFromBeneficiary : undefined,
    };
  }).sort((a, b) => a.dueISO.localeCompare(b.dueISO));
  return { v: 1, installments: list, lastImportAt, chatId: chatId || undefined, appUrl, sentAt: Date.now() };
}

const contentHash = (p: SyncPayload) => hash(JSON.stringify({ ...p, sentAt: 0 }));

export async function telegramSettings(): Promise<TelegramSettings> {
  return { ...DEFAULT_TELEGRAM, ...((await db.finSettings.get('main'))?.telegram ?? {}) };
}

export async function saveTelegram(patch: Partial<TelegramSettings>) {
  const cur = (await db.finSettings.get('main')) ?? DEFAULT_FIN_SETTINGS;
  await db.finSettings.put({ ...cur, telegram: { ...DEFAULT_TELEGRAM, ...(cur.telegram ?? {}), ...patch }, updatedAt: Date.now() });
}

async function call(t: TelegramSettings, path: string, body: unknown): Promise<{ ok: boolean; error?: string; [k: string]: unknown }> {
  if (!t.workerUrl || !t.secret) return { ok: false, error: 'نشانی Worker و رمز را وارد کنید.' };
  try {
    const r = await fetch(`${t.workerUrl.replace(/\/+$/, '')}${path}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${t.secret}` }, body: JSON.stringify(body),
    });
    const j = await r.json().catch(() => ({}));
    return r.ok ? { ok: true, ...j } : { ok: false, error: (j as { error?: string }).error ?? `خطای ${r.status}` };
  } catch {
    return { ok: false, error: 'اتصال به Worker برقرار نشد (اینترنت / فیلترینگ / نشانی).' };
  }
}

/** Send the current installments if they changed since the last successful sync (or always with force). */
export async function syncTelegram(force = false): Promise<{ ok: boolean; skipped?: boolean; error?: string }> {
  const t = await telegramSettings();
  if (!t.enabled && !force) return { ok: true, skipped: true };
  const [loans, inst, fs] = await Promise.all([db.finLoans.toArray(), db.finInstallments.toArray(), db.finSettings.get('main')]);
  const appUrl = location.origin + location.pathname;
  const payload = buildPayload(loans, inst, fs?.lastImportAt ?? null, t.chatId, appUrl);
  const h = contentHash(payload);
  if (!force && h === t.lastSyncHash) return { ok: true, skipped: true };
  const r = await call(t, '/sync', payload);
  await saveTelegram(r.ok ? { lastSyncAt: Date.now(), lastSyncHash: h, lastError: null } : { lastError: r.error ?? 'خطا' });
  return r.ok ? { ok: true } : { ok: false, error: r.error };
}

export async function telegramSetup() { return call(await telegramSettings(), '/setup', {}); }
export async function telegramTest() { return call(await telegramSettings(), '/test', {}); }
