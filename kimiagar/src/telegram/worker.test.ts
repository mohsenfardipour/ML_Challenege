import { afterEach, describe, expect, it, vi } from 'vitest';
import worker, { handleScheduled, type Env } from './worker';
import type { SyncPayload } from './reminders';

function env(): Env & { store: Map<string, string> } {
  const store = new Map<string, string>();
  return { TELEGRAM_BOT_TOKEN: 'TEST', SYNC_SECRET: 'secret-123', store, KIMIAGAR: { get: async (k) => store.get(k) ?? null, put: async (k, v) => { store.set(k, v); } } };
}
const sent: { method: string; body: any }[] = [];
afterEach(() => { sent.length = 0; vi.unstubAllGlobals(); });
function mockTelegram() {
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit) => {
    sent.push({ method: String(url).split('/').pop()!, body: JSON.parse(String(init.body)) });
    return new Response(JSON.stringify({ ok: true }));
  }));
}
const post = (path: string, body: unknown, headers: Record<string, string> = {}) =>
  new Request(`https://bot.example.workers.dev${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json', Origin: 'https://mohsenfardipour.github.io', ...headers }, body: JSON.stringify(body) });
const payload: SyncPayload = {
  v: 1, sentAt: 0, lastImportAt: null, chatId: '123456',
  installments: [{ id: 'a', loan: 'وام نمونه', number: 1, total: 6, dueISO: '2026-12-27', amount: 1000, autoDeductAfterDays: 3 }],
};

describe('telegram worker', () => {
  it('rejects /sync without the secret', async () => {
    const e = env();
    expect((await worker.fetch(post('/sync', payload), e)).status).toBe(401);
    expect((await worker.fetch(post('/sync', payload, { Authorization: 'Bearer wrong' }), e)).status).toBe(401);
    expect(e.store.size).toBe(0);
  });
  it('accepts /sync with the secret, stores installments and the chat id; CORS for the app origin', async () => {
    const e = env();
    const r = await worker.fetch(post('/sync', payload, { Authorization: 'Bearer secret-123' }), e);
    expect(r.status).toBe(200);
    expect(await r.json()).toMatchObject({ ok: true, chatLinked: true, count: 1 });
    expect(r.headers.get('Access-Control-Allow-Origin')).toBe('https://mohsenfardipour.github.io');
    expect(e.store.get('chat')).toBe('123456');
  });
  it('/start replies with the chat id; webhook must carry the secret token', async () => {
    mockTelegram();
    const e = env();
    expect((await worker.fetch(post('/telegram', { message: { chat: { id: 777 }, text: '/start' } }), e)).status).toBe(401);
    await worker.fetch(post('/telegram', { message: { chat: { id: 777 }, text: '/start' } }, { 'X-Telegram-Bot-Api-Secret-Token': 'secret-123' }), e);
    expect(sent[0].method).toBe('sendMessage');
    expect(sent[0].body.text).toContain('777');
  });
  it('/next answers only the linked chat', async () => {
    mockTelegram();
    const e = env();
    await worker.fetch(post('/sync', payload, { Authorization: 'Bearer secret-123' }), e);
    await worker.fetch(post('/telegram', { message: { chat: { id: 999 }, text: '/next' } }, { 'X-Telegram-Bot-Api-Secret-Token': 'secret-123' }), e);
    expect(sent).toHaveLength(0);
    await worker.fetch(post('/telegram', { message: { chat: { id: 123456 }, text: '/next' } }, { 'X-Telegram-Bot-Api-Secret-Token': 'secret-123' }), e);
    expect(sent[0].body.chat_id).toBe('123456');
  });
  it('daily cron sends the due reminders to the linked chat; weekly cron sends the upload reminder', async () => {
    mockTelegram();
    const e = env();
    await worker.fetch(post('/sync', payload, { Authorization: 'Bearer secret-123' }), e);
    const n = await handleScheduled('30 5 * * *', e, Date.parse('2026-12-24T05:30:00Z')); // 3 days before 2026-12-27
    expect(n).toBe(1);
    expect(sent[0].body.text).toContain('۳ روز دیگر');
    sent.length = 0;
    expect(await handleScheduled('30 14 * * 5', e, Date.parse('2026-12-25T14:30:00Z'))).toBe(1);
    expect(sent[0].body.text).toContain('مرور مالی هفتگی');
  });
  it('/setup registers the webhook with the secret token', async () => {
    mockTelegram();
    const r = await worker.fetch(post('/setup', {}, { Authorization: 'Bearer secret-123' }), env());
    expect(r.status).toBe(200);
    expect(sent[0]).toMatchObject({ method: 'setWebhook', body: { url: 'https://bot.example.workers.dev/telegram', secret_token: 'secret-123' } });
  });
});
