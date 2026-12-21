// Kimiagar reminder bot — Cloudflare Worker (free plan). Built into telegram-worker/worker.js.
// Secrets (Cloudflare → Worker → Settings → Variables, type «Secret»): TELEGRAM_BOT_TOKEN, SYNC_SECRET.
// KV binding: KIMIAGAR. Cron triggers: "30 5 * * *" (09:00 Tehran daily) and "30 14 * * 5" (Friday 18:00 Tehran).
// Stores only what the app sends: unpaid installments (loan name, number, amount, due date) and the last upload time.
import { dailyMessages, nextWeekText, tehranToday, weeklyUploadReminder, type SyncPayload } from './reminders';

export interface KV { get(key: string): Promise<string | null>; put(key: string, value: string): Promise<void> }
export interface Env {
  TELEGRAM_BOT_TOKEN: string;
  SYNC_SECRET: string;
  KIMIAGAR: KV;
  ALLOWED_ORIGIN?: string;   // default: the GitHub Pages origin
}

const DEFAULT_ORIGIN = 'https://mohsenfardipour.github.io';
const WEEKLY_CRON = '30 14 * * 5';

function cors(env: Env, req: Request): Record<string, string> {
  const origin = req.headers.get('Origin') ?? '';
  const allowed = (env.ALLOWED_ORIGIN ?? DEFAULT_ORIGIN).split(',').map((s) => s.trim());
  return {
    'Access-Control-Allow-Origin': allowed.includes(origin) ? origin : allowed[0],
    'Access-Control-Allow-Methods': 'POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Authorization, Content-Type',
    'Access-Control-Max-Age': '86400',
    Vary: 'Origin',
  };
}
const json = (body: unknown, status: number, headers: Record<string, string>) =>
  new Response(JSON.stringify(body), { status, headers: { ...headers, 'Content-Type': 'application/json; charset=utf-8' } });

/** Constant-time comparison of the shared secret. */
function sameSecret(a: string, b: string): boolean {
  if (!a || !b || a.length !== b.length) return false;
  let r = 0;
  for (let i = 0; i < a.length; i++) r |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return r === 0;
}
const authorized = (req: Request, env: Env) => sameSecret((req.headers.get('Authorization') ?? '').replace(/^Bearer\s+/i, ''), env.SYNC_SECRET);

export async function tg(env: Env, method: string, body: unknown): Promise<{ ok: boolean; description?: string }> {
  const r = await fetch(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/${method}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  return r.json() as Promise<{ ok: boolean; description?: string }>;
}
const send = (env: Env, chatId: string, text: string) => tg(env, 'sendMessage', { chat_id: chatId, text, disable_web_page_preview: true });

async function state(env: Env): Promise<SyncPayload | null> {
  const s = await env.KIMIAGAR.get('state');
  return s ? (JSON.parse(s) as SyncPayload) : null;
}

export async function handleRequest(req: Request, env: Env): Promise<Response> {
  const url = new URL(req.url);
  const h = cors(env, req);
  if (req.method === 'OPTIONS') return new Response(null, { status: 204, headers: h });
  if (req.method === 'GET' && url.pathname === '/') return new Response('Kimiagar reminder bot is running.', { headers: h });
  if (req.method !== 'POST') return json({ ok: false }, 405, h);

  // Telegram → bot commands. Verified with the secret token set by /setup.
  if (url.pathname === '/telegram') {
    if (!sameSecret(req.headers.get('X-Telegram-Bot-Api-Secret-Token') ?? '', env.SYNC_SECRET)) return json({ ok: false }, 401, h);
    const update = (await req.json()) as { message?: { chat?: { id?: number }; text?: string } };
    const chat = String(update.message?.chat?.id ?? '');
    const text = (update.message?.text ?? '').trim();
    if (!chat) return json({ ok: true }, 200, h);
    if (text.startsWith('/start')) {
      await send(env, chat, `سلام! شناسهٔ گفتگوی شما:\n${chat}\n\nاین عدد را در کیمیاگر ← تنظیمات ← تلگرام، در «شناسهٔ گفتگو» وارد کنید.`);
    } else if (text.startsWith('/next')) {
      const owner = await env.KIMIAGAR.get('chat');
      if (owner === chat) {
        const s = await state(env);
        await send(env, chat, s ? nextWeekText(s.installments, tehranToday(Date.now())) : 'هنوز اطلاعاتی از کیمیاگر نرسیده.');
      }
    }
    return json({ ok: true }, 200, h);
  }

  // App → Worker. Everything below needs the shared secret.
  if (!authorized(req, env)) return json({ ok: false, error: 'رمز همگام‌سازی نادرست است.' }, 401, h);

  if (url.pathname === '/sync') {
    const body = (await req.json()) as SyncPayload;
    if (body?.v !== 1 || !Array.isArray(body.installments)) return json({ ok: false, error: 'bad payload' }, 400, h);
    const clean: SyncPayload = {
      v: 1, sentAt: Date.now(), lastImportAt: typeof body.lastImportAt === 'number' ? body.lastImportAt : null,
      appUrl: typeof body.appUrl === 'string' ? body.appUrl.slice(0, 200) : undefined,
      installments: body.installments.slice(0, 500).map((i) => ({
        id: String(i.id).slice(0, 80), loan: String(i.loan).slice(0, 80), number: Number(i.number) || 0, total: i.total == null ? null : Number(i.total),
        dueISO: String(i.dueISO).slice(0, 10), amount: Number(i.amount) || 0, autoDeductAfterDays: i.autoDeductAfterDays == null ? null : Number(i.autoDeductAfterDays),
        forName: i.forName ? String(i.forName).slice(0, 60) : undefined, received: !!i.received, paid: !!i.paid,
      })),
    };
    await env.KIMIAGAR.put('state', JSON.stringify(clean));
    if (body.chatId && /^-?\d{3,20}$/.test(String(body.chatId))) await env.KIMIAGAR.put('chat', String(body.chatId));
    return json({ ok: true, chatLinked: !!(await env.KIMIAGAR.get('chat')), count: clean.installments.length }, 200, h);
  }

  if (url.pathname === '/test') {
    const chat = await env.KIMIAGAR.get('chat');
    if (!chat) return json({ ok: false, error: 'شناسهٔ گفتگو ثبت نشده؛ اول در تلگرام /start بزنید و شناسه را در برنامه وارد کنید.' }, 400, h);
    const r = await send(env, chat, '✅ پیام آزمایشی کیمیاگر — یادآوری اقساط فعال است.');
    return json(r.ok ? { ok: true } : { ok: false, error: r.description }, r.ok ? 200 : 502, h);
  }

  if (url.pathname === '/setup') {
    const hook = await tg(env, 'setWebhook', { url: `${url.origin}/telegram`, secret_token: env.SYNC_SECRET, allowed_updates: ['message'] });
    await tg(env, 'setMyCommands', { commands: [{ command: 'next', description: 'اقساط ۷ روز آینده' }, { command: 'start', description: 'شناسهٔ گفتگو' }] });
    return json(hook.ok ? { ok: true } : { ok: false, error: hook.description }, hook.ok ? 200 : 502, h);
  }

  return json({ ok: false }, 404, h);
}

/** Cron: daily reminders at 09:00 Tehran; weekly upload reminder on Friday 18:00 Tehran. */
export async function handleScheduled(cron: string, env: Env, now = Date.now()): Promise<number> {
  const chat = await env.KIMIAGAR.get('chat');
  const s = await state(env);
  if (!chat || !s) return 0;
  const msgs = cron === WEEKLY_CRON
    ? [weeklyUploadReminder(s.lastImportAt, now, s.appUrl)].filter((m): m is string => !!m)
    : dailyMessages(s.installments, tehranToday(now));
  for (const m of msgs) await send(env, chat, m);
  return msgs.length;
}

export default {
  fetch: (req: Request, env: Env) => handleRequest(req, env),
  scheduled: (event: { cron: string }, env: Env, ctx: { waitUntil(p: Promise<unknown>): void }) => ctx.waitUntil(handleScheduled(event.cron, env)),
};
