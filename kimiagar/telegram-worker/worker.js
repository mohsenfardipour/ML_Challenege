var __create = Object.create;
var __defProp = Object.defineProperty;
var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
var __getOwnPropNames = Object.getOwnPropertyNames;
var __getProtoOf = Object.getPrototypeOf;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __commonJS = (cb, mod) => function __require() {
  return mod || (0, cb[__getOwnPropNames(cb)[0]])((mod = { exports: {} }).exports, mod), mod.exports;
};
var __copyProps = (to, from, except, desc) => {
  if (from && typeof from === "object" || typeof from === "function") {
    for (let key of __getOwnPropNames(from))
      if (!__hasOwnProp.call(to, key) && key !== except)
        __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
  }
  return to;
};
var __toESM = (mod, isNodeMode, target) => (target = mod != null ? __create(__getProtoOf(mod)) : {}, __copyProps(
  // If the importer is in node compatibility mode or this is not an ESM
  // file that has been converted to a CommonJS file using a Babel-
  // compatible transform (i.e. "__esModule" has not been set), then set
  // "default" to the CommonJS "module.exports" for node compatibility.
  isNodeMode || !mod || !mod.__esModule ? __defProp(target, "default", { value: mod, enumerable: true }) : target,
  mod
));

// node_modules/jalaali-js/index.js
var require_jalaali_js = __commonJS({
  "node_modules/jalaali-js/index.js"(exports, module) {
    module.exports = {
      toJalaali: toJalaali2,
      toGregorian: toGregorian2,
      isValidJalaaliDate: isValidJalaaliDate2,
      isLeapJalaaliYear,
      jalaaliMonthLength: jalaaliMonthLength2,
      jalCal,
      j2d,
      d2j,
      g2d,
      d2g,
      jalaaliToDateObject,
      jalaaliWeek
    };
    var breaks = [
      -61,
      9,
      38,
      199,
      426,
      686,
      756,
      818,
      1111,
      1181,
      1210,
      1635,
      2060,
      2097,
      2192,
      2262,
      2324,
      2394,
      2456,
      3178
    ];
    function toJalaali2(gy, gm, gd) {
      if (Object.prototype.toString.call(gy) === "[object Date]") {
        gd = gy.getDate();
        gm = gy.getMonth() + 1;
        gy = gy.getFullYear();
      }
      return d2j(g2d(gy, gm, gd));
    }
    function toGregorian2(jy, jm, jd) {
      return d2g(j2d(jy, jm, jd));
    }
    function isValidJalaaliDate2(jy, jm, jd) {
      return jy >= -61 && jy <= 3177 && jm >= 1 && jm <= 12 && jd >= 1 && jd <= jalaaliMonthLength2(jy, jm);
    }
    function isLeapJalaaliYear(jy) {
      return jalCalLeap(jy) === 0;
    }
    function jalaaliMonthLength2(jy, jm) {
      if (jm <= 6) return 31;
      if (jm <= 11) return 30;
      if (isLeapJalaaliYear(jy)) return 30;
      return 29;
    }
    function jalCalLeap(jy) {
      var bl = breaks.length, jp = breaks[0], jm, jump, leap, n, i;
      if (jy < jp || jy >= breaks[bl - 1])
        throw new Error("Invalid Jalaali year " + jy);
      for (i = 1; i < bl; i += 1) {
        jm = breaks[i];
        jump = jm - jp;
        if (jy < jm)
          break;
        jp = jm;
      }
      n = jy - jp;
      if (jump - n < 6)
        n = n - jump + div(jump + 4, 33) * 33;
      leap = mod(mod(n + 1, 33) - 1, 4);
      if (leap === -1) {
        leap = 4;
      }
      return leap;
    }
    function jalCal(jy, withoutLeap) {
      var bl = breaks.length, gy = jy + 621, leapJ = -14, jp = breaks[0], jm, jump, leap, leapG, march, n, i;
      if (jy < jp || jy >= breaks[bl - 1])
        throw new Error("Invalid Jalaali year " + jy);
      for (i = 1; i < bl; i += 1) {
        jm = breaks[i];
        jump = jm - jp;
        if (jy < jm)
          break;
        leapJ = leapJ + div(jump, 33) * 8 + div(mod(jump, 33), 4);
        jp = jm;
      }
      n = jy - jp;
      leapJ = leapJ + div(n, 33) * 8 + div(mod(n, 33) + 3, 4);
      if (mod(jump, 33) === 4 && jump - n === 4)
        leapJ += 1;
      leapG = div(gy, 4) - div((div(gy, 100) + 1) * 3, 4) - 150;
      march = 20 + leapJ - leapG;
      if (withoutLeap) return { gy, march };
      if (jump - n < 6)
        n = n - jump + div(jump + 4, 33) * 33;
      leap = mod(mod(n + 1, 33) - 1, 4);
      if (leap === -1) {
        leap = 4;
      }
      return {
        leap,
        gy,
        march
      };
    }
    function j2d(jy, jm, jd) {
      var r = jalCal(jy, true);
      return g2d(r.gy, 3, r.march) + (jm - 1) * 31 - div(jm, 7) * (jm - 7) + jd - 1;
    }
    function d2j(jdn) {
      var gy = d2g(jdn).gy, jy = gy - 621, r = jalCal(jy, false), jdn1f = g2d(gy, 3, r.march), jd, jm, k;
      k = jdn - jdn1f;
      if (k >= 0) {
        if (k <= 185) {
          jm = 1 + div(k, 31);
          jd = mod(k, 31) + 1;
          return {
            jy,
            jm,
            jd
          };
        } else {
          k -= 186;
        }
      } else {
        jy -= 1;
        k += 179;
        if (r.leap === 1)
          k += 1;
      }
      jm = 7 + div(k, 30);
      jd = mod(k, 30) + 1;
      return {
        jy,
        jm,
        jd
      };
    }
    function g2d(gy, gm, gd) {
      var d = div((gy + div(gm - 8, 6) + 100100) * 1461, 4) + div(153 * mod(gm + 9, 12) + 2, 5) + gd - 34840408;
      d = d - div(div(gy + 100100 + div(gm - 8, 6), 100) * 3, 4) + 752;
      return d;
    }
    function d2g(jdn) {
      var j, i, gd, gm, gy;
      j = 4 * jdn + 139361631;
      j = j + div(div(4 * jdn + 183187720, 146097) * 3, 4) * 4 - 3908;
      i = div(mod(j, 1461), 4) * 5 + 308;
      gd = div(mod(i, 153), 5) + 1;
      gm = mod(div(i, 153), 12) + 1;
      gy = div(j, 1461) - 100100 + div(8 - gm, 6);
      return {
        gy,
        gm,
        gd
      };
    }
    function jalaaliWeek(jy, jm, jd) {
      var dayOfWeek = jalaaliToDateObject(jy, jm, jd).getDay();
      var startDayDifference = dayOfWeek == 6 ? 0 : -(dayOfWeek + 1);
      var endDayDifference = 6 + startDayDifference;
      return {
        saturday: d2j(j2d(jy, jm, jd + startDayDifference)),
        friday: d2j(j2d(jy, jm, jd + endDayDifference))
      };
    }
    function jalaaliToDateObject(jy, jm, jd, h, m, s, ms) {
      var gregorianCalenderDate = toGregorian2(jy, jm, jd);
      return new Date(
        gregorianCalenderDate.gy,
        gregorianCalenderDate.gm - 1,
        gregorianCalenderDate.gd,
        h || 0,
        m || 0,
        s || 0,
        ms || 0
      );
    }
    function div(a, b) {
      return ~~(a / b);
    }
    function mod(a, b) {
      return a - ~~(a / b) * b;
    }
  }
});

// src/lib/dates.ts
var import_jalaali_js = __toESM(require_jalaali_js(), 1);
function isoToJalali(iso) {
  const [y, m, d] = iso.split("-").map(Number);
  return (0, import_jalaali_js.toJalaali)(y, m, d);
}

// src/lib/format.ts
var mode = "fa";
var FA = "\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9";
function num(v) {
  if (v === null || v === void 0) return "";
  const s = String(v);
  return mode === "fa" ? s.replace(/[0-9]/g, (d) => FA[+d]) : s;
}
function fmtJalali(iso) {
  const { jy, jm, jd } = isoToJalali(iso);
  return num(`${jy}/${String(jm).padStart(2, "0")}/${String(jd).padStart(2, "0")}`);
}

// src/finance/money.ts
function toman(v) {
  if (v === null || v === void 0 || !Number.isFinite(v)) return "\u2014";
  const n = Math.round(v);
  const s = Math.abs(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  const out = num((n < 0 ? "-" : "") + s);
  return out.replace(/,/g, "\u066C");
}

// src/telegram/reminders.ts
var DAY = 864e5;
var daysBetween = (fromISO, toISO) => Math.round((Date.parse(toISO) - Date.parse(fromISO)) / DAY);
function tehranToday(now) {
  return new Date(now + 3.5 * 3600 * 1e3).toISOString().slice(0, 10);
}
function header(i) {
  return `${i.loan} \u2014 \u0642\u0633\u0637 ${num(i.number)}${i.total ? ` \u0627\u0632 ${num(i.total)}` : ""}`;
}
var when = (d) => d === 0 ? "\u0627\u0645\u0631\u0648\u0632" : d === 1 ? "\u0641\u0631\u062F\u0627" : d > 0 ? `${num(d)} \u0631\u0648\u0632 \u062F\u06CC\u06AF\u0631` : `${num(-d)} \u0631\u0648\u0632 \u06AF\u0630\u0634\u062A\u0647`;
function dailyMessages(installments, today) {
  const out = [];
  for (const i of [...installments].sort((a, b) => a.dueISO.localeCompare(b.dueISO))) {
    const d = daysBetween(today, i.dueISO);
    const auto = i.autoDeductAfterDays;
    const autoLine = auto != null ? `
\u26A0\uFE0F ${num(auto)} \u0631\u0648\u0632 \u0628\u0639\u062F \u0627\u0632 \u0633\u0631\u0631\u0633\u06CC\u062F\u060C \u062E\u0648\u062F\u06A9\u0627\u0631 \u0627\u0632 \u062F\u0627\u0631\u0627\u06CC\u06CC \u06A9\u0633\u0631 \u0645\u06CC\u200C\u0634\u0648\u062F.` : "";
    if (i.paid) {
    } else if (d === 3 || d === 1 || d === 0) {
      out.push(`\u23F0 \u06CC\u0627\u062F\u0622\u0648\u0631\u06CC \u0642\u0633\u0637
${header(i)}
\u0645\u0628\u0644\u063A: ${toman(i.amount)} \u062A\u0648\u0645\u0627\u0646
\u0633\u0631\u0631\u0633\u06CC\u062F: ${fmtJalali(i.dueISO)} (${when(d)})${autoLine}`);
    } else if (d < 0 && auto != null && -d <= auto) {
      const left = auto + d;
      out.push(`\u{1F6A8} \u0641\u0648\u0631\u06CC \u2014 \u0642\u0633\u0637 \u067E\u0631\u062F\u0627\u062E\u062A \u0646\u0634\u062F\u0647
${header(i)}
\u0645\u0628\u0644\u063A: ${toman(i.amount)} \u062A\u0648\u0645\u0627\u0646 \xB7 \u0633\u0631\u0631\u0633\u06CC\u062F ${fmtJalali(i.dueISO)} (${when(d)})
${left === 0 ? "\u0627\u0645\u0631\u0648\u0632" : left === 1 ? "\u0641\u0631\u062F\u0627" : `${num(left)} \u0631\u0648\u0632 \u062F\u06CC\u06AF\u0631`} \u0645\u0628\u0644\u063A \u0627\u0632 \u062F\u0627\u0631\u0627\u06CC\u06CC \u06A9\u0633\u0631 \u0645\u06CC\u200C\u0634\u0648\u062F.`);
    } else if (d < 0 && auto == null) {
      out.push(`\u2757 \u0642\u0633\u0637 \u0645\u0639\u0648\u0642
${header(i)}
\u0645\u0628\u0644\u063A: ${toman(i.amount)} \u062A\u0648\u0645\u0627\u0646 \xB7 \u0633\u0631\u0631\u0633\u06CC\u062F ${fmtJalali(i.dueISO)} (${when(d)})`);
    }
    if (i.forName && !i.received && d <= 0 && (d === 0 || -d % 7 === 0)) {
      out.push(`\u{1F464} \u067E\u06CC\u06AF\u06CC\u0631\u06CC \u0637\u0644\u0628
${i.forName} \u0642\u0633\u0637 ${num(i.number)} \xAB${i.loan}\xBB (${toman(i.amount)} \u062A\u0648\u0645\u0627\u0646) \u0631\u0627 \u0647\u0646\u0648\u0632 \u0646\u062F\u0627\u062F\u0647.`);
    }
  }
  return out;
}
function weeklyUploadReminder(lastImportAt, now, appUrl) {
  const days = lastImportAt ? Math.floor((now - lastImportAt) / DAY) : null;
  if (days !== null && days <= 7) return null;
  return `\u{1F5D3}\uFE0F \u0645\u0631\u0648\u0631 \u0645\u0627\u0644\u06CC \u0647\u0641\u062A\u06AF\u06CC (\u06F1\u06F0 \u062F\u0642\u06CC\u0642\u0647)
${days === null ? "\u0647\u0646\u0648\u0632 \u0635\u0648\u0631\u062A\u200C\u062D\u0633\u0627\u0628\u06CC \u0622\u067E\u0644\u0648\u062F \u0646\u0634\u062F\u0647." : `${num(days)} \u0631\u0648\u0632 \u0627\u0632 \u0622\u062E\u0631\u06CC\u0646 \u0622\u067E\u0644\u0648\u062F \u0635\u0648\u0631\u062A\u200C\u062D\u0633\u0627\u0628 \u06AF\u0630\u0634\u062A\u0647.`}
\u0635\u0648\u0631\u062A\u200C\u062D\u0633\u0627\u0628 \u0633\u0627\u0645\u0627\u0646 \u0648 \u0631\u0633\u0627\u0644\u062A \u0631\u0627 \u0628\u06AF\u06CC\u0631\u06CC\u062F \u0648 \u062F\u0631 \u06A9\u06CC\u0645\u06CC\u0627\u06AF\u0631 \u0622\u067E\u0644\u0648\u062F \u06A9\u0646\u06CC\u062F.${appUrl ? `
${appUrl}` : ""}`;
}
function nextWeekText(installments, today) {
  const list = installments.filter((i) => !i.paid && daysBetween(today, i.dueISO) <= 7).sort((a, b) => a.dueISO.localeCompare(b.dueISO));
  if (!list.length) return "\u2705 \u062F\u0631 \u06F7 \u0631\u0648\u0632 \u0622\u06CC\u0646\u062F\u0647 \u0642\u0633\u0637\u06CC \u0646\u062F\u0627\u0631\u06CC\u062F.";
  const total = list.reduce((s, i) => s + i.amount, 0);
  return `\u{1F4CB} \u0627\u0642\u0633\u0627\u0637 \u06F7 \u0631\u0648\u0632 \u0622\u06CC\u0646\u062F\u0647
${list.map((i) => `\u2022 ${header(i)}: ${toman(i.amount)} \u2014 ${fmtJalali(i.dueISO)} (${when(daysBetween(today, i.dueISO))})`).join("\n")}
\u062C\u0645\u0639: ${toman(total)} \u062A\u0648\u0645\u0627\u0646`;
}

// src/telegram/worker.ts
var DEFAULT_ORIGIN = "https://mohsenfardipour.github.io";
var WEEKLY_CRON = "30 14 * * 5";
function cors(env, req) {
  const origin = req.headers.get("Origin") ?? "";
  const allowed = (env.ALLOWED_ORIGIN ?? DEFAULT_ORIGIN).split(",").map((s) => s.trim());
  return {
    "Access-Control-Allow-Origin": allowed.includes(origin) ? origin : allowed[0],
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Authorization, Content-Type",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin"
  };
}
var json = (body, status, headers) => new Response(JSON.stringify(body), { status, headers: { ...headers, "Content-Type": "application/json; charset=utf-8" } });
function sameSecret(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  let r = 0;
  for (let i = 0; i < a.length; i++) r |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return r === 0;
}
var authorized = (req, env) => sameSecret((req.headers.get("Authorization") ?? "").replace(/^Bearer\s+/i, ""), env.SYNC_SECRET);
async function tg(env, method, body) {
  const r = await fetch(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/${method}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  return r.json();
}
var send = (env, chatId, text) => tg(env, "sendMessage", { chat_id: chatId, text, disable_web_page_preview: true });
async function state(env) {
  const s = await env.KIMIAGAR.get("state");
  return s ? JSON.parse(s) : null;
}
async function handleRequest(req, env) {
  const url = new URL(req.url);
  const h = cors(env, req);
  if (req.method === "OPTIONS") return new Response(null, { status: 204, headers: h });
  if (req.method === "GET" && url.pathname === "/") return new Response("Kimiagar reminder bot is running.", { headers: h });
  if (req.method !== "POST") return json({ ok: false }, 405, h);
  if (url.pathname === "/telegram") {
    if (!sameSecret(req.headers.get("X-Telegram-Bot-Api-Secret-Token") ?? "", env.SYNC_SECRET)) return json({ ok: false }, 401, h);
    const update = await req.json();
    const chat = String(update.message?.chat?.id ?? "");
    const text = (update.message?.text ?? "").trim();
    if (!chat) return json({ ok: true }, 200, h);
    if (text.startsWith("/start")) {
      await send(env, chat, `\u0633\u0644\u0627\u0645! \u0634\u0646\u0627\u0633\u0647\u0654 \u06AF\u0641\u062A\u06AF\u0648\u06CC \u0634\u0645\u0627:
${chat}

\u0627\u06CC\u0646 \u0639\u062F\u062F \u0631\u0627 \u062F\u0631 \u06A9\u06CC\u0645\u06CC\u0627\u06AF\u0631 \u2190 \u062A\u0646\u0638\u06CC\u0645\u0627\u062A \u2190 \u062A\u0644\u06AF\u0631\u0627\u0645\u060C \u062F\u0631 \xAB\u0634\u0646\u0627\u0633\u0647\u0654 \u06AF\u0641\u062A\u06AF\u0648\xBB \u0648\u0627\u0631\u062F \u06A9\u0646\u06CC\u062F.`);
    } else if (text.startsWith("/next")) {
      const owner = await env.KIMIAGAR.get("chat");
      if (owner === chat) {
        const s = await state(env);
        await send(env, chat, s ? nextWeekText(s.installments, tehranToday(Date.now())) : "\u0647\u0646\u0648\u0632 \u0627\u0637\u0644\u0627\u0639\u0627\u062A\u06CC \u0627\u0632 \u06A9\u06CC\u0645\u06CC\u0627\u06AF\u0631 \u0646\u0631\u0633\u06CC\u062F\u0647.");
      }
    }
    return json({ ok: true }, 200, h);
  }
  if (!authorized(req, env)) return json({ ok: false, error: "\u0631\u0645\u0632 \u0647\u0645\u06AF\u0627\u0645\u200C\u0633\u0627\u0632\u06CC \u0646\u0627\u062F\u0631\u0633\u062A \u0627\u0633\u062A." }, 401, h);
  if (url.pathname === "/sync") {
    const body = await req.json();
    if (body?.v !== 1 || !Array.isArray(body.installments)) return json({ ok: false, error: "bad payload" }, 400, h);
    const clean = {
      v: 1,
      sentAt: Date.now(),
      lastImportAt: typeof body.lastImportAt === "number" ? body.lastImportAt : null,
      appUrl: typeof body.appUrl === "string" ? body.appUrl.slice(0, 200) : void 0,
      installments: body.installments.slice(0, 500).map((i) => ({
        id: String(i.id).slice(0, 80),
        loan: String(i.loan).slice(0, 80),
        number: Number(i.number) || 0,
        total: i.total == null ? null : Number(i.total),
        dueISO: String(i.dueISO).slice(0, 10),
        amount: Number(i.amount) || 0,
        autoDeductAfterDays: i.autoDeductAfterDays == null ? null : Number(i.autoDeductAfterDays),
        forName: i.forName ? String(i.forName).slice(0, 60) : void 0,
        received: !!i.received,
        paid: !!i.paid
      }))
    };
    await env.KIMIAGAR.put("state", JSON.stringify(clean));
    if (body.chatId && /^-?\d{3,20}$/.test(String(body.chatId))) await env.KIMIAGAR.put("chat", String(body.chatId));
    return json({ ok: true, chatLinked: !!await env.KIMIAGAR.get("chat"), count: clean.installments.length }, 200, h);
  }
  if (url.pathname === "/test") {
    const chat = await env.KIMIAGAR.get("chat");
    if (!chat) return json({ ok: false, error: "\u0634\u0646\u0627\u0633\u0647\u0654 \u06AF\u0641\u062A\u06AF\u0648 \u062B\u0628\u062A \u0646\u0634\u062F\u0647\u061B \u0627\u0648\u0644 \u062F\u0631 \u062A\u0644\u06AF\u0631\u0627\u0645 /start \u0628\u0632\u0646\u06CC\u062F \u0648 \u0634\u0646\u0627\u0633\u0647 \u0631\u0627 \u062F\u0631 \u0628\u0631\u0646\u0627\u0645\u0647 \u0648\u0627\u0631\u062F \u06A9\u0646\u06CC\u062F." }, 400, h);
    const r = await send(env, chat, "\u2705 \u067E\u06CC\u0627\u0645 \u0622\u0632\u0645\u0627\u06CC\u0634\u06CC \u06A9\u06CC\u0645\u06CC\u0627\u06AF\u0631 \u2014 \u06CC\u0627\u062F\u0622\u0648\u0631\u06CC \u0627\u0642\u0633\u0627\u0637 \u0641\u0639\u0627\u0644 \u0627\u0633\u062A.");
    return json(r.ok ? { ok: true } : { ok: false, error: r.description }, r.ok ? 200 : 502, h);
  }
  if (url.pathname === "/setup") {
    const hook = await tg(env, "setWebhook", { url: `${url.origin}/telegram`, secret_token: env.SYNC_SECRET, allowed_updates: ["message"] });
    await tg(env, "setMyCommands", { commands: [{ command: "next", description: "\u0627\u0642\u0633\u0627\u0637 \u06F7 \u0631\u0648\u0632 \u0622\u06CC\u0646\u062F\u0647" }, { command: "start", description: "\u0634\u0646\u0627\u0633\u0647\u0654 \u06AF\u0641\u062A\u06AF\u0648" }] });
    return json(hook.ok ? { ok: true } : { ok: false, error: hook.description }, hook.ok ? 200 : 502, h);
  }
  return json({ ok: false }, 404, h);
}
async function handleScheduled(cron, env, now = Date.now()) {
  const chat = await env.KIMIAGAR.get("chat");
  const s = await state(env);
  if (!chat || !s) return 0;
  const msgs = cron === WEEKLY_CRON ? [weeklyUploadReminder(s.lastImportAt, now, s.appUrl)].filter((m) => !!m) : dailyMessages(s.installments, tehranToday(now));
  for (const m of msgs) await send(env, chat, m);
  return msgs.length;
}
var worker_default = {
  fetch: (req, env) => handleRequest(req, env),
  scheduled: (event, env, ctx) => ctx.waitUntil(handleScheduled(event.cron, env))
};
export {
  worker_default as default,
  handleRequest,
  handleScheduled,
  tg
};
