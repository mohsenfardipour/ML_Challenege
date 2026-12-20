// Statement import (DB side): prepare a preview, commit it, learn rules, re-categorise.
import { db, DEFAULT_FIN_SETTINGS, uid } from '../db';
import { readCsv, readXlsx, type Cell } from './xlsx';
import {
  BANK_LABELS, categorize, extractHolder, headerSignature, latestBalance, normalizeText, parseMapped, parseStatement,
  toTransactions, type ParsedStatement,
} from './statements';
import type { CategoryRule, ColumnMapping, FinAccount, FinSettings, ImportBatch, Transaction } from './types';
import { todayISO } from '../lib/dates';

export async function readStatementFile(file: File): Promise<Cell[][]> {
  const name = file.name.toLowerCase();
  if (name.endsWith('.csv') || file.type === 'text/csv') return readCsv(await file.text());
  return readXlsx(new Uint8Array(await file.arrayBuffer())).rows;
}

export async function finSettings(): Promise<FinSettings> {
  return (await db.finSettings.get('main')) ?? DEFAULT_FIN_SETTINGS;
}

export interface PreparedImport {
  fileName: string;
  parsed: ParsedStatement;
  account: FinAccount;
  holder: string;
  all: Transaction[];
  fresh: Transaction[];       // not yet stored
  duplicates: number;
  batchId: string;
}

/** Find a saved mapping whose header row appears in the first rows. */
export async function findMapping(rows: Cell[][]): Promise<{ mapping: ColumnMapping; headerIndex: number } | null> {
  const maps = await db.finMappings.toArray();
  for (let i = 0; i < Math.min(rows.length, 40); i++) {
    const sig = headerSignature(rows[i]);
    const m = maps.find((x) => x.id === sig);
    if (m) return { mapping: m, headerIndex: i };
  }
  return null;
}

/** Parse + categorise + de-duplicate. Returns null when the format is unknown (→ column mapping screen). */
export async function prepareImport(rows: Cell[][], fileName: string, mapped?: { mapping: ColumnMapping; headerIndex: number }): Promise<PreparedImport | null> {
  const m = mapped ?? (await findMapping(rows));
  const parsed = parseStatement(rows) ?? (m ? parseMapped(rows, m.headerIndex, m.mapping) : null);
  if (!parsed) return null;
  if (!parsed.rows.length) throw new Error('هیچ تراکنشی در این فایل پیدا نشد.');

  const holder = extractHolder(rows);
  const settings = await finSettings();
  const owners = [...new Set([...settings.ownerNames, ...(holder ? [holder] : [])])];
  const ident = parsed.identifier || 'default';
  const id = `acc-${parsed.bank}-${ident}`;
  const account: FinAccount = (await db.finAccounts.get(id)) ?? {
    id, bank: parsed.bank, identifier: parsed.identifier,
    name: `${BANK_LABELS[parsed.bank] ?? parsed.bank}${parsed.identifier ? ` (…${parsed.identifier.slice(-4)})` : ''}`, updatedAt: Date.now(),
  };
  const rules = await db.finRules.toArray();
  const batchId = uid();
  const all = toTransactions(parsed, account.id, batchId, rules, owners, Date.now());
  // drop exact duplicates inside the same file, then those already stored
  const unique = [...new Map(all.map((t) => [t.id, t])).values()];
  const existing = new Set((await db.finTransactions.bulkGet(unique.map((t) => t.id))).filter(Boolean).map((t) => t!.id));
  const fresh = unique.filter((t) => !existing.has(t.id));
  return { fileName, parsed, account, holder, all, fresh, duplicates: all.length - fresh.length, batchId };
}

/** Save the previewed transactions, the import batch, the account, the owner name and the bank balance. */
export async function commitImport(p: PreparedImport, txs: Transaction[]): Promise<ImportBatch> {
  const now = Date.now();
  const dates = p.all.map((t) => t.dateISO).sort();
  const batch: ImportBatch = {
    id: p.batchId, fileName: p.fileName, bankFormat: p.parsed.format === 'mapped' ? `mapped:${p.parsed.bank}` : p.parsed.format,
    accountId: p.account.id, importedAt: now, rowCount: p.all.length, newCount: txs.length, duplicateCount: p.duplicates,
    fromISO: dates[0] ?? null, toISO: dates[dates.length - 1] ?? null,
  };
  await db.transaction('rw', [db.finTransactions, db.finImports, db.finAccounts, db.finSettings, db.finAssets], async () => {
    await db.finAccounts.put({ ...p.account, updatedAt: now });
    await db.finTransactions.bulkPut(txs);
    await db.finImports.put(batch);
    const s = (await db.finSettings.get('main')) ?? DEFAULT_FIN_SETTINGS;
    const owners = p.holder && !s.ownerNames.some((o) => normalizeText(o) === normalizeText(p.holder)) ? [...s.ownerNames, p.holder] : s.ownerNames;
    await db.finSettings.put({ ...s, ownerNames: owners, lastImportAt: now, updatedAt: now });

    // Bank balance asset: newest balance in the whole statement (also when all rows were duplicates).
    const lb = latestBalance(p.all);
    if (lb) {
      const label = BANK_LABELS[p.parsed.bank] ?? p.account.name;
      const assets = await db.finAssets.toArray();
      const linked = assets.find((a) => a.accountId === p.account.id)
        ?? assets.find((a) => a.group === 'cash' && (a.accountId === null || a.accountId === `acc-${p.parsed.bank}`) && a.location.includes(label.replace('بانک ', '')));
      const note = `مانده صورت‌حساب ${lb.dateJalali}`;
      if (linked) {
        // never move a newer balance back to an older statement's balance
        const prev = /(\d{4}\/\d{2}\/\d{2})/.exec(linked.note)?.[1];
        if (!prev || lb.dateJalali >= prev) {
          await db.finAssets.put({ ...linked, accountId: p.account.id, value: lb.balance, valueMode: 'manual', note, updatedAt: now });
        }
      } else {
        await db.finAssets.put({
          id: uid(), name: `موجودی ${p.account.name}`, group: 'cash', location: label, quantity: null, unit: '', valueMode: 'manual',
          value: lb.balance, priceKey: null, factor: 1, accountId: p.account.id, note, updatedAt: now,
        });
      }
    }
  });
  return batch;
}

export function defaultPattern(tx: Transaction): { pattern: string; field: CategoryRule['field'] } {
  if (tx.merchant) return { pattern: tx.merchant, field: 'merchant' };
  const text = normalizeText(tx.description).replace(/\d[\d\s-]*/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 40);
  return { pattern: text, field: 'description' };
}

/** Save a learned rule and re-categorise every stored transaction that was not categorised by hand. */
export async function learnRule(pattern: string, field: CategoryRule['field'], categoryId: string): Promise<number> {
  const p = pattern.trim();
  if (!p) return 0;
  const now = Date.now();
  const rule: CategoryRule = { id: uid(), pattern: p, field, categoryId, priority: 1000, source: 'learned', updatedAt: now };
  await db.finRules.put(rule);
  return recategorizeAll();
}

/** Apply the current rules to all transactions not categorised by hand. Returns how many changed. */
export async function recategorizeAll(): Promise<number> {
  const [rules, s, txs] = await Promise.all([db.finRules.toArray(), finSettings(), db.finTransactions.toArray()]);
  const changed: Transaction[] = [];
  for (const t of txs) {
    if (t.manuallyCategorized) continue;
    const c = categorize(t, rules, s.ownerNames);
    if (c.categoryId !== t.categoryId) changed.push({ ...t, ...c, updatedAt: Date.now() });
  }
  if (changed.length) await db.finTransactions.bulkPut(changed);
  return changed.length;
}

export async function setTxCategory(tx: Transaction, categoryId: string) {
  await db.finTransactions.put({ ...tx, categoryId, isTransferOwn: categoryId === 'own', manuallyCategorized: true, updatedAt: Date.now() });
}

export const daysSince = (t: number | null) => (t ? Math.floor((Date.parse(todayISO()) - Date.parse(new Date(t).toISOString().slice(0, 10))) / 86400000) : null);
