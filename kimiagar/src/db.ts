import Dexie, { type Table } from 'dexie';
import type { CommitmentDef, Day, DimRating, Dimension, Experience, Settings, StarExercise } from './types';
import { DEFAULT_COMMITMENTS, DEFAULT_DIMENSIONS, DEFAULT_SETTINGS, emptyAction } from './defaults';
import { buildRules } from './lib/rules';
import { suggestDayNumber } from './lib/logic';
import type { ISODate } from './lib/dates';
import type { Category, CategoryRule, ColumnMapping, FinAccount, FinAsset, FinPrice, FinSettings, ImportBatch, Installment, Loan, NetWorthSnapshot, Transaction } from './finance/types';
import { DEFAULT_CATEGORIES, DEFAULT_PRICES, SEED_RULES } from './finance/types';

export const DEFAULT_FIN_SETTINGS: FinSettings = { id: 'main', ownerNames: [], lastImportAt: null, lastWeeklyReviewAt: null, updatedAt: 0 };

export class KimiagarDB extends Dexie {
  settings!: Table<Settings, string>;
  commitmentDefs!: Table<CommitmentDef, string>;
  days!: Table<Day, string>;
  starExercises!: Table<StarExercise, string>;
  experiences!: Table<Experience, string>;
  dimensions!: Table<Dimension, string>;
  dimRatings!: Table<DimRating, string>;
  /** Safety copy of all data taken right before an import (for "undo"). Not part of backups. */
  snapshots!: Table<{ id: string; at: number; data: Record<string, unknown[]> }, string>;
  // Personal finance module (v3)
  finAssets!: Table<FinAsset, string>;
  finPrices!: Table<FinPrice, string>;
  finLoans!: Table<Loan, string>;
  finInstallments!: Table<Installment, string>;
  finSnapshots!: Table<NetWorthSnapshot, string>;
  // v4: bank statements
  finAccounts!: Table<FinAccount, string>;
  finTransactions!: Table<Transaction, string>;
  finCategories!: Table<Category, string>;
  finRules!: Table<CategoryRule, string>;
  finImports!: Table<ImportBatch, string>;
  finMappings!: Table<ColumnMapping, string>;
  finSettings!: Table<FinSettings, string>;

  constructor(name = 'kimiagar') {
    super(name);
    this.version(1).stores({
      settings: 'id',
      commitmentDefs: 'id, order',
      days: 'date, dayNumber',
      starExercises: 'id, date, status',
      experiences: 'id, completedDate',
      dimensions: 'id, order',
      dimRatings: 'id, dimensionId, date',
    });
    // v2: adds the snapshots table. Existing data is untouched by the upgrade.
    this.version(2).stores({ snapshots: 'id' });
    // v3: personal finance tables. Existing data is untouched; the price table gets its default rows.
    this.version(3).stores({
      finAssets: 'id, group',
      finPrices: 'key',
      finLoans: 'id',
      finInstallments: 'id, loanId, dueISO',
      finSnapshots: 'id, monthJalali',
    }).upgrade((tx) => tx.table('finPrices').bulkPut(DEFAULT_PRICES));
    // v4: statement import (transactions, categories, rules). Default categories/rules/settings are added.
    this.version(4).stores({
      finAccounts: 'id',
      finTransactions: 'id, accountId, dateISO, categoryId, importBatchId',
      finCategories: 'id, order',
      finRules: 'id, source',
      finImports: 'id, importedAt',
      finMappings: 'id',
      finSettings: 'id',
    }).upgrade(async (tx) => {
      await tx.table('finCategories').bulkPut(DEFAULT_CATEGORIES);
      await tx.table('finRules').bulkPut(SEED_RULES);
      await tx.table('finSettings').put(DEFAULT_FIN_SETTINGS);
    });
    this.on('populate', (tx) => {
      tx.table('settings').add(DEFAULT_SETTINGS);
      tx.table('commitmentDefs').bulkAdd(DEFAULT_COMMITMENTS);
      tx.table('dimensions').bulkAdd(DEFAULT_DIMENSIONS);
      tx.table('finPrices').bulkAdd(DEFAULT_PRICES);
      tx.table('finCategories').bulkAdd(DEFAULT_CATEGORIES);
      tx.table('finRules').bulkAdd(SEED_RULES);
      tx.table('finSettings').add(DEFAULT_FIN_SETTINGS);
    });
  }
}

export const db = new KimiagarDB();

export const CORE_TABLES = ['settings', 'commitmentDefs', 'days', 'starExercises', 'experiences', 'dimensions', 'dimRatings'] as const;
export const FIN_TABLES = [
  'finAssets', 'finPrices', 'finLoans', 'finInstallments', 'finSnapshots',
  'finAccounts', 'finTransactions', 'finCategories', 'finRules', 'finImports', 'finMappings', 'finSettings',
] as const;
/** Everything that goes into a backup file. */
export const TABLES = [...CORE_TABLES, ...FIN_TABLES] as const;
/** Primary key of each finance table (for merging). */
export const FIN_KEYS: Record<(typeof FIN_TABLES)[number], string> = {
  finAssets: 'id', finPrices: 'key', finLoans: 'id', finInstallments: 'id', finSnapshots: 'id',
  finAccounts: 'id', finTransactions: 'id', finCategories: 'id', finRules: 'id', finImports: 'id', finMappings: 'id', finSettings: 'id',
};

export function uid(): string {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export async function getSettings(): Promise<Settings> {
  return (await db.settings.get('main')) ?? DEFAULT_SETTINGS;
}

/** A blank (unsaved) day with today's rule snapshot and the suggested page number. */
export async function blankDay(date: ISODate): Promise<Day> {
  const [settings, defs, allDays] = await Promise.all([getSettings(), db.commitmentDefs.toArray(), db.days.toArray()]);
  return {
    date,
    dayNumber: suggestDayNumber(allDays, date),
    intention: '',
    actions: [0, 1, 2, 3].map(emptyAction),
    commitments: {},
    rules: buildRules(settings.cardMax, defs),
    experienceText: '',
    mood: null,
    updatedAt: 0,
  };
}

export async function saveDay(day: Day): Promise<void> {
  await db.days.put({ ...day, updatedAt: Date.now() });
}

/** Ask the browser not to evict our data under storage pressure. */
export async function requestPersistence(): Promise<boolean> {
  try {
    if (navigator.storage?.persist) return await navigator.storage.persist();
  } catch { /* ignore */ }
  return false;
}
