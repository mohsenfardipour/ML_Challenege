import 'fake-indexeddb/auto';
import { beforeEach, describe, expect, it } from 'vitest';
import { db, blankDay } from '../db';
import { exportAll, importBackup, lastImportAt, undoLastImport, type BackupFile } from './backup';
import { mergeData } from './merge';
import { DEFAULT_SETTINGS } from '../defaults';
import type { Day } from '../types';

async function day(date: string, intention: string, updatedAt: number, score: number | null = null): Promise<Day> {
  const d = await blankDay(date);
  d.intention = intention;
  d.updatedAt = updatedAt;
  d.actions[0] = { ...d.actions[0], score };
  return d;
}

/** The reported bug: Android backup imported into the PWA wiped the PWA's settings and tomorrow's plan. */
describe('import from another device (merge)', () => {
  let androidBackup: BackupFile;

  beforeEach(async () => {
    await db.delete();
    await db.open();
    // --- what the Android phone had: two finished days, default settings, a different day-2 version
    const androidData = {
      settings: [{ ...DEFAULT_SETTINGS, name: '' }],
      commitmentDefs: await db.commitmentDefs.toArray(),
      days: [await day('2026-12-03', 'اندروید ۱', 1000, 10), await day('2026-12-04', 'اندروید ۲ (قدیمی‌تر)', 2000, 7)],
      starExercises: [{ id: 's-android', date: '2026-12-03', answers: {}, current: 7, status: 'done' as const, createdAt: 1, doneAt: 2 }],
      experiences: [], dimensions: await db.dimensions.toArray(), dimRatings: [],
    };
    androidBackup = { app: 'kimiagar', schema: 1, exportedAt: new Date().toISOString(), data: androidData as any };

    // --- what the PWA had: customised settings last night, a newer edit of day 2, and tomorrow's plan
    await db.settings.put({ ...DEFAULT_SETTINGS, name: 'تنظیم من', cardMax: [10, 10, 8, 6], walkBlank: 'شکرگزاری', courseStart: '2026-11-20' });
    await db.commitmentDefs.update('c06', { yesPts: 7 });
    await db.days.bulkPut([await day('2026-12-04', 'PWA روز ۲ (جدیدتر)', 5000, 9), await day('2026-12-06', 'برنامهٔ فردا', 6000)]);
  });

  it('keeps this device\'s settings, customised commitments and tomorrow\'s plan; adds the other device\'s days', async () => {
    const stats = await importBackup(androidBackup, 'merge');
    const s = await db.settings.get('main');
    expect(s?.name).toBe('تنظیم من');
    expect(s?.cardMax).toEqual([10, 10, 8, 6]);
    expect(s?.walkBlank).toBe('شکرگزاری');
    expect(s?.courseStart).toBe('2026-11-20');
    expect((await db.commitmentDefs.get('c06'))?.yesPts).toBe(7);

    expect((await db.days.get('2026-12-06'))?.intention).toBe('برنامهٔ فردا');      // tomorrow's plan survives
    expect((await db.days.get('2026-12-04'))?.intention).toBe('PWA روز ۲ (جدیدتر)'); // newer edit wins
    expect((await db.days.get('2026-12-03'))?.intention).toBe('اندروید ۱');          // missing day added
    expect(await db.starExercises.get('s-android')).toBeTruthy();
    expect(stats).toEqual({ daysAdded: 1, daysUpdated: 0, daysKept: 1, othersAdded: 1 });
  });

  it('takes the file\'s version of a day when it was edited more recently', async () => {
    androidBackup.data.days![1] = { ...(androidBackup.data.days![1] as Day), intention: 'اندروید جدیدتر', updatedAt: 9000 };
    const stats = await importBackup(androidBackup, 'merge');
    expect((await db.days.get('2026-12-04'))?.intention).toBe('اندروید جدیدتر');
    expect(stats?.daysUpdated).toBe(1);
  });

  it('undo puts back exactly what was there before the import', async () => {
    const before = await exportAll();
    await importBackup(androidBackup, 'replace'); // even the destructive mode can be undone
    expect((await db.settings.get('main'))?.name).toBe('');
    expect(await lastImportAt()).not.toBeNull();
    expect(await undoLastImport()).toBe(true);
    const after = await exportAll();
    expect(after.data).toEqual(before.data);
    expect(await lastImportAt()).toBeNull();
  });

  it('replace mode still makes an exact copy of the file (when chosen explicitly)', async () => {
    await importBackup(androidBackup, 'replace');
    expect(await db.days.count()).toBe(2);
    expect(await db.days.get('2026-12-06')).toBeUndefined();
  });

  it('importing the same file twice changes nothing the second time', async () => {
    await importBackup(androidBackup, 'merge');
    const once = await exportAll();
    await importBackup(androidBackup, 'merge');
    expect((await exportAll()).data).toEqual(once.data);
  });
});

describe('mergeData rules', () => {
  const base = { settings: [], commitmentDefs: [], days: [], starExercises: [], experiences: [], dimensions: [], dimRatings: [] };
  it('a finished star exercise beats a draft; a completed experience beats an open one', () => {
    const star = (status: 'draft' | 'done', current: number) => ({ id: 's', date: '2026-12-01', answers: {}, current, status, createdAt: 0, doneAt: null });
    const exp = (completed: boolean) => ({ id: 'e', intent: 'x', why: '', targetDate: null, completed, completedDate: completed ? '2026-12-01' : null, learned: '', rating: null, createdAt: 0 });
    const m = mergeData({ ...base, starExercises: [star('draft', 3)], experiences: [exp(false)] } as any, { ...base, starExercises: [star('done', 7)], experiences: [exp(true)] } as any);
    expect(m.data.starExercises[0].status).toBe('done');
    expect(m.data.experiences[0].completed).toBe(true);
  });
});

describe('database upgrade v1 -> latest (installed PWA after an update)', () => {
  it('keeps all existing data', async () => {
    const { default: Dexie } = await import('dexie');
    const { KimiagarDB } = await import('../db');
    const old = new Dexie('upgrade-test');
    old.version(1).stores({
      settings: 'id', commitmentDefs: 'id, order', days: 'date, dayNumber', starExercises: 'id, date, status',
      experiences: 'id, completedDate', dimensions: 'id, order', dimRatings: 'id, dimensionId, date',
    });
    await old.open();
    await old.table('settings').put({ ...DEFAULT_SETTINGS, name: 'قبل از ارتقا' });
    await old.table('days').put({ date: '2026-12-05', intention: 'روز قبلی', actions: [], commitments: {}, rules: { cardMax: [], defs: [] } });
    old.close();

    const upgraded = new KimiagarDB('upgrade-test');
    await upgraded.open();
    expect(upgraded.verno).toBe(4);
    expect(await upgraded.finCategories.count()).toBeGreaterThan(10);      // v4: default categories
    expect(await upgraded.finRules.where('source').equals('seed').count()).toBeGreaterThan(5);
    expect((await upgraded.finPrices.toArray()).length).toBeGreaterThan(0); // finance price table added
    expect((await upgraded.settings.get('main'))?.name).toBe('قبل از ارتقا');
    expect((await upgraded.days.get('2026-12-05'))?.intention).toBe('روز قبلی');
    expect(await upgraded.snapshots.count()).toBe(0);
    upgraded.close();
  });
});
