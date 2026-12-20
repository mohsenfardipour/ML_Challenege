import 'fake-indexeddb/auto';
import { beforeEach, describe, expect, it } from 'vitest';
import { db, blankDay } from '../db';
import { exportAll, importBackup, undoLastImport, type BackupFile } from '../lib/backup';
import type { FinAsset, Loan } from './types';

const asset = (id: string, value: number, updatedAt = 1): FinAsset => ({
  id, name: id, group: 'cash', location: '', quantity: null, unit: '', valueMode: 'manual', value, priceKey: null, factor: 1,
  accountId: null, note: '', updatedAt,
});
const loan = (id: string, remaining: number, updatedAt = 1): Loan => ({
  id, name: id, lender: '', kind: 'bank', principal: null, remaining, installmentAmount: null, paidCount: 0, totalCount: null,
  finalDueISO: null, autoDeductAfterDays: null, collateralNote: '', collateralAssetId: null, note: '', updatedAt,
});
const file = (data: BackupFile['data']): BackupFile => ({ app: 'kimiagar', schema: 1, exportedAt: new Date().toISOString(), data });

describe('finance data in backups', () => {
  beforeEach(async () => { await db.delete(); await db.open(); });

  it('a fresh database has the shared price table', async () => {
    expect((await db.finPrices.toArray()).map((p) => p.key)).toEqual(expect.arrayContaining(['gold24', 'EUR']));
  });

  it('backups include finance tables', async () => {
    await db.finAssets.put(asset('a', 5));
    const b = await exportAll();
    expect(b.data.finAssets).toHaveLength(1);
    expect(b.data.finLoans).toEqual([]);
  });

  it('a finance-only file (private seed) is merged without touching the journal', async () => {
    const d = await blankDay('2026-12-19'); d.intention = 'روز من'; await db.days.put(d);
    await db.settings.update('main', { name: 'من' });
    await importBackup(file({ finAssets: [asset('a', 5)], finLoans: [loan('L', 7)] }), 'merge');
    expect((await db.days.get('2026-12-19'))?.intention).toBe('روز من');
    expect((await db.settings.get('main'))?.name).toBe('من');
    expect(await db.finAssets.count()).toBe(1);
    expect(await db.finLoans.count()).toBe(1);
  });

  it('a file WITHOUT finance (Android app / older backup) never erases finance data — not even in replace mode', async () => {
    await db.finAssets.put(asset('a', 5));
    const old = await exportAll();
    const { finAssets, finPrices, finLoans, finInstallments, finSnapshots, ...coreOnly } = old.data; // eslint-disable-line @typescript-eslint/no-unused-vars
    await importBackup(file(coreOnly), 'merge');
    expect(await db.finAssets.count()).toBe(1);
    await importBackup(file(coreOnly), 'replace');
    expect(await db.finAssets.count()).toBe(1);
  });

  it('merge: newer edit of the same asset wins; new ones are added', async () => {
    await db.finAssets.bulkPut([asset('a', 5, 10), asset('b', 1, 10)]);
    const stats = await importBackup(file({ finAssets: [asset('a', 99, 20), asset('b', 2, 5), asset('c', 3, 1)] }), 'merge');
    expect((await db.finAssets.get('a'))?.value).toBe(99); // file newer
    expect((await db.finAssets.get('b'))?.value).toBe(1);  // device newer
    expect(await db.finAssets.get('c')).toBeTruthy();
    expect(stats?.othersAdded).toBe(1);
  });

  it('undo restores finance data too', async () => {
    await db.finAssets.put(asset('a', 5));
    await importBackup(file({ finAssets: [asset('z', 1)] }), 'replace');
    expect(await db.finAssets.get('a')).toBeUndefined();
    await undoLastImport();
    expect((await db.finAssets.get('a'))?.value).toBe(5);
    expect(await db.finAssets.get('z')).toBeUndefined();
  });
});
