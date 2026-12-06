import { db, TABLES } from '../db';
import { mergeData, type AppData, type MergeStats } from './merge';

export const BACKUP_SCHEMA = 1;

export interface BackupFile {
  app: 'kimiagar';
  schema: number;
  exportedAt: string;
  data: Record<(typeof TABLES)[number], unknown[]>;
}

export async function exportAll(): Promise<BackupFile> {
  const data = {} as BackupFile['data'];
  for (const t of TABLES) data[t] = await db.table(t).toArray();
  return { app: 'kimiagar', schema: BACKUP_SCHEMA, exportedAt: new Date().toISOString(), data };
}

/** Validate a parsed backup; returns record counts or throws a Persian error message. */
export function validateBackup(obj: unknown): Record<string, number> {
  const b = obj as BackupFile;
  if (!b || b.app !== 'kimiagar' || typeof b.data !== 'object') throw new Error('این فایل پشتیبان کیمیاگر نیست.');
  if (b.schema > BACKUP_SCHEMA) throw new Error('این پشتیبان با نسخهٔ جدیدتری از برنامه ساخته شده است.');
  const counts: Record<string, number> = {};
  for (const t of TABLES) {
    const rows = b.data[t];
    if (!Array.isArray(rows)) throw new Error(`بخش «${t}» در فایل پشتیبان نیست یا خراب است.`);
    counts[t] = rows.length;
  }
  for (const d of b.data.days as any[]) {
    if (typeof d?.date !== 'string' || !Array.isArray(d.actions) || !d.rules) throw new Error('یکی از روزها در فایل پشتیبان خراب است.');
  }
  return counts;
}

async function readAll(): Promise<AppData> {
  const data = {} as Record<string, unknown[]>;
  for (const t of TABLES) data[t] = await db.table(t).toArray();
  return data as unknown as AppData;
}

async function writeAll(data: Record<string, unknown[]>) {
  for (const t of TABLES) {
    await db.table(t).clear();
    await db.table(t).bulkPut((data[t] ?? []) as any[]);
  }
}

export type ImportMode = 'merge' | 'replace';

/**
 * Import a backup. 'merge' (default) keeps everything on this device and adds/updates from the file
 * (newest version of each day wins; this device's settings are kept). 'replace' makes this device an exact
 * copy of the file. Either way a snapshot of the current data is saved first, so the import can be undone.
 * All in one transaction: it either fully succeeds or changes nothing.
 */
export async function importBackup(b: BackupFile, mode: ImportMode = 'merge'): Promise<MergeStats | null> {
  validateBackup(b);
  let stats: MergeStats | null = null;
  await db.transaction('rw', [...TABLES.map((t) => db.table(t)), db.snapshots], async () => {
    const current = await readAll();
    await db.snapshots.put({ id: 'before-import', at: Date.now(), data: current as unknown as Record<string, unknown[]> });
    if (mode === 'replace') {
      await writeAll(b.data);
    } else {
      const m = mergeData(current, b.data as unknown as AppData);
      stats = m.stats;
      await writeAll(m.data as unknown as Record<string, unknown[]>);
    }
  });
  return stats;
}

/** Kept for compatibility: full replace. */
export const restoreAll = (b: BackupFile) => importBackup(b, 'replace').then(() => undefined);

/** When the last import happened (null if there's nothing to undo). */
export async function lastImportAt(): Promise<number | null> {
  return (await db.snapshots.get('before-import'))?.at ?? null;
}

/** Put back exactly what was on this device right before the last import. */
export async function undoLastImport(): Promise<boolean> {
  let done = false;
  await db.transaction('rw', [...TABLES.map((t) => db.table(t)), db.snapshots], async () => {
    const snap = await db.snapshots.get('before-import');
    if (!snap) return;
    await writeAll(snap.data);
    await db.snapshots.delete('before-import');
    done = true;
  });
  return done;
}

export function downloadFile(name: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
