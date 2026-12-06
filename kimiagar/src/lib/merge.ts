// Merge an imported backup INTO the current data, without losing anything that exists only here.
// Used when moving data between devices (e.g. Android -> iPhone) that are both in use.
import type { CommitmentDef, Day, DimRating, Dimension, Experience, Settings, StarExercise } from '../types';

export interface AppData {
  settings: Settings[];
  commitmentDefs: CommitmentDef[];
  days: Day[];
  starExercises: StarExercise[];
  experiences: Experience[];
  dimensions: Dimension[];
  dimRatings: DimRating[];
}

export interface MergeStats {
  daysAdded: number;      // days only in the file
  daysUpdated: number;    // same day, the file's version is newer
  daysKept: number;       // same day, this device's version is newer (or equal) and was kept
  othersAdded: number;    // star exercises / experiences / ratings / commitments / dimensions added
}

/** Union by key; for keys on both sides `pick(local, incoming)` decides. Local order first. */
function unionBy<T>(local: T[], incoming: T[], key: (x: T) => string, pick: (l: T, i: T) => T): { out: T[]; added: number } {
  const map = new Map(local.map((x) => [key(x), x]));
  let added = 0;
  for (const i of incoming) {
    const k = key(i);
    const l = map.get(k);
    if (l === undefined) { map.set(k, i); added++; } else map.set(k, pick(l, i));
  }
  return { out: [...map.values()], added };
}

export function mergeData(local: AppData, incoming: AppData): { data: AppData; stats: MergeStats } {
  const stats: MergeStats = { daysAdded: 0, daysUpdated: 0, daysKept: 0, othersAdded: 0 };

  // Days: per date, the most recently edited version wins.
  const days = unionBy(local.days, incoming.days, (d) => d.date, (l, i) => {
    if ((i.updatedAt ?? 0) > (l.updatedAt ?? 0)) { stats.daysUpdated++; return i; }
    stats.daysKept++; return l;
  });
  stats.daysAdded = days.added;

  // Star exercises: a finished one beats a draft; otherwise the one further along; ties keep local.
  const stars = unionBy(local.starExercises, incoming.starExercises, (s) => s.id, (l, i) => {
    if (l.status !== i.status) return i.status === 'done' ? i : l;
    return i.current > l.current ? i : l;
  });
  // Experiences: a completed one beats an open one; otherwise keep local.
  const exps = unionBy(local.experiences, incoming.experiences, (e) => e.id, (l, i) => (!l.completed && i.completed ? i : l));
  // Ratings are never edited, just added.
  const ratings = unionBy(local.dimRatings, incoming.dimRatings, (r) => r.id, (l) => l);
  // Customisations made on this device win; only brand-new items from the file are added.
  const defs = unionBy(local.commitmentDefs, incoming.commitmentDefs, (d) => d.id, (l) => l);
  const dims = unionBy(local.dimensions, incoming.dimensions, (d) => d.id, (l) => l);
  stats.othersAdded = stars.added + exps.added + ratings.added + defs.added + dims.added;

  // Settings of this device are kept as they are (name, course start, card maxima, digits …).
  const ls = local.settings[0];
  const is = incoming.settings[0];
  const settings = ls ? [{ ...ls, lastBackupAt: Math.max(ls.lastBackupAt ?? 0, is?.lastBackupAt ?? 0) || null }] : incoming.settings;

  return {
    data: {
      settings,
      commitmentDefs: defs.out,
      days: days.out.sort((a, b) => a.date.localeCompare(b.date)),
      starExercises: stars.out,
      experiences: exps.out,
      dimensions: dims.out,
      dimRatings: ratings.out,
    },
    stats,
  };
}
