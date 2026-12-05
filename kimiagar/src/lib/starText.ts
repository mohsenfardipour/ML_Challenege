// Star Rewriting exercise as plain Persian text (copy / send to Telegram).
import type { StarExercise } from '../types';
import { fmtJalali, num } from './format';

interface Field { id: string; label: string }
interface Step { id: string; title?: string; red?: string; redDetail?: string; black?: string; fields: Field[] }
export interface StarCfg { title: string; start: Step; points: Step[] }

function fieldLabel(step: Step, f: Field): string {
  if (f.label) return f.label;
  if (f.id === 'red' && step.red) return step.red;
  if (f.id === 'black' && step.black) return step.black;
  return '';
}

export function starAsText(ex: StarExercise, cfg: StarCfg): string {
  const total = cfg.points.length;
  const L: string[] = [`${cfg.title} — ${fmtJalali(ex.date)}`];
  if (ex.status === 'done') L.push('وضعیت: تکمیل‌شده');
  else L.push(`وضعیت: نیمه‌کاره (${ex.current === 0 ? cfg.start.title ?? '' : `مرحلهٔ ${num(ex.current)} از ${num(total)}`})`);

  [cfg.start, ...cfg.points].forEach((step, i) => {
    const answers = step.fields
      .map((f) => ({ label: fieldLabel(step, f), text: (ex.answers[step.id]?.[f.id] ?? '').trim() }))
      .filter((a) => a.text);
    if (!answers.length) return;
    L.push('');
    L.push(i === 0 ? `${step.title ?? ''}:` : `${num(i)}) ${step.red ?? ''} ← ${step.black ?? ''}`);
    answers.forEach((a) => L.push(a.label && i > 0 ? `${a.label}: ${a.text}` : a.text));
  });
  return L.join('\n');
}
