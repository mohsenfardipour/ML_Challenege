import { describe, expect, it } from 'vitest';
import STAR from '../config/star.json';
import { starAsText } from './starText';
import type { StarExercise } from '../types';

const ex = (over: Partial<StarExercise>): StarExercise => ({
  id: 'x', date: '2026-11-14', answers: {}, current: 0, status: 'draft', createdAt: 0, doneAt: null, ...over,
});

describe('star exercise as text', () => {
  it('includes title, Jalali date, filled answers with diagram labels; skips empty steps', () => {
    const t = starAsText(ex({
      status: 'done', current: 7,
      answers: { current: { text: 'موقعیت امروز' }, p2: { red: 'در ترس گیر کردم', black: 'به ارزشم برگشتم' } },
    }), STAR);
    expect(t).toContain('ستاره بازنویسی');
    expect(t).toContain('۱۴۰۵/۰۸/۲۳');
    expect(t).toContain('تکمیل‌شده');
    expect(t).toContain('جایگاه فعلی:\nموقعیت امروز');
    expect(t).toContain('۲) فقدان ارزش ← ارزش');
    expect(t).toContain('فقدان ارزش: در ترس گیر کردم');
    expect(t).toContain('ارزش: به ارزشم برگشتم');
    expect(t).not.toContain('لحظه حال'); // point 1 was empty
  });
  it('shows progress for a draft', () => {
    expect(starAsText(ex({ current: 2 }), STAR)).toContain('نیمه‌کاره (مرحلهٔ ۲ از ۶)');
  });
});
