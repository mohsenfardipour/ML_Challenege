import 'fake-indexeddb/auto';
import { beforeEach, describe, expect, it } from 'vitest';
import { strToU8, zipSync } from 'fflate';
import { DOMParser } from '@xmldom/xmldom';
import { readCsv, readXlsx, type Cell } from './xlsx';
import { categorize, detectFormat, extractHolder, extractMerchant, isOwnTransfer, normalizeText, parseStatement, rialToToman, toTransactions } from './statements';
import { SEED_RULES } from './types';
import { db } from '../db';
import { commitImport, learnRule, prepareImport, setTxCategory } from './importer';

// ---------- synthetic xlsx builders (fake data, same structure as the real bank files) ----------
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
const colName = (i: number) => String.fromCharCode(65 + i);
function xlsx(rows: Cell[][], opts: { shared: boolean; prefix: string; sheetFile: string; sheetName: string }): Uint8Array {
  const p = opts.prefix ? `${opts.prefix}:` : '';
  const ns = opts.prefix ? `xmlns:${opts.prefix}` : 'xmlns';
  const shared: string[] = [];
  const rowsXml = rows.map((r, ri) => `<${p}row r="${ri + 1}">${r.map((v, ci) => {
    if (v === null) return '';
    const ref = `${colName(ci)}${ri + 1}`;
    if (typeof v === 'number') return `<${p}c r="${ref}"><${p}v>${v}</${p}v></${p}c>`;
    if (opts.shared) { shared.push(v); return `<${p}c r="${ref}" t="s"><${p}v>${shared.length - 1}</${p}v></${p}c>`; }
    return `<${p}c r="${ref}" t="inlineStr"><${p}is><${p}t>${esc(v)}</${p}t></${p}is></${p}c>`;
  }).join('')}</${p}row>`).join('');
  const files: Record<string, Uint8Array> = {
    'xl/workbook.xml': strToU8(`<?xml version="1.0"?><${p}workbook ${ns}="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><${p}sheets><${p}sheet name="${opts.sheetName}" sheetId="1" r:id="R1"/></${p}sheets></${p}workbook>`),
    'xl/_rels/workbook.xml.rels': strToU8(`<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="R1" Type="worksheet" Target="/xl/worksheets/${opts.sheetFile}"/></Relationships>`),
    [`xl/worksheets/${opts.sheetFile}`]: strToU8(`<?xml version="1.0"?><${p}worksheet ${ns}="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><${p}sheetData>${rowsXml}</${p}sheetData></${p}worksheet>`),
  };
  if (opts.shared) {
    // rich-text runs, like the Saman file
    files['xl/sharedStrings.xml'] = strToU8(`<?xml version="1.0"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">${shared.map((s) => `<si><r><rPr><b/></rPr><t xml:space="preserve">${esc(s.slice(0, 3))}</t></r><r><t xml:space="preserve">${esc(s.slice(3))}</t></r></si>`).join('')}</sst>`);
  }
  return zipSync(files);
}
const read = (u: Uint8Array) => readXlsx(u, DOMParser as any).rows;

const OWNER = 'کاربر نمونه آزمایشی';
const _ = null;
function samanRows(extra: Cell[][] = []): Cell[][] {
  return [
    [], [_, 'مانده از قبل: 1,000 (ریال)'], [_, `نام صاحب حساب: ${OWNER}`], [_, 'جمع کل واریز: 0 (ریال)'], [],
    [_, 'شماره شبا: IR000000000000000000000001'], [],
    // header row with scattered columns (empty columns in between)
    [_, 'مانده (ریال)', 'برداشت (ریال)', 'واریز (ریال)', _, _, 'نوع تراکنش', _, _, _, 'شرح سند', _, 'شماره سند', _, 'تاریخ', 'ردیف'],
    [_, 5000000, 150000, 0, _, _, 'خرید از فروشگاه', _, _, _, 'خرید کالا و خدمات از پایانه فروش 12345678 پرداخت نمونه', _, '1', _, '1405/09/29 11:32:09', 1],
    [_, 5150000, 0, 2000000, _, _, 'دریافت از کارت', _, _, _, 'انتقال از کارت شماره: 1111222233334444 بنام: علی نمونه از درگاه', _, '2', _, '1405/09/28 10:00:00', 2],
    [_, 3150000, 1000000, 0, _, _, 'انتقال به سپرده', _, _, _, 'انتقال به سپرده بلو - شماره سپرده: 123 بنام: رضا نمونه - شماره سند: 9', _, '3', _, '1405/09/27 09:00:00', 3],
    [_, 4150000, 0, 500000, _, _, 'شارژ سپرده با کارت', _, _, _, 'واریز به سپرده بابت افزایش موجودی از درگاه بلو', _, '4', _, '1405/09/26 08:00:00', 4],
    [_, 3650000, 1100, 0, _, _, 'کارمزد', _, _, _, 'برداشت از سپرده بابت کارمزد انتقال کارت به کارت', _, '5', _, '1405/09/26 07:00:00', 5],
    ...extra,
    [_, 'تاریخ صدور: 29 آذر 1405 18:14', ' از 1', 'صفحه 1'],
  ];
}
function resalatRows(): Cell[][] {
  return [
    ['صورت حساب سپرده'],
    ['\n\tصورت\u200cحساب سپرده 10.0000001.1 مربوط به سپرده قرض الحسنه'],
    [' ', 'کد شعبه', 'شعبه', 'تاریخ', 'ساعت', 'سند', 'شماره قبض', 'شماره چک', 'توضیحات', 'برداشت', 'واریز', 'مانده', 'یادداشت'],
    [1, '995', 'کارت', '1405/09/29', '14:39:13', '1', '1', '', `خريد کالا و خدمات با کارت 1 متعلق به ${OWNER} از پايانه فروش 15562391 - پذيرنده مارکت نمونه - پرداخت الکترونیک_سند تراکنش کارت`, '1900000', '0', '12000000'],
    [2, '995', 'کارت', '1405/09/28', '21:53:32', '2', '2', '', `انتقال از کارت 1 متعلق به ${OWNER} به کارت 2 متعلق به ${OWNER} از اينترنت_سند تراکنش کارت`, '5000000', '0', '13900000'],
    [3, '1', 'ستاد', '1405/09/15', '06:11:13', '3', '', '', `${OWNER.replace('ی', '?')}پرداخت حقوق آبان ماه_سند فایلی`, '0', '828442190', '18900000'],
    [4, '1', 'ستاد', '1405/09/01', '06:11:13', '4', '', '', 'پرداخت قسط تسهیلات شماره 10-123-0-2_سند پرداخت قسط', '600000', '0', '1000'],
    ['جمع کل واریزها: 1 - جمع کل برداشت‌ها: 2'],
  ];
}
const samanFile = (extra?: Cell[][]) => xlsx(samanRows(extra), { shared: true, prefix: '', sheetFile: 'sheet1.xml', sheetName: 'transaction' });
const resalatFile = () => xlsx(resalatRows(), { shared: false, prefix: 'x', sheetFile: 'sheet.xml', sheetName: 'Table1' });

describe('xlsx reader', () => {
  it('reads shared rich-text strings and scattered columns (Saman-like)', () => {
    const rows = read(samanFile());
    expect(rows[7][10]).toBe('شرح سند');
    expect(rows[8][1]).toBe(5000000);
  });
  it('reads namespace-prefixed inline strings (Resalat-like)', () => {
    const rows = read(resalatFile());
    expect(rows[2][8]).toBe('توضیحات');
    expect(rows[3][9]).toBe('1900000');
  });
  it('reads CSV with quotes and BOM', () => {
    expect(readCsv('\uFEFFa,"b,1"\n2,"x ""y"""')).toEqual([['a', 'b,1'], ['2', 'x "y"']]);
  });
});

describe('statement parsing', () => {
  it('detects formats', () => {
    expect(detectFormat(read(samanFile()))).toBe('saman');
    expect(detectFormat(read(resalatFile()))).toBe('resalat');
    expect(detectFormat([['a', 'b'], [1, 2]])).toBeNull();
  });
  it('Saman: finds columns by name, skips header lines and the footer, converts rial → toman', () => {
    const p = parseStatement(read(samanFile()))!;
    expect(p.rows).toHaveLength(5);
    expect(p.identifier).toBe('IR000000000000000000000001');
    const t = toTransactions(p, 'acc', 'b', SEED_RULES, [OWNER], 0);
    expect(t[0]).toMatchObject({ dateJalali: '1405/09/29', time: '11:32:09', amountOut: 15000, amountIn: 0, balanceAfter: 500000, dateISO: '2026-12-20' });
  });
  it('Resalat: header by name, suffix «_سند …» removed, footer skipped, deposit number', () => {
    const p = parseStatement(read(resalatFile()))!;
    expect(p.rows).toHaveLength(4);
    expect(p.identifier).toBe('10.0000001.1');
    expect(p.rows[0].description).not.toContain('_سند');
    expect(p.rows[0].description).toContain('مارکت نمونه');
  });
  it('normalises Arabic letters, digits and presentation forms', () => {
    expect(normalizeText('خريد  ك ۱۲ \uFEE3')).toBe('خرید ک 12 م');
  });
  it('holder name from the Saman header', () => expect(extractHolder(read(samanFile()))).toBe(OWNER));
  it('merchant extraction', () => {
    expect(extractMerchant('خرید با کارت 1 از پایانه فروش 1 - پذیرنده اغذیه نمونه - پرداخت')).toBe('اغذیه نمونه');
    expect(extractMerchant('خرید کالا و خدمات از پایانه فروش 12345678 تجارت')).toBe('پایانه 12345678');
    expect(extractMerchant('انتقال به کارت شماره: 1 بنام: علی نمونه از درگاه')).toBe('علی نمونه');
  });
  it('masks card numbers for display', async () => {
    const { maskCards } = await import('./statements');
    expect(maskCards('کارت 1234567812345678 متعلق')).toBe('کارت ••••5678 متعلق');
    expect(maskCards('سند 14058388547426')).toBe('سند 14058388547426'); // 14 digits: not a card
  });
  it('rial → toman keeps one decimal', () => expect(rialToToman(1234567891)).toBe(123456789.1));
});

describe('own transfers and categories', () => {
  const cat = (description: string, rawType = '') => categorize({ description, rawType, merchant: extractMerchant(description) }, SEED_RULES, [OWNER]);
  it('card-to-card with the owner on both sides is an own transfer', () =>
    expect(cat(`انتقال از کارت 1 متعلق به ${OWNER} به کارت 2 متعلق به ${OWNER}`)).toEqual({ categoryId: 'own', isTransferOwn: true }));
  it('charging one\'s own deposit is an own transfer', () => {
    expect(cat('واریز به سپرده بابت افزایش موجودی از درگاه بلو').isTransferOwn).toBe(true);
    expect(cat('خرید با کارت - پذیرنده شارژ سپرده بلوبانک - پرداخت').isTransferOwn).toBe(true);
  });
  it('a Blu transfer to SOMEONE ELSE is NOT an own transfer (counts as spending)', () =>
    expect(cat('انتقال به سپرده بلو - شماره سپرده: 1 بنام: رضا نمونه - شماره سند: 9')).toEqual({ categoryId: 'people', isTransferOwn: false }));
  it('a Blu transfer naming the owner IS an own transfer', () =>
    expect(cat(`انتقال به سپرده بلو - شماره سپرده: 1 بنام: ${OWNER} - شماره سند: 9`).isTransferOwn).toBe(true));
  it('owner name with «?» instead of ی (as in Resalat files) still matches', () =>
    expect(isOwnTransfer(`انتقال از ${OWNER.replace(/ی/g, '?')} به ${OWNER}`, [OWNER])).toBe(true));
  it('seed rules', () => {
    expect(cat('برداشت از سپرده بابت کارمزد انتقال کارت به کارت').categoryId).toBe('fee');
    expect(cat('پرداخت قسط تسهیلات شماره 10').categoryId).toBe('loan');
    expect(cat('خرید - پذیرنده بیمه زندگی کاریزما - پرداخت').categoryId).toBe('charisma');
    expect(cat('پرداخت حقوق آبان ماه').categoryId).toBe('salary');
    expect(cat('خرید کالا و خدمات از پایانه فروش 1').categoryId).toBe('shopping');
    expect(cat('چیزی نامعلوم').categoryId).toBe('misc');
  });
  it('a learned rule wins over seed rules', () => {
    const learned = [...SEED_RULES, { id: 'l', pattern: 'مارکت نمونه', field: 'merchant' as const, categoryId: 'groceries', priority: 1000, source: 'learned' as const, updatedAt: 1 }];
    const d = 'خرید با کارت - پذیرنده مارکت نمونه - پرداخت';
    expect(categorize({ description: d, rawType: '', merchant: extractMerchant(d) }, learned, []).categoryId).toBe('groceries');
  });
});

describe('import into the database', () => {
  beforeEach(async () => { await db.delete(); await db.open(); });

  it('imports, never stores the same row twice, updates the bank balance, remembers the owner', async () => {
    const rows = read(samanFile());
    const p1 = (await prepareImport(rows, 'SDOC-1.xlsx'))!;
    expect(p1.fresh).toHaveLength(5);
    await commitImport(p1, p1.fresh);
    expect(await db.finTransactions.count()).toBe(5);
    const again = (await prepareImport(rows, 'SDOC-1.xlsx'))!;
    expect(again.fresh).toHaveLength(0);
    expect(again.duplicates).toBe(5);
    // overlapping next week's file: 1 new row
    const p3 = (await prepareImport(read(samanFile([[_, 3648900, 1000, 0, _, _, 'خرید اینترنتی', _, _, _, 'خرید کالا و خدمات از اینترنت 1', _, '6', _, '1405/09/25 07:00:00', 6]])), 'SDOC-2.xlsx'))!;
    expect(p3.fresh).toHaveLength(1);
    const bal = (await db.finAssets.toArray()).find((a) => a.accountId === p1.account.id);
    expect(bal?.value).toBe(500000);
    expect((await db.finSettings.get('main'))?.ownerNames).toEqual([OWNER]);
    expect((await db.finImports.count())).toBe(1);
  });

  it('links the existing bank-balance asset by bank name instead of creating a new one', async () => {
    await db.finAssets.put({ id: 'seed-x', name: 'موجودی حساب رسالت', group: 'cash', location: 'بانک رسالت', quantity: null, unit: '', valueMode: 'manual', value: 1, priceKey: null, factor: 1, accountId: null, note: 'مانده صورت‌حساب 1405/09/01', updatedAt: 1 });
    const p = (await prepareImport(read(resalatFile()), 'Invoice.xlsx'))!;
    await commitImport(p, p.fresh);
    const assets = await db.finAssets.toArray();
    expect(assets).toHaveLength(1);
    expect(assets[0]).toMatchObject({ id: 'seed-x', value: 1200000, accountId: p.account.id });
  });

  it('learning a rule re-categorises other rows, but never ones set by hand', async () => {
    const p = (await prepareImport(read(resalatFile()), 'Invoice.xlsx'))!;
    await commitImport(p, p.fresh);
    const shop = (await db.finTransactions.toArray()).find((t) => t.merchant === 'مارکت نمونه')!;
    expect(shop.categoryId).toBe('shopping');
    await setTxCategory(shop, 'fun');                // by hand
    const changed = await learnRule('مارکت نمونه', 'merchant', 'groceries');
    expect(changed).toBe(0);                          // the only match was set by hand
    expect((await db.finTransactions.get(shop.id))?.categoryId).toBe('fun');
  });

  it('unknown format → null (column mapping screen)', async () => {
    expect(await prepareImport([['تاریخ', 'مبلغ'], ['1405/01/01', '1']], 'x.csv')).toBeNull();
  });
});
