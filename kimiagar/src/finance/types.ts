// Personal-finance module data model. All amounts are TOMAN (bank files are rial: ÷10 on import).
// Dates: ISO (Gregorian) for sorting/maths; shown as Jalali in the UI.

export type AssetGroup = 'investment' | 'gold' | 'currency' | 'cash' | 'stock' | 'crypto' | 'property' | 'vehicle' | 'receivable' | 'other';

export interface FinAsset {
  id: string;
  name: string;
  group: AssetGroup;
  location: string;            // platform / bank / "physical"
  quantity: number | null;     // e.g. 68.651 (kg), 5 (g), 2000 (EUR)
  unit: string;                // e.g. «گرم (۱۸ عیار)»
  valueMode: 'manual' | 'price';
  value: number | null;        // manual value (toman)
  priceKey: string | null;     // valueMode 'price': key into FinPrice (e.g. 'gold24', 'EUR')
  factor: number;              // multiplier on the price (e.g. 18/24 for 18-karat gold); 1 otherwise
  accountId: string | null;    // bank balance assets: updated from statements (phase 2)
  note: string;
  updatedAt: number;
  /** «طلب از اشخاص» for a loan taken for someone else: value follows that loan's remaining balance. */
  linkedLoanId?: string | null;
  /** «احتمال وصول کم»: counted as 0 in net worth (conservative). */
  doubtful?: boolean;
}

/** Shared price table (gold per gram 24k, EUR, USD, …). */
export interface FinPrice {
  key: string;
  label: string;
  value: number;               // toman per unit
  updatedAt: number;
}

export type LoanKind = 'bank' | 'installment-purchase' | 'qardh' | 'personal';

export interface Loan {
  id: string;
  name: string;
  lender: string;
  kind: LoanKind;
  principal: number | null;
  remaining: number | null;          // null = unknown → principal is used and shown as «تخمینی»
  installmentAmount: number | null;
  paidCount: number;
  totalCount: number | null;
  finalDueISO: string | null;
  autoDeductAfterDays: number | null; // e.g. Charisma: deducted from assets 3 days after due
  collateralNote: string;
  collateralAssetId: string | null;
  note: string;
  updatedAt: number;
  /** Loan taken in my name but used by someone else (phase 6). Missing = 'self'. */
  beneficiary?: 'self' | 'other';
  beneficiaryName?: string;
  repaymentPlan?: 'same' | 'custom' | 'lumpsum' | 'unknown';
  interestRate?: number | null;      // annual %, when the installment was calculated from it
  latePenaltyRate?: number | null;   // % (optional)
}

export interface Installment {
  id: string;
  loanId: string;
  number: number;
  dueISO: string;
  amount: number;
  paid: boolean;
  paidAtISO: string | null;
  note: string;
  updatedAt: number;
  /** Loans for someone else: did that person pay me this installment? */
  receivedFromBeneficiary?: boolean;
  receivedAtISO?: string | null;
}

export interface NetWorthSnapshot {
  id: string;                  // = monthJalali, one per month
  monthJalali: string;         // '1405/09'
  totalAssets: number;
  totalDebts: number;
  netWorth: number;
  breakdown: Record<string, number>;
  auto: boolean;               // taken automatically after month end
  createdAt: number;
}

export const ASSET_GROUPS: Record<AssetGroup, string> = {
  investment: 'سرمایه‌گذاری آنلاین',
  gold: 'طلا و نقره',
  currency: 'ارز',
  cash: 'نقد و حساب بانکی',
  stock: 'سهام و صندوق',
  crypto: 'کریپتو',
  property: 'ملک',
  vehicle: 'خودرو',
  receivable: 'طلب از اشخاص',
  other: 'سایر',
};

export const LENDER_SUGGESTIONS = ['کاریزما', 'بانک ملی', 'بانک پاسارگاد', 'بانک گردشگری', 'بانک رسالت', 'برآیند', 'بانک سامان', 'بانک ملت', 'بانک تجارت', 'بانک صادرات'];

export const LOAN_KINDS: Record<LoanKind, string> = {
  bank: 'تسهیلات بانکی',
  'installment-purchase': 'خرید اقساطی',
  qardh: 'قرض‌الحسنه',
  personal: 'قرض از شخص',
};

export const DEFAULT_PRICES: FinPrice[] = [
  { key: 'gold24', label: 'طلای ۲۴ عیار (هر گرم)', value: 0, updatedAt: 0 },
  { key: 'EUR', label: 'یورو', value: 0, updatedAt: 0 },
  { key: 'USD', label: 'دلار', value: 0, updatedAt: 0 },
  { key: 'USDT', label: 'تتر', value: 0, updatedAt: 0 },
];

// ---------- Phase 2: statements, categories, rules ----------

export interface FinAccount {
  id: string;            // `acc-${bank}-${identifier}`
  name: string;
  bank: string;          // 'saman' | 'resalat' | custom
  identifier: string;    // IBAN / deposit number (kept on this device only)
  updatedAt: number;
}

export interface Transaction {
  id: string;            // = hash, so the same row can never be stored twice
  accountId: string;
  dateISO: string;
  dateJalali: string;    // '1405/09/29'
  time: string;          // '11:32:09'
  amountOut: number;     // toman
  amountIn: number;      // toman
  balanceAfter: number | null;
  rawType: string;
  description: string;
  merchant: string;      // «پذیرنده …», terminal, or counterpart name
  categoryId: string;
  isTransferOwn: boolean;
  importBatchId: string;
  manuallyCategorized: boolean;
  updatedAt: number;
}

export type CategoryGroup = 'fixed' | 'variable' | 'saving' | 'income' | 'transfer' | 'other';

export interface Category { id: string; name: string; group: CategoryGroup; color: string; order: number }

export interface CategoryRule {
  id: string;
  pattern: string;               // plain text (contained, normalised) or `re:<regex>`
  field: 'description' | 'rawType' | 'merchant';
  categoryId: string;
  priority: number;              // higher first; learned rules always before seed rules
  source: 'seed' | 'learned';
  updatedAt: number;
}

export interface ImportBatch {
  id: string;
  fileName: string;
  bankFormat: string;
  accountId: string;
  importedAt: number;
  rowCount: number;
  newCount: number;
  duplicateCount: number;
  fromISO: string | null;
  toISO: string | null;
}

/** Saved column mapping for an unknown statement format (key = header signature). */
export interface ColumnMapping {
  id: string;
  name: string;
  bank: string;
  cols: { date: number; time: number | null; out: number; in: number; balance: number | null; description: number; rawType: number | null };
  unit: 'rial' | 'toman';
  updatedAt: number;
}

export interface TelegramSettings {
  workerUrl: string;         // https://kimiagar-bot.<name>.workers.dev
  secret: string;            // shared with the Worker's SYNC_SECRET
  chatId: string;            // from /start
  enabled: boolean;
  lastSyncAt: number | null;
  lastSyncHash: string | null;
  lastError: string | null;
}

export interface FinSettings {
  id: 'main';
  telegram?: TelegramSettings;
  ownerNames: string[];          // account holder name(s) — used to recognise transfers between own accounts
  lastImportAt: number | null;
  lastWeeklyReviewAt: number | null;
  updatedAt: number;
}

export const CATEGORY_GROUPS: Record<CategoryGroup, string> = {
  fixed: 'ثابت', variable: 'متغیر', saving: 'سرمایه‌گذاری / پس‌انداز', income: 'درآمد', transfer: 'انتقال بین حساب‌های خودم', other: 'سایر',
};

const c = (id: string, name: string, group: CategoryGroup, color: string, order: number): Category => ({ id, name, group, color, order });
export const DEFAULT_CATEGORIES: Category[] = [
  c('loan', 'قسط وام', 'fixed', '#7b2ad1', 1), c('insurance', 'بیمه', 'fixed', '#5b3fd6', 2), c('rent', 'اجاره', 'fixed', '#3f51b5', 3),
  c('groceries', 'خواربار', 'variable', '#2c7a4d', 10), c('dining', 'غذای بیرون', 'variable', '#d1137a', 11),
  c('transport', 'رفت‌وآمد', 'variable', '#1f6fd6', 12), c('online', 'خرید آنلاین', 'variable', '#109a86', 13),
  c('bills', 'قبوض و شارژ', 'variable', '#8fae1b', 14), c('health', 'سلامت', 'variable', '#c4122f', 15),
  c('fun', 'تفریح', 'variable', '#e08a00', 16), c('gift', 'هدیه و نیکوکاری', 'variable', '#b5539c', 17),
  c('shopping', 'خرید (عمومی)', 'variable', '#6d6e78', 18), c('fee', 'کارمزد بانکی', 'variable', '#9c9daa', 19),
  c('charisma', 'سرمایه‌گذاری / بیمه (کاریزما)', 'saving', '#b59a55', 30), c('saving', 'پس‌انداز', 'saving', '#a07d2c', 31),
  c('salary', 'حقوق', 'income', '#2c7a4d', 40), c('interest', 'سود', 'income', '#3c9a62', 41), c('income-other', 'درآمد دیگر', 'income', '#5bbf86', 42),
  c('own', 'انتقال بین حساب‌های خودم', 'transfer', '#9c9daa', 50),
  c('people', 'انتقال به/از دیگران', 'other', '#6b6c76', 60), c('misc', 'سایر', 'other', '#adaeb8', 99),
];

const r = (id: string, pattern: string, field: CategoryRule['field'], categoryId: string, priority: number): CategoryRule =>
  ({ id: `seed-${id}`, pattern, field, categoryId, priority, source: 'seed', updatedAt: 0 });
/** Built-in rules (editable/overridable by learned rules). Own transfers are detected separately (by owner name). */
export const SEED_RULES: CategoryRule[] = [
  r('fee', 'کارمزد', 'description', 'fee', 100),
  r('fee-type', 'کارمزد', 'rawType', 'fee', 100),
  r('loan', 'قسط', 'description', 'loan', 90),
  r('loan2', 'تسهیلات', 'description', 'loan', 90),
  r('charisma', 'کاریزما', 'description', 'charisma', 85),
  r('salary', 'حقوق', 'description', 'salary', 80),
  r('interest', 're:(^|\\s)سود(\\s|$)', 'description', 'interest', 75),
  r('sim', 'شارژ سیم', 'rawType', 'bills', 70),
  r('bill', 'قبض', 'rawType', 'bills', 70),
  r('internet', 're:^اینترنت$', 'rawType', 'bills', 70),
  r('charity', 'نیکوکاری', 'rawType', 'gift', 70),
  r('buy', 'خرید', 'description', 'shopping', 50),
  r('transfer', 'انتقال', 'description', 'people', 40),
  r('paya', 'پایا', 'description', 'people', 40),
  r('satna', 'ساتنا', 'description', 'people', 40),
  r('pol', 're:(^|\\s)پل(\\s|$|\\))', 'description', 'people', 40),
  r('card-in', 'دریافت از کارت', 'rawType', 'people', 40),
];
