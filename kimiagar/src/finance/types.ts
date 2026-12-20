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
