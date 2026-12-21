// «مالی» tab: dashboard first; other screens through a horizontal chip row; «+» for quick actions.
import { useState } from 'react';
import { go } from '../../hooks';
import { Icon } from '../../components/icons';
import { FinanceDashboard } from './Dashboard';
import { AssetsPage } from './Assets';
import { LoansPage } from './Loans';
import { TransactionsPage } from './Transactions';
import { ImportPage } from './Import';
import { LoanWizard } from './LoanWizard';

const VIEWS = [
  { id: 'dashboard', label: 'داشبورد' },
  { id: 'transactions', label: 'تراکنش‌ها' },
  { id: 'assets', label: 'دارایی‌ها' },
  { id: 'loans', label: 'وام‌ها' },
] as const;

function Fab() {
  const [open, setOpen] = useState(false);
  const act = (path: string) => { setOpen(false); go(path); };
  return (
    <div className={`fab ${open ? 'open' : ''}`}>
      {open && (
        <div className="fab-menu" role="menu">
          <button role="menuitem" onClick={() => act('finance/import')}>آپلود صورت‌حساب</button>
          <button role="menuitem" onClick={() => act('finance/loans/new')}>وام جدید</button>
          <button role="menuitem" onClick={() => act('finance/assets/new')}>دارایی جدید</button>
        </div>
      )}
      <button className="fab-btn" aria-label={open ? 'بستن منو' : 'افزودن سریع'} aria-expanded={open} onClick={() => setOpen(!open)}><Icon name="plus" size={26} /></button>
    </div>
  );
}

export function Finance({ view, sub }: { view?: string; sub?: string }) {
  const v = view === 'import' ? 'import' : VIEWS.some((x) => x.id === view) ? view! : 'dashboard';
  return (
    <div className="page finance">
      <h1>مالی</h1>
      <nav className="chip-nav" aria-label="بخش‌های مالی">
        {VIEWS.map((x) => (
          <button key={x.id} className={v === x.id ? 'on' : ''} aria-current={v === x.id ? 'page' : undefined}
            onClick={() => go(x.id === 'dashboard' ? 'finance' : `finance/${x.id}`)}>{x.label}</button>
        ))}
      </nav>
      {v === 'dashboard' && <FinanceDashboard />}
      {v === 'transactions' && <TransactionsPage />}
      {v === 'assets' && <AssetsPage startNew={sub === 'new'} />}
      {v === 'loans' && (sub === 'new' ? <LoanWizard /> : <LoansPage />)}
      {v === 'import' && <ImportPage />}
      {v !== 'import' && !(v === 'loans' && sub === 'new') && <Fab />}
    </div>
  );
}
