// «مالی» tab: dashboard first; other screens through a horizontal chip row.
import { go } from '../../hooks';
import { FinanceDashboard } from './Dashboard';
import { AssetsPage } from './Assets';
import { LoansPage } from './Loans';

const VIEWS = [
  { id: 'dashboard', label: 'داشبورد' },
  { id: 'assets', label: 'دارایی‌ها' },
  { id: 'loans', label: 'وام‌ها' },
] as const;

export function Finance({ view }: { view?: string }) {
  const v = VIEWS.some((x) => x.id === view) ? view! : 'dashboard';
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
      {v === 'assets' && <AssetsPage />}
      {v === 'loans' && <LoansPage />}
    </div>
  );
}
