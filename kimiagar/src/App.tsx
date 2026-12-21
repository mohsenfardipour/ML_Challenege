import { useEffect, useState } from 'react';
import { UPDATE_EVENT } from './pwa';
import { useLiveQuery } from 'dexie-react-hooks';
import { db } from './db';
import { syncTelegram } from './finance/telegram';
import { useRoute, useSettings } from './hooks';
import { setDigitMode } from './lib/format';
import { requestPersistence } from './db';
import { todayISO } from './lib/dates';
import { Today } from './pages/Today';
import { DayPage } from './pages/DayPage';
import { History } from './pages/History';
import { Star } from './pages/Star';
import { Settings } from './pages/Settings';
import { Growth, lastGrowthTab } from './pages/Growth';
import { Finance } from './pages/finance/Finance';
import { Icon, type IconName } from './components/icons';

// Bottom menu (right to left): Planning · History · Growth (Star/Experience/Balance) · Finance · Settings
const NAV: { path: string; label: string; icon: IconName }[] = [
  { path: 'today', label: 'برنامه‌ریزی', icon: 'plan' },
  { path: 'history', label: 'تاریخچه', icon: 'history' },
  { path: 'growth', label: 'رشد', icon: 'growth' },
  { path: 'finance', label: 'مالی', icon: 'finance' },
  { path: 'settings', label: 'تنظیمات', icon: 'settings' },
];
const GROWTH_PAGES = ['growth', 'star', 'experiences', 'balance'];

export function App() {
  const route = useRoute();
  const settings = useSettings();
  setDigitMode(settings.digits); // before children render
  useEffect(() => { void requestPersistence(); }, []);
  // Telegram reminders: re-send the installment list (debounced) whenever loans/installments change.
  const syncKey = useLiveQuery(async () => {
    const [l, i, s] = await Promise.all([db.finLoans.toArray(), db.finInstallments.toArray(), db.finSettings.get('main')]);
    return s?.telegram?.enabled ? `${l.map((x) => x.updatedAt).join()}|${i.map((x) => x.updatedAt).join()}|${s.lastImportAt}|${s.telegram.chatId}` : null;
  }, []);
  useEffect(() => {
    if (!syncKey) return;
    const t = setTimeout(() => { void syncTelegram(); }, 2000);
    return () => clearTimeout(t);
  }, [syncKey]);
  const [updateReady, setUpdateReady] = useState(false);
  useEffect(() => {
    const on = () => setUpdateReady(true);
    window.addEventListener(UPDATE_EVENT, on);
    return () => window.removeEventListener(UPDATE_EVENT, on);
  }, []);

  const [page, arg, arg2] = route;
  let body;
  switch (page) {
    case 'day': body = <DayPage key={`${arg}-${arg2 ?? ''}`} date={arg ?? todayISO()} initialMode={arg2 === 'plan' ? 'plan' : undefined} />; break;
    case 'history': body = <History />; break;
    case 'star': body = arg ? <Star id={arg} /> : <Growth tab="star" />; break;   // #/star/<id> = an open exercise
    case 'experiences': body = <Growth tab="experiences" />; break;
    case 'balance': body = <Growth tab="balance" />; break;
    case 'growth': body = <Growth tab={lastGrowthTab()} />; break;
    case 'finance': body = <Finance key={`${arg ?? ''}-${arg2 ?? ''}`} view={arg} sub={arg2} />; break;
    case 'settings': body = <Settings />; break;
    default: body = <Today />;
  }
  const active = page === 'day' ? 'today' : GROWTH_PAGES.includes(page ?? '') ? 'growth' : page ?? 'today';

  return (
    <div className="app">
      {updateReady && (
        <div className="update-bar" role="status">
          نسخهٔ جدید برنامه آماده است.
          <button className="small" onClick={() => location.reload()}>به‌روزرسانی</button>
        </div>
      )}
      <main>{body}</main>
      <nav className="tabbar">
        {NAV.map((n) => (
          <a key={n.path} href={`#/${n.path}`} className={active === n.path ? 'on' : ''} aria-current={active === n.path ? 'page' : undefined}>
            <span className="ic"><Icon name={n.icon} /></span>{n.label}
          </a>
        ))}
      </nav>
    </div>
  );
}
