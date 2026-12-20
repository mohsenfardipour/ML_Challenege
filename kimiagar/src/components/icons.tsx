// Simple line icons (inline SVG, inherit text color). Avoids emoji rendering differences on iPhone.
const P = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.7, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const };

export type IconName = 'plan' | 'history' | 'growth' | 'finance' | 'settings' | 'plus';

export function Icon({ name, size = 24 }: { name: IconName; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" {...P}>
      {name === 'plan' && (<><rect x="5" y="4" width="14" height="17" rx="2.5" /><path d="M9 4V2.8h6V4M8.5 11l2 2 4-4M8.5 17h7" /></>)}
      {name === 'history' && (<><rect x="3.5" y="5" width="17" height="15.5" rx="2.5" /><path d="M3.5 9.5h17M8 3v4M16 3v4M8 13.5h2M14 13.5h2M8 17h2" /></>)}
      {name === 'growth' && (<><path d="M12 21v-9" /><path d="M12 12c0-4 3-6.5 7.5-6.5 0 4.5-3 6.5-7.5 6.5zM12 15c0-3.2-2.3-5.2-6-5.2 0 3.6 2.4 5.2 6 5.2z" /></>)}
      {name === 'finance' && (<><path d="M4 7.5h14a2 2 0 012 2v8a2 2 0 01-2 2H6a2 2 0 01-2-2z" /><path d="M4 7.5l11-3.2a1.5 1.5 0 011.9 1.4V7.5M16 13.5h4" /></>)}
      {name === 'settings' && (<><path d="M4 7h10M18 7h2M4 17h4M12 17h8" /><circle cx="16" cy="7" r="2" /><circle cx="10" cy="17" r="2" /></>)}
      {name === 'plus' && (<path d="M12 5v14M5 12h14" />)}
    </svg>
  );
}
