// Simple line icons (inline SVG, inherit text color). Avoids emoji rendering differences on iPhone.
const P = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.7, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const };

export function Icon({ name, size = 24 }: { name: 'today' | 'history' | 'star' | 'experiences' | 'balance' | 'settings'; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" {...P}>
      {name === 'today' && (<><circle cx="12" cy="12" r="4" /><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4" /></>)}
      {name === 'history' && (<><rect x="3.5" y="5" width="17" height="15.5" rx="2.5" /><path d="M3.5 9.5h17M8 3v4M16 3v4M8 13.5h2M14 13.5h2M8 17h2" /></>)}
      {name === 'star' && (<path d="M12 2.8l2.3 5.2 5.7-.7-3.4 4.7 3.4 4.7-5.7-.7L12 21.2 9.7 16l-5.7.7L7.4 12 4 7.3l5.7.7z" />)}
      {name === 'experiences' && (<><circle cx="12" cy="12" r="8.5" /><path d="M15.5 8.5l-2 5-5 2 2-5z" /></>)}
      {name === 'balance' && (<><path d="M12 4v16M6 20h12M5 7h14" /><path d="M5 7l-2.5 6a2.5 2.5 0 005 0zM19 7l-2.5 6a2.5 2.5 0 005 0z" /></>)}
      {name === 'settings' && (<><path d="M4 7h10M18 7h2M4 17h4M12 17h8" /><circle cx="16" cy="7" r="2" /><circle cx="10" cy="17" r="2" /></>)}
    </svg>
  );
}
