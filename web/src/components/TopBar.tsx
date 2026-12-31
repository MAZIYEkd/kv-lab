import { Moon, Sun } from 'lucide-react';
import { PROFILE_CONFIG } from '../config/profile.config';
import type { Locale, Translation } from '../i18n/translations';

interface TopBarProps {
  locale: Locale;
  onLocaleChange: (next: Locale) => void;
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
  t: Translation;
}

export function TopBar({ locale, onLocaleChange, theme, onToggleTheme, t }: TopBarProps) {
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="topbar-left">
          <a href={PROFILE_CONFIG.homeUrl} className="back-link">
            <span>{t.nav.backPrefix}</span>
            <span>{PROFILE_CONFIG.displayName}</span>
          </a>
          <span className="topbar-divider" aria-hidden="true" />
          <a href={PROFILE_CONFIG.currentRepoUrl} className="repo-title" target="_blank" rel="noreferrer">
            {t.nav.repoTag}
          </a>
          <nav className="suite-links" aria-label="Engineering suite">
            {PROFILE_CONFIG.suiteLinks.map((link) => (
              <a
                key={link.id}
                href={link.url}
                className={`suite-link ${link.id === PROFILE_CONFIG.currentRepoId ? 'active' : ''}`}
              >
                {link.label}
              </a>
            ))}
          </nav>
        </div>

        <div className="topbar-right">
          <div className="segmented" role="group" aria-label="Language">
            {(['en', 'zh', 'ja'] as Locale[]).map((code) => (
              <button
                key={code}
                type="button"
                className={`seg-btn ${locale === code ? 'active' : ''}`}
                onClick={() => onLocaleChange(code)}
              >
                {code === 'en' ? 'EN' : code === 'zh' ? '中文' : '日本語'}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onToggleTheme}
            title={theme === 'light' ? t.nav.themeDark : t.nav.themeLight}
            aria-label={theme === 'light' ? t.nav.themeDark : t.nav.themeLight}
          >
            {theme === 'light' ? <Moon size={14} /> : <Sun size={14} />}
          </button>
        </div>
      </div>
    </header>
  );
}
