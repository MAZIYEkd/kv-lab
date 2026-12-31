import { useEffect, useMemo, useState } from 'react';
import { AttentionDiagram } from './components/AttentionDiagram';
import { ControlStrip } from './components/ControlStrip';
import { MemoryBudget } from './components/MemoryBudget';
import { PagedVisualizer } from './components/PagedVisualizer';
import { RooflineChart } from './components/RooflineChart';
import { TopBar } from './components/TopBar';
import { PROFILE_CONFIG } from './config/profile.config';
import { calculate, getGpu, getModel, type CalculationConfig } from './engine/kvPhysics';
import { TRANSLATIONS, type Locale } from './i18n/translations';

const THEME_STORAGE_KEY = 'kv-lab-theme-v1';

export function App() {
  const [locale, setLocale] = useState<Locale>('en');
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    try {
      const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
      return saved === 'dark' ? 'dark' : 'light';
    } catch {
      return 'light';
    }
  });

  const [config, setConfig] = useState<CalculationConfig>({
    modelId: 'llama-3.1-70b',
    gpuId: 'h100-sxm-80gb',
    tp: 2,
    contextLength: 8192,
    batchSize: 8,
    weightPrecision: 'fp8',
    kvPrecision: 'fp8',
    int4GroupSize: 128,
    mfu: 0.55,
    bwUtil: 0.7,
    hourlyCostUsd: 3.0,
  });

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const t = TRANSLATIONS[locale];
  const model = useMemo(() => getModel(config.modelId), [config.modelId]);
  const gpu = useMemo(() => getGpu(config.gpuId), [config.gpuId]);
  const result = useMemo(() => calculate(config), [config]);

  const handlePatch = (patch: Partial<CalculationConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  };

  return (
    <>
      <TopBar
        locale={locale}
        onLocaleChange={setLocale}
        theme={theme}
        onToggleTheme={() => setTheme((prev) => (prev === 'light' ? 'dark' : 'light'))}
        t={t}
      />

      <main className="container">
        <header className="hero">
          <h1>{t.hero.title}</h1>
          <p className="hero-sub">{t.hero.subtitle}</p>
          <p className="hero-intro">{t.hero.intro}</p>
        </header>

        <ControlStrip config={config} model={model} gpu={gpu} onChange={handlePatch} t={t} />
        <MemoryBudget result={result} hourlyCostUsd={config.hourlyCostUsd} t={t} />
        <RooflineChart result={result} tp={config.tp} t={t} />
        <AttentionDiagram model={model} config={config} t={t} />
        <PagedVisualizer t={t} />

        <section className="section">
          <div className="section-header">
            <h2 className="section-title">{t.caveats.title}</h2>
          </div>

          <div className="formula-box">
            <div>KV/token (MHA/GQA/MQA) = 2 × n_layers × n_kv_heads × head_dim × bytes_per_elem</div>
            <div>KV/token (DeepSeek MLA) = (kv_lora_rank + qk_rope_head_dim) × n_layers × bytes_per_elem</div>
            <div>INT4 effective bytes/param = 0.5 + (2.0 / group_size)   [symmetric FP16 scale]</div>
            <div>Ridge point (FLOP/B) = (peak_FLOP/s × MFU) / (mem_BW × bw_util)</div>
            <div>Decode time (TPOT) = max(decode_FLOPs / eff_FLOP/s, decode_bytes / eff_BW)</div>
          </div>

          <div className="caveat-list">
            {t.caveats.items.map((item) => (
              <div key={item.heading} className="caveat-item">
                <h4>{item.heading}</h4>
                <p>{item.body}</p>
              </div>
            ))}
          </div>

          <footer className="footer">
            <div>
              {t.caveats.footerNote} ({PROFILE_CONFIG.affiliation})
            </div>
            <div className="footer-links">
              <a href={PROFILE_CONFIG.homeUrl}>Home</a>
              <a href={PROFILE_CONFIG.currentRepoUrl} target="_blank" rel="noreferrer">
                GitHub
              </a>
              <a href="https://maziyekd.github.io/trace-diff/">trace-diff</a>
              <a href="https://maziyekd.github.io/aegis-flow/">aegis-flow</a>
              <a href="https://maziyekd.github.io/prism-rag/">prism-rag</a>
              <a href="https://maziyekd.github.io/sentinel-eval/">sentinel-eval</a>
            </div>
          </footer>
        </section>
      </main>
    </>
  );
}

export default App;
