import { AlertTriangle, CheckCircle2 } from 'lucide-react';
import { formatBytes, type CalculationResult } from '../engine/kvPhysics';
import type { Translation } from '../i18n/translations';

interface MemoryBudgetProps {
  result: CalculationResult;
  hourlyCostUsd: number;
  t: Translation;
}

export function MemoryBudget({ result, hourlyCostUsd, t }: MemoryBudgetProps) {
  const cap = result.vramPerGpuGib;
  const scaleDenom = result.isOom ? result.usedGibPerGpu : cap;
  const wPct = (result.weightGibPerGpu / scaleDenom) * 100;
  const kvPct = (result.kvGibPerGpu / scaleDenom) * 100;
  const ovhPct = (result.overheadGibPerGpu / scaleDenom) * 100;

  return (
    <section className="section">
      <div className="section-header">
        <h2 className="section-title">{t.memory.sectionTitle}</h2>
        <p className="section-desc">{t.memory.sectionDesc}</p>
      </div>

      <div className="panel-plain">
        <div className="mem-header-row">
          <div>
            <span className="mem-big">{result.usedGibPerGpu.toFixed(2)}</span>
            <span className="mem-big-sub">
              / {cap.toFixed(0)} GiB ({result.utilizationPct.toFixed(1)}% {t.memory.usedOfCap})
            </span>
          </div>
          <span className={`badge ${result.isOom ? 'crimson' : 'sage'}`}>
            {result.isOom ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} />}
            <span>{result.isOom ? t.memory.oom : t.memory.fits}</span>
          </span>
        </div>

        <div className="mem-bar-track" role="img" aria-label="Per-GPU VRAM breakdown">
          <div className="mem-bar-seg weights" style={{ width: `${wPct}%` }} />
          <div className="mem-bar-seg kv" style={{ width: `${kvPct}%` }} />
          <div
            className={`mem-bar-seg ${result.isOom ? 'oom-fill' : 'overhead'}`}
            style={{ width: `${ovhPct}%` }}
          />
        </div>

        <div className="mem-legend">
          <span className="legend-item">
            <span className="swatch weights" />
            {t.memory.weights}: <strong className="mono">{result.weightGibPerGpu.toFixed(2)} GiB</strong>
          </span>
          <span className="legend-item">
            <span className="swatch kv" />
            {t.memory.kvCache}: <strong className="mono">{result.kvGibPerGpu.toFixed(2)} GiB</strong>
          </span>
          <span className="legend-item">
            <span className="swatch overhead" />
            {t.memory.overhead}: <strong className="mono">{result.overheadGibPerGpu.toFixed(2)} GiB</strong>
          </span>
          <span className="legend-item">
            <span className="swatch free" />
            {t.memory.free}:{' '}
            <strong
              className="mono"
              style={{ color: result.isOom ? 'var(--crimson)' : 'inherit' }}
            >
              {result.freeGibPerGpu >= 0 ? '+' : ''}
              {result.freeGibPerGpu.toFixed(2)} GiB
            </strong>
          </span>
        </div>

        <div className="bounds-row">
          <span>
            {t.memory.kvPerTok}: <strong>{formatBytes(result.kvBytesPerTokenTotal)}</strong> (
            {result.kvCompressionVsMha.toFixed(1)}× {t.memory.vsMha})
          </span>
          <span>
            {t.memory.maxBatch}: <strong>{result.maxBatchSize.toLocaleString()}</strong>
          </span>
          <span>
            {t.memory.maxCtx}: <strong>{result.maxContextLength.toLocaleString()} tok</strong>
          </span>
          {result.kvReplicationFactor > 1 && (
            <span style={{ color: 'var(--ochre)' }}>
              KV {result.kvReplicationFactor}× {t.memory.replicationNote}
            </span>
          )}
        </div>

        <div className="metrics-grid">
          <div className="metric-card">
            <div className="metric-label">
              <span>{t.memory.ttft}</span>
              <span className={`badge ${result.prefillBottleneck === 'COMPUTE_BOUND' ? 'blue' : 'ochre'}`}>
                {result.prefillBottleneck === 'COMPUTE_BOUND'
                  ? t.memory.computeBound
                  : t.memory.memoryBound}
              </span>
            </div>
            <div className="metric-value">
              {result.ttftMs >= 1000
                ? `${(result.ttftMs / 1000).toFixed(2)} s`
                : `${result.ttftMs.toFixed(1)} ms`}
            </div>
            <div className="metric-sub mono">
              AI {result.prefillAi >= 1000 ? `${(result.prefillAi / 1000).toFixed(1)}k` : result.prefillAi.toFixed(1)} FLOP/B
            </div>
          </div>

          <div className="metric-card">
            <div className="metric-label">
              <span>{t.memory.tpot}</span>
              <span className={`badge ${result.decodeBottleneck === 'COMPUTE_BOUND' ? 'blue' : 'ochre'}`}>
                {result.decodeBottleneck === 'COMPUTE_BOUND'
                  ? t.memory.computeBound
                  : t.memory.memoryBound}
              </span>
            </div>
            <div className="metric-value">{result.tpotMs.toFixed(2)} ms</div>
            <div className="metric-sub mono">
              AI {result.decodeAi.toFixed(1)} FLOP/B
            </div>
          </div>

          <div className="metric-card">
            <div className="metric-label">
              <span>{t.memory.throughput}</span>
            </div>
            <div className="metric-value">
              {result.tokensPerSec >= 1000
                ? `${result.tokensPerSec.toLocaleString(undefined, { maximumFractionDigits: 0 })}`
                : result.tokensPerSec.toFixed(1)}{' '}
              <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--ink-subtle)' }}>tok/s</span>
            </div>
            <div className="metric-sub mono">
              {result.effBwGbpsTotal.toFixed(0)} GB/s · {result.effTflopsTotal.toFixed(0)} TF
            </div>
          </div>

          <div className="metric-card">
            <div className="metric-label">
              <span>{t.memory.costPer1m}</span>
            </div>
            <div className="metric-value">
              ${result.costPer1mTokensUsd.toFixed(2)}
            </div>
            <div className="metric-sub mono">
              {hourlyCostUsd.toFixed(2)} $/hr/GPU
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
