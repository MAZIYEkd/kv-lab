import {
  effectiveBytesPerElem,
  formatBytes,
  mhaBaselineKvBytesPerToken,
  type CalculationConfig,
  type ModelSpec,
} from '../engine/kvPhysics';
import type { Translation } from '../i18n/translations';

interface AttentionDiagramProps {
  model: ModelSpec;
  config: CalculationConfig;
  t: Translation;
}

function HeadPattern({ kind }: { kind: 'mha' | 'gqa' | 'mqa' | 'mla' }) {
  const qXs = [16, 40, 64, 88, 112, 136, 160, 184];
  const kvNodes =
    kind === 'mha'
      ? qXs
      : kind === 'gqa'
        ? [52, 148]
        : [100];

  const kvForQ = (idx: number) => {
    if (kind === 'mha') return kvNodes[idx];
    if (kind === 'gqa') return idx < 4 ? kvNodes[0] : kvNodes[1];
    return kvNodes[0];
  };

  return (
    <svg viewBox="0 0 200 72" width="100%" height={72} aria-hidden="true">
      {/* Connectors */}
      {qXs.map((qx, i) => (
        <line
          key={`l-${i}`}
          x1={qx}
          y1={20}
          x2={kvForQ(i)}
          y2={50}
          stroke="var(--ink-faint)"
          strokeWidth={1}
        />
      ))}

      {/* Query heads */}
      {qXs.map((qx, i) => (
        <circle key={`q-${i}`} cx={qx} cy={16} r={5} fill="var(--bg)" stroke="var(--ink)" strokeWidth={1.5} />
      ))}

      {/* KV heads / latent */}
      {kind === 'mla' ? (
        <g>
          <rect x={68} y={44} width={64} height={18} rx={4} fill="var(--ink)" />
          <text x={100} y={56} textAnchor="middle" fontSize={9.5} fontFamily="var(--font-mono)" fill="var(--bg)">
            c_KV + k_R
          </text>
        </g>
      ) : (
        kvNodes.map((kx, i) => (
          <rect
            key={`kv-${i}`}
            x={kx - 7}
            y={46}
            width={14}
            height={14}
            rx={3}
            fill="var(--ink)"
          />
        ))
      )}

      <text x={2} y={19} fontSize={8.5} fontFamily="var(--font-mono)" fill="var(--ink-faint)">
        Q
      </text>
      <text x={2} y={56} fontSize={8.5} fontFamily="var(--font-mono)" fill="var(--ink-faint)">
        {kind === 'mla' ? 'z' : 'KV'}
      </text>
    </svg>
  );
}

export function AttentionDiagram({ model, config, t }: AttentionDiagramProps) {
  const b = effectiveBytesPerElem(config.kvPrecision, config.int4GroupSize);
  const mhaB = mhaBaselineKvBytesPerToken(model, config.kvPrecision, config.int4GroupSize);
  const mqaB = 2 * model.nLayers * 1 * model.headDim * b;
  const gqaHeads = model.attentionType === 'mla' ? 8 : model.nKvHeads;
  const gqaB = 2 * model.nLayers * gqaHeads * model.headDim * b;
  // DeepSeek-V3 style MLA latent ratio for illustrative comparison on non-MLA models
  const mlaB =
    model.attentionType === 'mla'
      ? (model.kvLoraRank + model.qkRopeHeadDim) * model.nLayers * b
      : (512 + 64) * model.nLayers * b;

  const isMla = model.attentionType === 'mla';

  const rows = [
    { key: 'mha', label: 'MHA', bytes: mhaB, active: model.attentionType === 'mha' },
    {
      key: 'gqa',
      label: isMla ? 'GQA-8' : `GQA-${Math.max(1, model.nQHeads / model.nKvHeads)}`,
      bytes: gqaB,
      active: model.attentionType === 'gqa',
    },
    { key: 'mqa', label: 'MQA', bytes: mqaB, active: model.attentionType === 'mqa' },
    { key: 'mla', label: 'MLA', bytes: mlaB, active: isMla },
  ];

  const maxBytes = Math.max(...rows.map((r) => r.bytes));

  const cards = [
    { id: 'mha' as const, title: t.attention.mhaTitle, sub: t.attention.mhaSub },
    { id: 'gqa' as const, title: t.attention.gqaTitle, sub: t.attention.gqaSub },
    { id: 'mqa' as const, title: t.attention.mqaTitle, sub: t.attention.mqaSub },
    { id: 'mla' as const, title: t.attention.mlaTitle, sub: t.attention.mlaSub },
  ];

  return (
    <section className="section">
      <div className="section-header">
        <h2 className="section-title">{t.attention.sectionTitle}</h2>
        <p className="section-desc">{t.attention.sectionDesc}</p>
      </div>

      <div className="attn-cards">
        {cards.map((c) => {
          const active = model.attentionType === c.id;
          return (
            <div key={c.id} className={`attn-card ${active ? 'highlight' : ''}`}>
              <div className="attn-card-title">
                <span>{c.title}</span>
                {active && <span className="badge sage">ACTIVE</span>}
              </div>
              <div className="attn-card-sub">{c.sub}</div>
              <HeadPattern kind={c.id} />
            </div>
          );
        })}
      </div>

      <div className="panel" style={{ marginTop: 14 }}>
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            fontSize: 12.5,
            fontWeight: 500,
            color: 'var(--ink-2)',
            marginBottom: 4,
            flexWrap: 'wrap',
            gap: 8,
          }}
        >
          <span>
            {t.attention.comparisonTitle} — {model.name}
          </span>
          <span className="mono" style={{ color: 'var(--ink-subtle)', fontSize: 11.5 }}>
            {t.attention.bytesPerTok} / {t.attention.totalKvForCtx}
          </span>
        </div>

        <div className="attn-bar-list">
          {rows.map((r) => {
            const pct = Math.max(1.5, (r.bytes / maxBytes) * 100);
            const totalGib = (r.bytes * config.contextLength * config.batchSize) / 1024 ** 3;
            return (
              <div key={r.key} className="attn-bar-row">
                <div className="attn-bar-name">{r.label}</div>
                <div className="attn-bar-track">
                  <div className={`attn-bar-fill ${r.active ? 'active' : ''}`} style={{ width: `${pct}%` }} />
                </div>
                <div className="attn-bar-val">
                  {formatBytes(r.bytes)} · {totalGib.toFixed(2)} GiB
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
