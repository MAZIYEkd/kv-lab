import { useState } from 'react';
import type { CalculationResult } from '../engine/kvPhysics';
import type { Translation } from '../i18n/translations';

interface RooflineChartProps {
  result: CalculationResult;
  tp: number;
  t: Translation;
}

const W = 820;
const H = 340;
const PAD = { top: 28, right: 28, bottom: 48, left: 68 };
const PLOT_W = W - PAD.left - PAD.right;
const PLOT_H = H - PAD.top - PAD.bottom;

const X_MIN = 0.5;
const X_MAX = 200000;
const X_TICKS = [1, 10, 100, 1000, 10000, 100000];

function logScale(val: number, min: number, max: number, span: number): number {
  const clamped = Math.min(max, Math.max(min, val));
  return ((Math.log10(clamped) - Math.log10(min)) / (Math.log10(max) - Math.log10(min))) * span;
}

function invLogScale(px: number, min: number, max: number, span: number): number {
  const frac = Math.min(1, Math.max(0, px / span));
  return Math.pow(10, Math.log10(min) + frac * (Math.log10(max) - Math.log10(min)));
}

function fmtCompact(v: number): string {
  if (v >= 10000) return `${(v / 1000).toFixed(0)}k`;
  if (v >= 1000) return `${(v / 1000).toFixed(v % 1000 === 0 ? 0 : 1)}k`;
  if (v >= 10) return v.toFixed(0);
  return v.toFixed(1);
}

export function RooflineChart({ result, tp, t }: RooflineChartProps) {
  const [hoverAi, setHoverAi] = useState<number | null>(null);

  const nominalPeakTf = result.peakTflopsPerGpu * tp;
  const nominalBwGbps = result.memBwGbpsPerGpu * tp; // GB/s == TB/s * 1000
  const effPeakTf = result.effTflopsTotal;
  const effBwGbps = result.effBwGbpsTotal;

  // Dynamic Y axis spanning comfortably around nominal peak
  const yMax = Math.pow(10, Math.ceil(Math.log10(nominalPeakTf * 1.6)));
  const yMin = Math.max(0.1, Math.pow(10, Math.floor(Math.log10(nominalBwGbps / 1000) - 0.5)));

  const yTicks: number[] = [];
  let tick = Math.pow(10, Math.ceil(Math.log10(yMin)));
  while (tick <= yMax) {
    yTicks.push(tick);
    tick *= 10;
  }

  const xOf = (ai: number) => PAD.left + logScale(ai, X_MIN, X_MAX, PLOT_W);
  const yOf = (tf: number) => PAD.top + PLOT_H - logScale(tf, yMin, yMax, PLOT_H);

  // TFLOPS = min(peakTf, ai * bw_TBps) where bw_TBps = bwGbps / 1000
  const roofTf = (ai: number, peakTf: number, bwGbps: number) =>
    Math.min(peakTf, (ai * bwGbps) / 1000);

  const buildPath = (peakTf: number, bwGbps: number) => {
    const ridge = (peakTf * 1000) / bwGbps;
    const pts = [X_MIN, Math.min(ridge, X_MAX), X_MAX];
    return pts
      .map((x, idx) => `${idx === 0 ? 'M' : 'L'} ${xOf(x).toFixed(2)} ${yOf(roofTf(x, peakTf, bwGbps)).toFixed(2)}`)
      .join(' ');
  };

  const nominalPath = buildPath(nominalPeakTf, nominalBwGbps);
  const effectivePath = buildPath(effPeakTf, effBwGbps);

  const decodeTf = roofTf(result.decodeAi, effPeakTf, effBwGbps);
  const prefillTf = roofTf(result.prefillAi, effPeakTf, effBwGbps);
  const ridgeX = xOf(result.effectiveRidgePoint);
  const ridgeY = yOf(effPeakTf);

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * W;
    const plotX = svgX - PAD.left;
    if (plotX < 0 || plotX > PLOT_W) {
      setHoverAi(null);
      return;
    }
    setHoverAi(invLogScale(plotX, X_MIN, X_MAX, PLOT_W));
  };

  return (
    <section className="section">
      <div className="section-header">
        <h2 className="section-title">{t.roofline.sectionTitle}</h2>
        <p className="section-desc">{t.roofline.sectionDesc}</p>
      </div>

      <div className="panel-plain">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="roofline-svg"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverAi(null)}
          role="img"
          aria-label="Log-log roofline plot"
        >
          {/* Grid lines */}
          {X_TICKS.map((xt) => {
            const x = xOf(xt);
            return (
              <g key={`xg-${xt}`}>
                <line x1={x} y1={PAD.top} x2={x} y2={PAD.top + PLOT_H} stroke="var(--border)" strokeWidth={1} />
                <text
                  x={x}
                  y={PAD.top + PLOT_H + 18}
                  textAnchor="middle"
                  fontSize={11}
                  fontFamily="var(--font-mono)"
                  fill="var(--ink-subtle)"
                >
                  {fmtCompact(xt)}
                </text>
              </g>
            );
          })}
          {yTicks.map((yt) => {
            const y = yOf(yt);
            return (
              <g key={`yg-${yt}`}>
                <line x1={PAD.left} y1={y} x2={PAD.left + PLOT_W} y2={y} stroke="var(--border)" strokeWidth={1} />
                <text
                  x={PAD.left - 10}
                  y={y + 4}
                  textAnchor="end"
                  fontSize={11}
                  fontFamily="var(--font-mono)"
                  fill="var(--ink-subtle)"
                >
                  {fmtCompact(yt)}
                </text>
              </g>
            );
          })}

          {/* Axes border */}
          <rect
            x={PAD.left}
            y={PAD.top}
            width={PLOT_W}
            height={PLOT_H}
            fill="none"
            stroke="var(--border-hover)"
            strokeWidth={1}
          />

          {/* Shaded memory-bound region */}
          <rect
            x={PAD.left}
            y={PAD.top}
            width={Math.max(0, Math.min(PLOT_W, ridgeX - PAD.left))}
            height={PLOT_H}
            fill="var(--bg-subtle)"
            opacity={0.75}
          />

          {/* Effective ridge vertical line */}
          <line
            x1={ridgeX}
            y1={PAD.top}
            x2={ridgeX}
            y2={PAD.top + PLOT_H}
            stroke="var(--ink-faint)"
            strokeDasharray="4 4"
            strokeWidth={1}
          />
          <text
            x={ridgeX}
            y={PAD.top - 8}
            textAnchor="middle"
            fontSize={10.5}
            fontFamily="var(--font-mono)"
            fill="var(--ink-subtle)"
          >
            {t.roofline.ridgePoint} {result.effectiveRidgePoint.toFixed(0)} FLOP/B
          </text>

          {/* Nominal datasheet roof (dashed faint) */}
          <path d={nominalPath} fill="none" stroke="var(--ink-faint)" strokeWidth={1.5} strokeDasharray="5 4" />

          {/* Effective achievable roof (solid ink) */}
          <path d={effectivePath} fill="none" stroke="var(--ink)" strokeWidth={2.2} />

          {/* Ridge dot */}
          <circle cx={ridgeX} cy={ridgeY} r={3.5} fill="var(--bg)" stroke="var(--ink)" strokeWidth={1.5} />

          {/* Hover crosshair */}
          {hoverAi !== null && (() => {
            const hx = xOf(hoverAi);
            const hTf = roofTf(hoverAi, effPeakTf, effBwGbps);
            const hy = yOf(hTf);
            const labelLeft = hx > W - 200;
            return (
              <g pointerEvents="none">
                <line x1={hx} y1={PAD.top} x2={hx} y2={PAD.top + PLOT_H} stroke="var(--border-active)" strokeWidth={1} opacity={0.4} />
                <line x1={PAD.left} y1={hy} x2={PAD.left + PLOT_W} y2={hy} stroke="var(--border-active)" strokeWidth={1} opacity={0.4} />
                <circle cx={hx} cy={hy} r={4} fill="var(--ink)" />
                <rect
                  x={labelLeft ? hx - 146 : hx + 10}
                  y={Math.max(PAD.top + 4, hy - 36)}
                  width={136}
                  height={32}
                  rx={4}
                  fill="var(--bg)"
                  stroke="var(--border-active)"
                  strokeWidth={1}
                />
                <text
                  x={labelLeft ? hx - 138 : hx + 18}
                  y={Math.max(PAD.top + 17, hy - 23)}
                  fontSize={10.5}
                  fontFamily="var(--font-mono)"
                  fill="var(--ink)"
                >
                  {t.roofline.hoverLabel}: {hoverAi >= 100 ? hoverAi.toFixed(0) : hoverAi.toFixed(1)} FLOP/B
                </text>
                <text
                  x={labelLeft ? hx - 138 : hx + 18}
                  y={Math.max(PAD.top + 30, hy - 10)}
                  fontSize={10.5}
                  fontFamily="var(--font-mono)"
                  fill="var(--ink-muted)"
                >
                  {t.roofline.ceilLabel}: {hTf >= 100 ? hTf.toFixed(0) : hTf.toFixed(1)} TF
                </text>
              </g>
            );
          })()}

          {/* Decode point */}
          <g>
            <circle cx={xOf(result.decodeAi)} cy={yOf(decodeTf)} r={6.5} fill="var(--ochre)" stroke="var(--bg)" strokeWidth={2} />
            <text
              x={xOf(result.decodeAi) + 10}
              y={Math.min(PAD.top + PLOT_H - 10, yOf(decodeTf) + 4)}
              fontSize={11.5}
              fontWeight={600}
              fontFamily="var(--font-mono)"
              fill="var(--ochre)"
            >
              {t.roofline.decode} ({result.decodeAi.toFixed(1)})
            </text>
          </g>

          {/* Prefill point */}
          <g>
            <circle cx={xOf(result.prefillAi)} cy={yOf(prefillTf)} r={6.5} fill="var(--blue)" stroke="var(--bg)" strokeWidth={2} />
            <text
              x={xOf(result.prefillAi) > W - 180 ? xOf(result.prefillAi) - 10 : xOf(result.prefillAi) + 10}
              y={Math.max(PAD.top + 18, yOf(prefillTf) + 18)}
              textAnchor={xOf(result.prefillAi) > W - 180 ? 'end' : 'start'}
              fontSize={11.5}
              fontWeight={600}
              fontFamily="var(--font-mono)"
              fill="var(--blue)"
            >
              {t.roofline.prefill} ({result.prefillAi >= 1000 ? `${(result.prefillAi / 1000).toFixed(1)}k` : result.prefillAi.toFixed(0)})
            </text>
          </g>

          {/* Axis labels */}
          <text
            x={PAD.left + PLOT_W / 2}
            y={H - 10}
            textAnchor="middle"
            fontSize={12}
            fill="var(--ink-muted)"
          >
            {t.roofline.xAxis}
          </text>
          <text
            x={18}
            y={PAD.top + PLOT_H / 2}
            textAnchor="middle"
            fontSize={12}
            fill="var(--ink-muted)"
            transform={`rotate(-90 18 ${PAD.top + PLOT_H / 2})`}
          >
            {t.roofline.yAxis}
          </text>
        </svg>

        <div className="roofline-footer">
          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap' }}>
            <span className="legend-item">
              <span style={{ width: 16, height: 2, background: 'var(--ink)', display: 'inline-block' }} />
              {t.roofline.effectiveRoof}
            </span>
            <span className="legend-item">
              <span style={{ width: 16, height: 0, borderTop: '2px dashed var(--ink-faint)', display: 'inline-block' }} />
              {t.roofline.nominalRoof}
            </span>
            <span className="legend-item">
              <span style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--ochre)', display: 'inline-block' }} />
              {t.roofline.decode}
            </span>
            <span className="legend-item">
              <span style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--blue)', display: 'inline-block' }} />
              {t.roofline.prefill}
            </span>
          </div>
          <span className="mono" style={{ fontSize: 11.5 }}>
            {result.model.isMoe
              ? `${t.roofline.activeExperts}: ${(result.activeWeightFraction * 100).toFixed(1)}%`
              : t.roofline.hint}
          </span>
        </div>
      </div>
    </section>
  );
}
