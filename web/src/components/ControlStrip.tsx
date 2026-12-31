import { Check, Copy, Info } from 'lucide-react';
import { useState } from 'react';
import {
  buildCliCommand,
  GPU_SPECS,
  MODEL_SPECS,
  type CalculationConfig,
  type GPUSpec,
  type ModelSpec,
  type Precision,
} from '../engine/kvPhysics';
import type { Translation } from '../i18n/translations';

interface ControlStripProps {
  config: CalculationConfig;
  model: ModelSpec;
  gpu: GPUSpec;
  onChange: (patch: Partial<CalculationConfig>) => void;
  t: Translation;
}

const TP_OPTIONS = [1, 2, 4, 8];
const PREC_OPTIONS: Precision[] = ['bf16', 'fp8', 'int8', 'int4'];

// Log-scale slider helpers for context length (512 .. 131072)
const CTX_MIN_LOG = Math.log2(512);
const CTX_MAX_LOG = Math.log2(131072);

function ctxToSlider(ctx: number): number {
  return ((Math.log2(Math.min(131072, Math.max(512, ctx))) - CTX_MIN_LOG) / (CTX_MAX_LOG - CTX_MIN_LOG)) * 100;
}

function sliderToCtx(val: number): number {
  const raw = Math.pow(2, CTX_MIN_LOG + (val / 100) * (CTX_MAX_LOG - CTX_MIN_LOG));
  // Snap cleanly to multiples of 256 / 512 / 1024
  if (raw < 2048) return Math.round(raw / 128) * 128;
  if (raw < 16384) return Math.round(raw / 512) * 512;
  return Math.round(raw / 1024) * 1024;
}

export function ControlStrip({ config, model, gpu, onChange, t }: ControlStripProps) {
  const [copied, setCopied] = useState(false);
  const cliCmd = buildCliCommand(config);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(cliCmd);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  return (
    <section className="section">
      <div className="panel">
        <div className="controls-grid">
          <div className="field">
            <label className="field-label" htmlFor="sel-model">
              {t.controls.model}
            </label>
            <select
              id="sel-model"
              value={config.modelId}
              onChange={(e) => onChange({ modelId: e.target.value })}
            >
              {MODEL_SPECS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.paramsB}B)
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label className="field-label" htmlFor="sel-gpu">
              {t.controls.gpu}
            </label>
            <select
              id="sel-gpu"
              value={config.gpuId}
              onChange={(e) => {
                const nextGpu = GPU_SPECS.find((g) => g.id === e.target.value);
                onChange({
                  gpuId: e.target.value,
                  hourlyCostUsd: nextGpu ? nextGpu.hourlyCostUsd : config.hourlyCostUsd,
                });
              }}
            >
              {GPU_SPECS.map((g) => (
                <option key={g.id} value={g.id}>
                  {g.name} ({g.memBandwidthGbps} GB/s)
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <span className="field-label">{t.controls.tp}</span>
            <div className="pill-group" role="group" aria-label={t.controls.tp}>
              {TP_OPTIONS.map((tp) => (
                <button
                  key={tp}
                  type="button"
                  className={`pill-btn ${config.tp === tp ? 'active' : ''}`}
                  onClick={() => onChange({ tp })}
                >
                  {tp}×
                </button>
              ))}
            </div>
          </div>

          <div className="field">
            <label className="field-label" htmlFor="inp-cost">
              {t.controls.hourlyCost}
            </label>
            <input
              id="inp-cost"
              type="number"
              min={0}
              max={50}
              step={0.05}
              value={config.hourlyCostUsd}
              onChange={(e) => onChange({ hourlyCostUsd: Math.max(0, Number(e.target.value) || 0) })}
            />
          </div>
        </div>

        <div className="controls-grid" style={{ marginTop: 14 }}>
          <div className="field" style={{ gridColumn: 'span 2' }}>
            <span className="field-label">
              <span>{t.controls.weightPrecision}</span>
              {config.weightPrecision === 'int4' && (
                <span className="field-value">g={config.int4GroupSize} (4.125 bpp)</span>
              )}
            </span>
            <div className="pill-group" role="group" aria-label={t.controls.weightPrecision}>
              {PREC_OPTIONS.map((p) => (
                <button
                  key={p}
                  type="button"
                  className={`pill-btn ${config.weightPrecision === p ? 'active' : ''}`}
                  onClick={() => onChange({ weightPrecision: p })}
                >
                  {p.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <div className="field" style={{ gridColumn: 'span 2' }}>
            <span className="field-label">{t.controls.kvPrecision}</span>
            <div className="pill-group" role="group" aria-label={t.controls.kvPrecision}>
              {PREC_OPTIONS.map((p) => (
                <button
                  key={p}
                  type="button"
                  className={`pill-btn ${config.kvPrecision === p ? 'active' : ''}`}
                  onClick={() => onChange({ kvPrecision: p })}
                >
                  {p.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="controls-sliders">
          <div className="field">
            <label className="field-label" htmlFor="rng-ctx">
              <span>{t.controls.contextLength}</span>
              <span className="field-value">{config.contextLength.toLocaleString()} tok</span>
            </label>
            <input
              id="rng-ctx"
              type="range"
              min={0}
              max={100}
              step={0.5}
              value={ctxToSlider(config.contextLength)}
              onChange={(e) => onChange({ contextLength: sliderToCtx(Number(e.target.value)) })}
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor="rng-batch">
              <span>{t.controls.batchSize}</span>
              <span className="field-value">{config.batchSize}</span>
            </label>
            <input
              id="rng-batch"
              type="range"
              min={1}
              max={128}
              step={1}
              value={config.batchSize}
              onChange={(e) => onChange({ batchSize: Number(e.target.value) })}
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor="rng-mfu">
              <span>{t.controls.mfu}</span>
              <span className="field-value">{Math.round(config.mfu * 100)}%</span>
            </label>
            <input
              id="rng-mfu"
              type="range"
              min={20}
              max={90}
              step={1}
              value={Math.round(config.mfu * 100)}
              onChange={(e) => onChange({ mfu: Number(e.target.value) / 100 })}
            />
          </div>

          <div className="field">
            <label className="field-label" htmlFor="rng-bw">
              <span>{t.controls.bwUtil}</span>
              <span className="field-value">{Math.round(config.bwUtil * 100)}%</span>
            </label>
            <input
              id="rng-bw"
              type="range"
              min={25}
              max={95}
              step={1}
              value={Math.round(config.bwUtil * 100)}
              onChange={(e) => onChange({ bwUtil: Number(e.target.value) / 100 })}
            />
          </div>
        </div>

        {(model.attentionType === 'mla' ||
          model.id.startsWith('gemma-2') ||
          (!gpu.nativeFp8 && config.weightPrecision === 'fp8') ||
          gpu.id === 'm4-max-128gb') && (
          <div className="note-strip">
            {!gpu.nativeFp8 && config.weightPrecision === 'fp8' && (
              <div className="note-item">
                <Info size={13} />
                <span>{t.controls.noNativeFp8}</span>
              </div>
            )}
            {model.attentionType === 'mla' && (
              <div className="note-item info">
                <Info size={13} />
                <span>{t.controls.mlaNote}</span>
              </div>
            )}
            {model.id.startsWith('gemma-2') && (
              <div className="note-item info">
                <Info size={13} />
                <span>{t.controls.gemmaNote}</span>
              </div>
            )}
            {gpu.id === 'm4-max-128gb' && (
              <div className="note-item info">
                <Info size={13} />
                <span>{t.controls.m4Note}</span>
              </div>
            )}
          </div>
        )}

        <div className="cli-bar">
          <div className="cli-code" title={t.controls.cliLabel}>
            {cliCmd}
          </div>
          <button type="button" className="btn" onClick={handleCopy}>
            {copied ? <Check size={13} /> : <Copy size={13} />}
            <span>{copied ? t.controls.copied : t.controls.copy}</span>
          </button>
        </div>
      </div>
    </section>
  );
}
