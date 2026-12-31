import { Pause, Play, Plus, RotateCcw, StepForward } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { PagedSimulation, type SimulationSnapshot } from '../engine/pagedSimulator';
import type { Translation } from '../i18n/translations';

interface PagedVisualizerProps {
  t: Translation;
}

function createSeededSim(): PagedSimulation {
  const sim = new PagedSimulation(512, 16);
  for (let i = 0; i < 4; i++) sim.addRequest();
  for (let i = 0; i < 6; i++) sim.step(8, true);
  return sim;
}

export function PagedVisualizer({ t }: PagedVisualizerProps) {
  const simRef = useRef<PagedSimulation | null>(null);
  if (!simRef.current) {
    simRef.current = createSeededSim();
  }
  const [snap, setSnap] = useState<SimulationSnapshot>(() => simRef.current!.snapshot());
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setSnap(simRef.current!.step(8, true));
    }, 650);
    return () => window.clearInterval(id);
  }, [playing]);

  const handleStep = () => setSnap(simRef.current!.step(8, true));
  const handleAdd = () => setSnap(simRef.current!.addRequest());
  const handleReset = () => {
    setPlaying(false);
    simRef.current = new PagedSimulation(512, 16);
    for (let i = 0; i < 4; i++) simRef.current.addRequest();
    setSnap(simRef.current.snapshot());
  };

  const c = snap.contiguous;
  const p = snap.paged;

  // Build free regions so we can visually separate unallocated contiguous tail from external gaps
  const largestGapRange = (() => {
    const segs = snap.contiguousSegments;
    let cursor = 0;
    let best: [number, number] = [0, 0];
    for (const s of segs) {
      if (s.start - cursor > best[1] - best[0]) {
        best = [cursor, s.start];
      }
      cursor = Math.max(cursor, s.start + s.reserved);
    }
    if (snap.poolTokens - cursor > best[1] - best[0]) {
      best = [cursor, snap.poolTokens];
    }
    return best;
  })();

  return (
    <section className="section">
      <div className="section-header">
        <h2 className="section-title">{t.paged.sectionTitle}</h2>
        <p className="section-desc">{t.paged.sectionDesc}</p>
      </div>

      <div className="panel">
        <div className="sim-toolbar">
          <div className="sim-buttons">
            <button type="button" className="btn primary" onClick={handleStep}>
              <StepForward size={13} />
              <span>{t.paged.step}</span>
            </button>
            <button type="button" className="btn" onClick={handleAdd}>
              <Plus size={13} />
              <span>{t.paged.addReq}</span>
            </button>
            <button type="button" className="btn" onClick={() => setPlaying((v) => !v)}>
              {playing ? <Pause size={13} /> : <Play size={13} />}
              <span>{playing ? t.paged.pause : t.paged.play}</span>
            </button>
            <button type="button" className="btn" onClick={handleReset}>
              <RotateCcw size={13} />
              <span>{t.paged.reset}</span>
            </button>
          </div>
          <div className="sim-meta">
            {t.paged.stepLabel} #{snap.step} · {snap.poolTokens} tok ({snap.poolTokens / snap.blockSize} × {snap.blockSize})
          </div>
        </div>

        <div className="sim-grid">
          {/* Contiguous reservation */}
          <div className="alloc-panel">
            <div className="alloc-head">
              <span className="alloc-title">{t.paged.contigTitle}</span>
              <span className="badge crimson">
                {t.paged.totalWaste}: {c.wastePct.toFixed(1)}%
              </span>
            </div>

            <div className="contig-track" role="img" aria-label="Contiguous KV pool">
              {/* Largest free hole painted neutral so smaller holes clearly read as hatched external gaps */}
              <div
                className="contig-free-bg"
                style={{
                  left: `${(largestGapRange[0] / snap.poolTokens) * 100}%`,
                  width: `${((largestGapRange[1] - largestGapRange[0]) / snap.poolTokens) * 100}%`,
                }}
              />
              {snap.contiguousSegments.map((seg) => (
                <div
                  key={seg.reqId}
                  className="contig-seg"
                  title={`Req #${seg.reqId}: used ${seg.used} / reserved ${seg.reserved} tok`}
                  style={{
                    left: `${(seg.start / snap.poolTokens) * 100}%`,
                    width: `${(seg.reserved / snap.poolTokens) * 100}%`,
                  }}
                >
                  <div
                    className="contig-seg-used"
                    style={{ width: `${(seg.used / seg.reserved) * 100}%` }}
                  />
                  {seg.reserved >= 48 && (
                    <span className="contig-seg-label">#{seg.reqId}</span>
                  )}
                </div>
              ))}
            </div>

            <div className="mem-legend" style={{ marginTop: 10 }}>
              <span className="legend-item">
                <span className="swatch weights" />
                {t.paged.used}
              </span>
              <span className="legend-item">
                <span className="swatch tail" />
                {t.paged.reservedTail}
              </span>
              <span className="legend-item">
                <span className="swatch gap" />
                {t.paged.externalGap}
              </span>
              <span className="legend-item">
                <span className="swatch free" />
                {t.paged.freeSlot}
              </span>
            </div>
          </div>

          {/* Paged block pool */}
          <div className="alloc-panel">
            <div className="alloc-head">
              <span className="alloc-title">{t.paged.pagedTitle}</span>
              <span className="badge sage">
                {t.paged.totalWaste}: {p.wastePct.toFixed(1)}% · {t.paged.externalWaste}: 0%
              </span>
            </div>

            <div className="paged-blocks-grid" role="img" aria-label="PagedAttention 16-token block pool">
              {snap.pagedBlockOwners.map((owner, idx) => {
                const used = snap.pagedBlockUsed[idx];
                const fillPct = (used / snap.blockSize) * 100;
                return (
                  <div
                    key={idx}
                    className={`paged-block ${owner !== null ? 'occupied' : ''}`}
                    title={
                      owner !== null
                        ? `Block ${idx}: Req #${owner} (${used}/${snap.blockSize} tok)`
                        : `Block ${idx}: Free`
                    }
                  >
                    {owner !== null && (
                      <div className="paged-block-fill" style={{ height: `${fillPct}%` }} />
                    )}
                    <span className="paged-block-label">
                      {owner !== null ? `#${owner}` : idx}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        <table className="data-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th className="num">Contiguous</th>
              <th className="num">Paged (16-tok)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>{t.paged.used}</td>
              <td className="num">{c.usedTokens} tok</td>
              <td className="num">{p.usedTokens} tok</td>
            </tr>
            <tr>
              <td>{t.paged.internalWaste}</td>
              <td className="num">
                {c.internalWastedTokens} tok ({c.internalFragPct.toFixed(1)}%)
              </td>
              <td className="num">
                {p.internalWastedTokens} tok ({p.internalFragPct.toFixed(1)}%)
              </td>
            </tr>
            <tr>
              <td>{t.paged.externalWaste}</td>
              <td className="num">
                {c.externalWastedTokens} tok ({c.externalFragPct.toFixed(1)}%)
              </td>
              <td className="num" style={{ color: 'var(--sage)', fontWeight: 600 }}>
                0 tok (0.0%)
              </td>
            </tr>
            <tr>
              <td>{t.paged.completed} / {t.paged.rejected}</td>
              <td className="num">
                {c.completedRequests} / {c.rejectedRequests}
              </td>
              <td className="num">
                {p.completedRequests} / {p.rejectedRequests}
              </td>
            </tr>
            <tr>
              <td>{t.paged.peakConcurrent}</td>
              <td className="num">{c.peakConcurrent}</td>
              <td className="num">{p.peakConcurrent}</td>
            </tr>
          </tbody>
        </table>

        <p style={{ fontSize: 12, color: 'var(--ink-subtle)', margin: '10px 0 0' }}>
          {t.paged.poolNote}
        </p>
      </div>
    </section>
  );
}
