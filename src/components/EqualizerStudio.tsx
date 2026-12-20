import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import {
  EQ_BANDS_HZ,
  EQ_BAND_LABELS,
  HPF_CUTOFF_HZ,
  PROFILES,
  computeHighpassCoeffs,
  computePeakingCoeffs,
  evalBiquadMagnitudeDb,
} from '../dsp/profiles';
import type { LiveTelemetry } from '../dsp/audioEngine';

interface EqualizerStudioProps {
  telemetryRef: React.MutableRefObject<LiveTelemetry>;
  blendedEqDb: number[];
  userOffsets: number[];
  bypass: boolean;
  onUpdateOffset: (index: number, value: number) => void;
  onResetOffsets: () => void;
  onApplyProfilePreset: (profileIndex: number) => void;
  activeProfileIndex: number;
}

const DB_MIN = -12;
const DB_MAX = 12;

export function EqualizerStudio({
  telemetryRef,
  blendedEqDb,
  userOffsets,
  bypass,
  onUpdateOffset,
  onResetOffsets,
  onApplyProfilePreset,
  activeProfileIndex,
}: EqualizerStudioProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);

  const width = 920;
  const height = 270;
  const padL = 44;
  const padR = 26;
  const padT = 24;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const minHz = 25;
  const maxHz = 20000;
  const logMin = Math.log10(minHz);
  const logMax = Math.log10(maxHz);

  const freqToX = useCallback(
    (hz: number) => padL + ((Math.log10(hz) - logMin) / (logMax - logMin)) * plotW,
    [logMax, logMin, plotW],
  );
  const dbToY = useCallback(
    (db: number) => {
      const clamped = Math.max(DB_MIN, Math.min(DB_MAX, db));
      return padT + ((DB_MAX - clamped) / (DB_MAX - DB_MIN)) * plotH;
    },
    [plotH],
  );

  // Smooth glowing FFT backdrop inside the EQ stage
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    const draw = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const tw = Math.max(1, Math.floor(rect.width * dpr));
      const th = Math.max(1, Math.floor(rect.height * dpr));
      if (canvas.width !== tw || canvas.height !== th) {
        canvas.width = tw;
        canvas.height = th;
      }

      const cw = rect.width;
      const ch = rect.height;
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, cw, ch);

      const post = telemetryRef.current.postSpectrumDb;
      const grad = ctx.createLinearGradient(0, 0, 0, ch);
      grad.addColorStop(0, 'rgba(56, 189, 248, 0.22)');
      grad.addColorStop(1, 'rgba(56, 189, 248, 0)');

      ctx.beginPath();
      const leftPx = (padL / width) * cw;
      const usableW = (plotW / width) * cw;
      const bottomPx = ((padT + plotH) / height) * ch;
      ctx.moveTo(leftPx, bottomPx);
      for (let i = 0; i < 32; i++) {
        const x = leftPx + (i / 31) * usableW;
        const norm = Math.max(0, Math.min(1, (post[i] + 75) / 75));
        const y = bottomPx - norm * ((plotH / height) * ch * 0.85);
        ctx.lineTo(x, y);
      }
      ctx.lineTo(leftPx + usableW, bottomPx);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.restore();
      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [plotH, plotW, telemetryRef]);

  // Build SVG transfer curve path
  const { curvePath, fillPath } = useMemo(() => {
    const hpf = computeHighpassCoeffs(HPF_CUTOFF_HZ);
    const filters = EQ_BANDS_HZ.map((fc, idx) => computePeakingCoeffs(fc, blendedEqDb[idx] ?? 0));
    const samples = 120;
    const pts: Array<{ x: number; y: number }> = [];
    for (let i = 0; i <= samples; i++) {
      const t = i / samples;
      const hz = Math.pow(10, logMin + t * (logMax - logMin));
      let db = evalBiquadMagnitudeDb(hpf, hz);
      for (const f of filters) db += evalBiquadMagnitudeDb(f, hz);
      pts.push({ x: freqToX(hz), y: dbToY(db) });
    }
    const line = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
    const area = `${line} L ${pts[pts.length - 1].x.toFixed(1)} ${dbToY(0).toFixed(1)} L ${pts[0].x.toFixed(1)} ${dbToY(0).toFixed(1)} Z`;
    return { curvePath: line, fillPath: area };
  }, [blendedEqDb, dbToY, freqToX, logMax, logMin]);

  const handleSvgPointerMove = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      if (draggingIdx === null || !svgRef.current) return;
      const rect = svgRef.current.getBoundingClientRect();
      const relY = ((e.clientY - rect.top) / rect.height) * height;
      const desiredTotalDb = DB_MAX - ((relY - padT) / plotH) * (DB_MAX - DB_MIN);
      const baseDb = blendedEqDb[draggingIdx] - (userOffsets[draggingIdx] ?? 0);
      const newOffset = Math.max(-12, Math.min(12, Math.round((desiredTotalDb - baseDb) * 2) / 2));
      onUpdateOffset(draggingIdx, newOffset);
    },
    [blendedEqDb, draggingIdx, onUpdateOffset, plotH, userOffsets],
  );

  const stopDrag = useCallback(() => setDraggingIdx(null), []);

  return (
    <div className="space-y-6">
      {/* Preset Curve Chips */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {PROFILES.map((prof, idx) => (
            <button
              key={prof.id}
              onClick={() => onApplyProfilePreset(idx)}
              className={`px-3.5 py-2 text-xs font-medium rounded-full border transition-all cursor-pointer whitespace-nowrap ${
                idx === activeProfileIndex
                  ? 'bg-[#38BDF8]/15 border-[#38BDF8] text-[#38BDF8]'
                  : 'bg-[#101521] border-[#1F2940] text-slate-300 hover:border-[#33415C] hover:text-white'
              }`}
            >
              {prof.shortName}
            </button>
          ))}
        </div>

        <button
          onClick={onResetOffsets}
          className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-300 bg-[#101521] border border-[#1F2940] rounded-full hover:border-[#33415C] transition-colors cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          Reset Curve
        </button>
      </div>

      {/* Interactive Spline EQ Sculptor */}
      <div className="relative rounded-2xl border border-[#1F2940] bg-[#0B0F18] overflow-hidden p-2">
        <canvas
          ref={canvasRef}
          className="pointer-events-none absolute inset-0 w-full h-full"
        />
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          className="relative z-10 w-full h-[270px] sm:h-[310px] select-none touch-none"
          onPointerMove={handleSvgPointerMove}
          onPointerUp={stopDrag}
          onPointerLeave={stopDrag}
        >
          <defs>
            <linearGradient id="eqCurveFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={bypass ? '#64748B' : '#38BDF8'} stopOpacity="0.28" />
              <stop offset="100%" stopColor={bypass ? '#64748B' : '#818CF8'} stopOpacity="0.02" />
            </linearGradient>
          </defs>

          {/* Horizontal dB guidelines */}
          {[-12, -6, 0, 6, 12].map((db) => {
            const y = dbToY(db);
            return (
              <g key={db}>
                <line
                  x1={padL}
                  y1={y}
                  x2={padL + plotW}
                  y2={y}
                  stroke={db === 0 ? 'rgba(148,163,184,0.32)' : 'rgba(148,163,184,0.1)'}
                  strokeDasharray={db === 0 ? undefined : '4 5'}
                />
                <text
                  x={padL - 10}
                  y={y + 4}
                  fill="#64748B"
                  fontSize="11"
                  fontFamily="IBM Plex Mono, monospace"
                  textAnchor="end"
                >
                  {db > 0 ? `+${db}` : db}
                </text>
              </g>
            );
          })}

          {/* Vertical band stems & frequency labels */}
          {EQ_BANDS_HZ.map((hz, i) => {
            const x = freqToX(hz);
            return (
              <g key={hz}>
                <line x1={x} y1={padT} x2={x} y2={padT + plotH} stroke="rgba(148,163,184,0.08)" />
                <text
                  x={x}
                  y={height - 10}
                  fill="#94A3B8"
                  fontSize="11"
                  fontFamily="IBM Plex Mono, monospace"
                  textAnchor="middle"
                >
                  {EQ_BAND_LABELS[i]}
                </text>
              </g>
            );
          })}

          {/* Area fill & glowing curve */}
          <path d={fillPath} fill="url(#eqCurveFill)" />
          <path
            d={curvePath}
            fill="none"
            stroke={bypass ? '#64748B' : '#38BDF8'}
            strokeWidth="3"
            strokeLinecap="round"
            style={bypass ? undefined : { filter: 'drop-shadow(0 0 8px rgba(56, 189, 248, 0.45))' }}
          />

          {/* Draggable EQ nodes */}
          {EQ_BANDS_HZ.map((hz, i) => {
            const cx = freqToX(hz);
            const cy = dbToY(blendedEqDb[i] ?? 0);
            const active = draggingIdx === i;
            return (
              <g
                key={hz}
                className="cursor-ns-resize"
                onPointerDown={(e) => {
                  e.stopPropagation();
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setDraggingIdx(i);
                }}
              >
                <circle cx={cx} cy={cy} r={active ? 16 : 12} fill={bypass ? 'rgba(100,116,139,0.2)' : 'rgba(56,189,248,0.18)'} />
                <circle
                  cx={cx}
                  cy={cy}
                  r={active ? 7.5 : 6}
                  fill="#F8FAFC"
                  stroke={bypass ? '#64748B' : '#38BDF8'}
                  strokeWidth="2.5"
                />
                {active && (
                  <text
                    x={cx}
                    y={Math.max(16, cy - 18)}
                    fill="#F8FAFC"
                    fontSize="11"
                    fontFamily="IBM Plex Mono, monospace"
                    textAnchor="middle"
                  >
                    {blendedEqDb[i] >= 0 ? '+' : ''}
                    {blendedEqDb[i].toFixed(1)} dB
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Tactile 10-Band Trim Faders */}
      <div className="grid grid-cols-2 sm:grid-cols-5 lg:grid-cols-10 gap-3">
        {EQ_BAND_LABELS.map((label, idx) => {
          const val = blendedEqDb[idx] ?? 0;
          const off = userOffsets[idx] ?? 0;
          return (
            <div
              key={label}
              className="rounded-xl border border-[#1D2536] bg-[#101521] p-3 flex flex-col items-center gap-2"
            >
              <span className="text-[11px] font-mono text-slate-400">{label} Hz</span>
              <span className="font-display text-sm font-semibold tabular-nums text-[#38BDF8]">
                {val >= 0 ? `+${val.toFixed(1)}` : val.toFixed(1)}
              </span>
              <input
                type="range"
                min={-12}
                max={12}
                step={0.5}
                value={off}
                onChange={(e) => onUpdateOffset(idx, Number(e.target.value))}
                aria-label={`${label} Hz offset`}
                className="audio-fader"
              />
              <span className="text-[10px] font-mono text-slate-500 tabular-nums">
                trim {off >= 0 ? `+${off.toFixed(1)}` : off.toFixed(1)}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
