import { useCallback, useRef } from 'react';

interface RotaryDialProps {
  label: string;
  description: string;
  value: number; // 0..100
  defaultValue?: number;
  accent?: string;
  enabled?: boolean;
  onChange: (value: number) => void;
  onToggle?: (enabled: boolean) => void;
}

const RADIUS = 44;
const STROKE = 6.5;
const START_ANGLE = 135; // degrees
const SWEEP = 270; // degrees

function polarToCartesian(cx: number, cy: number, r: number, deg: number) {
  const rad = ((deg - 90) * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function describeArc(cx: number, cy: number, r: number, startAngle: number, endAngle: number) {
  const start = polarToCartesian(cx, cy, r, endAngle);
  const end = polarToCartesian(cx, cy, r, startAngle);
  const largeArc = endAngle - startAngle <= 180 ? '0' : '1';
  return `M ${start.x} ${start.y} A ${r} ${r} 0 ${largeArc} 0 ${end.x} ${end.y}`;
}

export function RotaryDial({
  label,
  description,
  value,
  defaultValue = 50,
  accent = '#38BDF8',
  enabled = true,
  onChange,
  onToggle,
}: RotaryDialProps) {
  const dragRef = useRef<{ startY: number; startVal: number } | null>(null);
  const clamped = Math.max(0, Math.min(100, value));
  const endAngle = START_ANGLE + (clamped / 100) * SWEEP;
  const thumbPos = polarToCartesian(60, 60, RADIUS, endAngle);

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      dragRef.current = { startY: e.clientY, startVal: clamped };
    },
    [clamped],
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!dragRef.current) return;
      const dy = dragRef.current.startY - e.clientY;
      const next = Math.max(0, Math.min(100, Math.round(dragRef.current.startVal + dy * 0.65)));
      onChange(next);
    },
    [onChange],
  );

  const handlePointerUp = useCallback(() => {
    dragRef.current = null;
  }, []);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {
        e.preventDefault();
        onChange(Math.min(100, clamped + 5));
      } else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {
        e.preventDefault();
        onChange(Math.max(0, clamped - 5));
      }
    },
    [clamped, onChange],
  );

  const trackPath = describeArc(60, 60, RADIUS, START_ANGLE, START_ANGLE + SWEEP);
  const valuePath = clamped > 0 ? describeArc(60, 60, RADIUS, START_ANGLE, Math.max(START_ANGLE + 1, endAngle)) : '';

  return (
    <div
      className={`group rounded-2xl border p-5 transition-all duration-200 flex flex-col items-center text-center select-none ${
        enabled
          ? 'bg-[#101521] border-[#1F2940] hover:border-[#2F3E5E]'
          : 'bg-[#0C1018] border-[#171E2E] opacity-65'
      }`}
    >
      <div className="w-full flex items-center justify-between mb-2">
        <span className="text-xs font-medium text-slate-400">{label}</span>
        {onToggle && (
          <button
            type="button"
            onClick={() => onToggle(!enabled)}
            aria-label={`Toggle ${label}`}
            className={`w-9 h-5 rounded-full transition-colors p-0.5 cursor-pointer flex items-center ${
              enabled ? 'bg-[#38BDF8]' : 'bg-[#1E273A]'
            }`}
          >
            <span
              className={`w-4 h-4 rounded-full bg-white transition-transform duration-150 ${
                enabled ? 'translate-x-4' : 'translate-x-0'
              }`}
            />
          </button>
        )}
      </div>

      <div
        role="slider"
        tabIndex={0}
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={clamped}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onDoubleClick={() => onChange(defaultValue)}
        onKeyDown={handleKeyDown}
        className="relative w-[124px] h-[124px] cursor-ns-resize focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/60 rounded-full"
      >
        <svg viewBox="0 0 120 120" className="w-full h-full overflow-visible">
          {/* Subtle inner disc */}
          <circle cx="60" cy="60" r="34" fill="#0B0F18" stroke="#1A2234" strokeWidth="1" />

          {/* Inactive arc track */}
          <path
            d={trackPath}
            fill="none"
            stroke="#1E273A"
            strokeWidth={STROKE}
            strokeLinecap="round"
          />

          {/* Active arc value */}
          {enabled && valuePath && (
            <path
              d={valuePath}
              fill="none"
              stroke={accent}
              strokeWidth={STROKE}
              strokeLinecap="round"
              style={{ filter: `drop-shadow(0 0 6px ${accent}66)` }}
            />
          )}

          {/* Thumb indicator */}
          {enabled && (
            <circle
              cx={thumbPos.x}
              cy={thumbPos.y}
              r="5.5"
              fill="#F8FAFC"
              stroke={accent}
              strokeWidth="2.5"
            />
          )}
        </svg>

        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
          <span className="font-display text-2xl font-semibold text-slate-100 tabular-nums leading-none">
            {enabled ? clamped : 'Off'}
          </span>
          {enabled && (
            <span className="mt-1 text-[10px] font-mono text-slate-400">percent</span>
          )}
        </div>
      </div>

      <p className="mt-2 text-xs text-slate-400 leading-snug max-w-[160px]">{description}</p>
    </div>
  );
}
