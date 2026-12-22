import { useCallback, useRef } from 'react';

interface RotaryDialProps {
  label: string;
  description: string;
  value: number; // 0..100
  defaultValue?: number;
  accent?: string;
  enabled?: boolean;
  unitLabel?: string;
  onChange: (value: number) => void;
  onToggle?: (enabled: boolean) => void;
}

export function RotaryDial({
  label,
  description,
  value,
  defaultValue = 50,
  accent = '#38BDF8',
  enabled = true,
  unitLabel = '%',
  onChange,
  onToggle,
}: RotaryDialProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);
  const clamped = Math.max(0, Math.min(100, value));

  const updateFromClientX = useCallback(
    (clientX: number) => {
      const el = trackRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = (clientX - rect.left) / rect.width;
      const next = Math.max(0, Math.min(100, Math.round(ratio * 100)));
      onChange(next);
    },
    [onChange],
  );

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      draggingRef.current = true;
      updateFromClientX(e.clientX);
    },
    [updateFromClientX],
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!draggingRef.current) return;
      updateFromClientX(e.clientX);
    },
    [updateFromClientX],
  );

  const handlePointerUp = useCallback(() => {
    draggingRef.current = false;
  }, []);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
        e.preventDefault();
        onChange(Math.min(100, clamped + 5));
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
        e.preventDefault();
        onChange(Math.max(0, clamped - 5));
      } else if (e.key === 'Home') {
        e.preventDefault();
        onChange(0);
      } else if (e.key === 'End') {
        e.preventDefault();
        onChange(100);
      }
    },
    [clamped, onChange],
  );

  return (
    <div
      className={`group rounded-2xl border p-4 sm:p-5 transition-all duration-200 flex flex-col justify-between gap-3.5 select-none ${
        enabled
          ? 'bg-[#101521] border-[#1F2940] hover:border-[#2F3E5E]'
          : 'bg-[#0C1018] border-[#171E2E] opacity-65'
      }`}
    >
      {/* Header: Title, Readout Box & Toggle */}
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm font-medium text-slate-100 truncate">{label}</span>
        <div className="flex items-center gap-2.5 shrink-0">
          <span
            className="min-w-[46px] text-center font-mono text-xs font-semibold tabular-nums px-2 py-0.5 rounded-md border"
            style={
              enabled
                ? {
                    backgroundColor: `${accent}18`,
                    borderColor: `${accent}4D`,
                    color: '#F8FAFC',
                  }
                : {
                    backgroundColor: '#141A28',
                    borderColor: '#25314B',
                    color: '#64748B',
                  }
            }
          >
            {enabled ? `${clamped}${unitLabel}` : 'OFF'}
          </span>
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
      </div>

      {/* Box-style horizontal sliding bar */}
      <div
        ref={trackRef}
        role="slider"
        tabIndex={0}
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={clamped}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onDoubleClick={() => onChange(defaultValue)}
        onKeyDown={handleKeyDown}
        title="Drag or click to adjust · Double-click to reset"
        className="relative h-10 w-full rounded-xl bg-[#0A0E17] border border-[#1E273A] overflow-hidden cursor-ew-resize touch-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/60"
      >
        {/* Subtle studio scale ticks */}
        <div className="pointer-events-none absolute inset-0 flex justify-evenly items-center">
          <span className="h-3.5 w-px bg-white/10" />
          <span className="h-5 w-px bg-white/15" />
          <span className="h-3.5 w-px bg-white/10" />
        </div>

        {/* Active filled bar */}
        <div
          className="pointer-events-none absolute inset-y-0 left-0 rounded-l-[11px] transition-[width] duration-75"
          style={{
            width: `${clamped}%`,
            background: enabled
              ? `linear-gradient(90deg, ${accent}38 0%, ${accent}C8 100%)`
              : 'rgba(51, 65, 85, 0.25)',
            boxShadow: enabled && clamped > 0 ? `0 0 18px ${accent}33` : 'none',
          }}
        />

        {/* Crisp rectangular slider handle */}
        <div
          className="pointer-events-none absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2.5 h-6 rounded-sm transition-[left] duration-75"
          style={{
            left: `clamp(6px, ${clamped}%, calc(100% - 6px))`,
            backgroundColor: enabled ? '#F8FAFC' : '#64748B',
            border: `2px solid ${enabled ? accent : '#334155'}`,
            boxShadow: enabled ? `0 0 10px ${accent}80` : 'none',
          }}
        />
      </div>

      {/* Footer scale & concise description */}
      <div className="flex items-center justify-between gap-3">
        <p className="text-xs text-slate-400 leading-snug">{description}</p>
        <span className="text-[10px] font-mono text-slate-500 shrink-0 hidden sm:inline">
          0–100
        </span>
      </div>
    </div>
  );
}
