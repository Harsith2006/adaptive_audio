import { useEffect, useRef } from 'react';
import type { LiveTelemetry } from '../dsp/audioEngine';

interface SpectrumCanvasProps {
  telemetryRef: React.MutableRefObject<LiveTelemetry>;
  bypass: boolean;
}

export function SpectrumCanvas({ telemetryRef, bypass }: SpectrumCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const bypassRef = useRef(bypass);
  bypassRef.current = bypass;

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

      const w = rect.width;
      const h = rect.height;
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      const data = telemetryRef.current;
      const n = 32;
      const gap = 4;
      const slotW = (w - gap * (n - 1)) / n;

      const postGrad = ctx.createLinearGradient(0, 0, 0, h);
      if (bypassRef.current) {
        postGrad.addColorStop(0, '#94A3B8');
        postGrad.addColorStop(1, '#334155');
      } else {
        postGrad.addColorStop(0, '#38BDF8');
        postGrad.addColorStop(0.55, '#6366F1');
        postGrad.addColorStop(1, '#1E293B');
      }

      for (let i = 0; i < n; i++) {
        const x = i * (slotW + gap);
        const preNorm = Math.max(0.03, (data.preSpectrumDb[i] + 75) / 75);
        const postNorm = Math.max(0.03, (data.postSpectrumDb[i] + 75) / 75);

        const preH = preNorm * h * 0.92;
        const postH = postNorm * h * 0.92;
        const r = Math.min(4, slotW * 0.4);

        // Pre-DSP ghost capsule behind
        ctx.fillStyle = 'rgba(148, 163, 184, 0.14)';
        ctx.beginPath();
        ctx.roundRect(x, h - preH, slotW, preH, r);
        ctx.fill();

        // Post-DSP glowing capsule
        ctx.fillStyle = postGrad;
        ctx.beginPath();
        ctx.roundRect(x, h - postH, slotW, postH, r);
        ctx.fill();
      }

      ctx.restore();
      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [telemetryRef]);

  return (
    <canvas
      ref={canvasRef}
      className="block w-full h-[140px]"
      aria-label="Modern 32-band live audio spectrum visualizer"
    />
  );
}
