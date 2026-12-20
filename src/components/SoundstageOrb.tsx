import { useEffect, useRef } from 'react';
import type { LiveTelemetry } from '../dsp/audioEngine';

interface SoundstageOrbProps {
  telemetryRef: React.MutableRefObject<LiveTelemetry>;
  spatialWidth: number; // 0..1
  bassPunch: number; // 0..1
  vocalClarity: number; // 0..1
  crossfeed: boolean;
  bypass: boolean;
}

export function SoundstageOrb({
  telemetryRef,
  spatialWidth,
  bassPunch,
  vocalClarity,
  crossfeed,
  bypass,
}: SoundstageOrbProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const propsRef = useRef({ spatialWidth, bassPunch, vocalClarity, crossfeed, bypass });
  propsRef.current = { spatialWidth, bassPunch, vocalClarity, crossfeed, bypass };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let phase = 0;

    const render = () => {
      phase += 0.02;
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
      const cx = w * 0.5;
      const cy = h * 0.5;
      const maxR = Math.min(w, h) * 0.43;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      const { spatialWidth: sw, bassPunch: bp, vocalClarity: vc, crossfeed: cf, bypass: bpOn } =
        propsRef.current;
      const t = telemetryRef.current;

      // Measure live sub-bass & mid energy (normalized 0..1)
      let subSum = 0;
      for (let i = 0; i < 6; i++) subSum += (t.postSpectrumDb[i] + 75) / 75;
      const subEnergy = Math.max(0, Math.min(1, subSum / 6));

      let midSum = 0;
      for (let i = 10; i < 20; i++) midSum += (t.postSpectrumDb[i] + 75) / 75;
      const midEnergy = Math.max(0, Math.min(1, midSum / 10));

      // Ambient radial halo
      const bassR = maxR * (0.45 + bp * 0.35 + subEnergy * 0.22);
      const halo = ctx.createRadialGradient(cx, cy, 4, cx, cy, bassR);
      if (bpOn) {
        halo.addColorStop(0, 'rgba(100, 116, 139, 0.20)');
        halo.addColorStop(1, 'rgba(100, 116, 139, 0)');
      } else {
        halo.addColorStop(0, 'rgba(56, 189, 248, 0.28)');
        halo.addColorStop(0.55, 'rgba(99, 102, 241, 0.14)');
        halo.addColorStop(1, 'rgba(15, 19, 29, 0)');
      }
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(cx, cy, bassR, 0, Math.PI * 2);
      ctx.fill();

      // Concentric reference rings
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = 1;
      [0.35, 0.65, 0.94].forEach((frac) => {
        ctx.beginPath();
        ctx.arc(cx, cy, maxR * frac, 0, Math.PI * 2);
        ctx.stroke();
      });

      // Subtle axis crosshair
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
      ctx.beginPath();
      ctx.moveTo(cx - maxR, cy);
      ctx.lineTo(cx + maxR, cy);
      ctx.moveTo(cx, cy - maxR);
      ctx.lineTo(cx, cy + maxR);
      ctx.stroke();

      // Stereo Side Spread Arcs (Left & Right acoustic wings)
      const spreadSpan = (0.38 + sw * 0.56) * Math.PI * 0.5;
      const arcR = maxR * (0.68 + sw * 0.22 + midEnergy * 0.08);
      const wingColor = bpOn ? '#64748B' : '#38BDF8';
      ctx.strokeStyle = wingColor;
      ctx.lineWidth = 4;
      ctx.lineCap = 'round';

      // Left speaker wing
      ctx.beginPath();
      ctx.arc(cx, cy, arcR, Math.PI - spreadSpan, Math.PI + spreadSpan);
      ctx.stroke();

      // Right speaker wing
      ctx.beginPath();
      ctx.arc(cx, cy, arcR, -spreadSpan, spreadSpan);
      ctx.stroke();

      // Crossfeed soft bridge arc when enabled
      if (cf && !bpOn) {
        ctx.strokeStyle = 'rgba(129, 140, 248, 0.55)';
        ctx.lineWidth = 1.75;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.arc(cx, cy, maxR * 0.48, Math.PI * 1.15, Math.PI * 1.85);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Live rotating energy dots along outer ring (mirrors spatial shimmer)
      if (!bpOn) {
        const outerR = maxR * 0.94;
        const energyPts = 32;
        ctx.fillStyle = 'rgba(56, 189, 248, 0.55)';
        for (let i = 0; i < energyPts; i++) {
          const bandVal = Math.max(0, (t.postSpectrumDb[i] + 72) / 72);
          const angle = (i / energyPts) * Math.PI * 2 + phase * 0.12;
          const r = outerR + bandVal * 9;
          const x = cx + Math.cos(angle) * r;
          const y = cy + Math.sin(angle) * r;
          ctx.beginPath();
          ctx.arc(x, y, 1.4 + bandVal * 1.4, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Center Vocal Focus Core
      const coreR = maxR * (0.14 + vc * 0.09 + midEnergy * 0.05);
      ctx.fillStyle = bpOn ? '#334155' : '#0EA5E9';
      ctx.beginPath();
      ctx.arc(cx, cy, coreR, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#F8FAFC';
      ctx.beginPath();
      ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
      ctx.fill();

      // Clean cardinal labels
      ctx.font = '10px "DM Sans", sans-serif';
      ctx.fillStyle = '#94A3B8';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText('Front / Vocals', cx, cy - maxR - 6);
      ctx.textBaseline = 'top';
      ctx.fillText('Mono Bass <150 Hz', cx, cy + maxR + 6);
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText('L', cx - maxR - 8, cy);
      ctx.textAlign = 'left';
      ctx.fillText('R', cx + maxR + 8, cy);

      ctx.restore();
      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [telemetryRef]);

  return (
    <canvas
      ref={canvasRef}
      className="block w-full h-[250px] sm:h-[270px]"
      aria-label="Live stereo surround soundstage visualizer"
    />
  );
}
