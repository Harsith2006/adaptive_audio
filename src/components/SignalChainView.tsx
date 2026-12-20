import { ArrowRight } from 'lucide-react';

const STAGES = [
  {
    index: '01',
    title: 'VB-Cable Capture',
    spec: '48,000 Hz · 512 samples · float32',
    detail: 'Intercepts system stereo stream from "CABLE Output" using WASAPI low-latency callback and feeds an SPSC lock-free ring buffer.',
    file: 'main.py / check_devices.py',
  },
  {
    index: '02',
    title: 'Subsonic Protection & 10-Band EQ',
    spec: 'DF2T · 35 Hz HPF · Q2.30',
    detail: 'Persistent z1/z2 delay lines across blocks with per-block linear coefficient ramping to eliminate clicks during profile morphing.',
    file: 'dsp/biquad.py',
  },
  {
    index: '03',
    title: 'Harmonic Bass Synthesizer',
    spec: 'LR4 110 Hz · tanh + 2nd/3rd · BP 100–220 Hz',
    detail: 'Synthesizes audible upper-bass overtones from sub fundamentals so small laptop drivers project deep punch without cone rattle.',
    file: 'dsp/bass_enhancer.py',
  },
  {
    index: '04',
    title: 'M/S Spatializer & Crossfeed',
    spec: '<150 Hz Mono Lock · Bauer 700 Hz',
    detail: 'Keeps bass anchored dead-center, preserves vocal mid clarity, widens upper side energy, and adds optional headphone crossfeed.',
    file: 'dsp/spatializer.py',
  },
  {
    index: '05',
    title: 'Dynamics & True-Peak Limiter',
    spec: '3-Band Crest-Aware · -0.5 dBFS',
    detail: 'Prevents over-boosting compressed tracks while gently lifting quiet acoustic passages, clamped strictly at -0.5 dBFS (0.94406).',
    file: 'dsp/dynamics.py',
  },
  {
    index: '06',
    title: '500 ms AI Inference Thread',
    spec: '1.5 s Window · 20 MFCCs · ONNX / Heuristic',
    detail: 'Computes RMS, Crest Factor, Centroid, Rolloff, Flux, and 20 MFCCs off-thread, producing smooth probability-weighted blends.',
    file: 'ai/features.py · ai/classifier.py',
  },
];

export function SignalChainView() {
  return (
    <div className="space-y-8">
      <div className="border-b border-[#1E293B] pb-4">
        <h2 className="text-xl font-semibold text-slate-100">DSP Architecture &amp; Windows Setup</h2>
        <p className="mt-1 text-sm text-slate-400">
          Zero-allocation callback contract · 10.67 ms block duration · Fixed-point FPGA reference model
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {STAGES.map((stage) => (
          <div key={stage.index} className="bg-[#0D1119] border border-[#1E293B] rounded p-5 flex flex-col justify-between gap-4">
            <div className="space-y-2">
              <div className="flex items-baseline justify-between gap-2 text-xs font-mono text-slate-400">
                <span>{stage.index}.</span>
                <span className="text-[#06B6D4]">{stage.spec}</span>
              </div>
              <h3 className="text-base font-semibold text-slate-100">{stage.title}</h3>
              <p className="text-sm text-slate-400 leading-relaxed">{stage.detail}</p>
            </div>
            <div className="pt-3 border-t border-[#161F2E] flex items-center justify-between text-xs font-mono text-slate-500">
              <span>{stage.file}</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </div>
          </div>
        ))}
      </div>

      <div className="bg-[#0D1119] border border-[#1E293B] rounded p-6 space-y-4">
        <h3 className="text-base font-semibold text-slate-100">Running on Windows with VB-Cable</h3>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 text-sm text-slate-300">
          <ol className="space-y-2.5 list-decimal list-inside">
            <li>Download the package ZIP from the top bar and extract <span className="font-mono text-slate-100">adaptive_audio_engine/</span>.</li>
            <li>Install VB-CABLE and reboot, then set Windows Default Playback to <span className="font-mono text-slate-100">CABLE Input</span>.</li>
            <li>Set both <span className="font-mono text-slate-100">CABLE Input</span> and <span className="font-mono text-slate-100">CABLE Output</span> to 24-bit, 48000 Hz stereo.</li>
            <li>Run <span className="font-mono text-slate-100">python check_devices.py</span> to verify indices, then launch <span className="font-mono text-slate-100">python main.py</span>.</li>
          </ol>
          <pre className="bg-[#07090E] border border-[#1E293B] rounded p-4 text-xs font-mono text-slate-200 overflow-x-auto leading-relaxed">
{`cd adaptive_audio_engine
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
python check_devices.py
python self_test.py
python main.py`}
          </pre>
        </div>
      </div>
    </div>
  );
}
