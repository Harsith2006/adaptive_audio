import { useMemo, useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import { buildFpgaCoefficientTable, generateVerilogCoeffHeader } from '../dsp/profiles';

interface FpgaInspectorProps {
  activeEqDb: number[];
  activeProfileName: string;
}

export function FpgaInspector({ activeEqDb, activeProfileName }: FpgaInspectorProps) {
  const [copied, setCopied] = useState(false);

  const rows = useMemo(() => buildFpgaCoefficientTable(activeEqDb), [activeEqDb]);
  const verilogText = useMemo(() => generateVerilogCoeffHeader(rows), [rows]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(verilogText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      /* ignore clipboard error */
    }
  };

  const handleDownload = () => {
    const blob = new Blob([verilogText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'biquad_coeffs_q2_30.svh';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1E293B] pb-4">
        <div>
          <h2 className="text-xl font-semibold text-slate-100">Fixed-Point Q2.30 Coefficient Table</h2>
          <p className="mt-1 text-sm text-slate-400">
            Live Direct-Form II Transposed coefficients for{' '}
            <span className="text-slate-200">{activeProfileName}</span> · 48,000 Hz · Signed 32-bit Q2.30
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={handleCopy}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-200 bg-[#111827] border border-[#1E293B] rounded hover:border-[#334155] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-[#06B6D4]" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? 'Copied Verilog' : 'Copy Header'}
          </button>
          <button
            onClick={handleDownload}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-[#07090E] bg-[#06B6D4] rounded hover:bg-[#22D3EE] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Download .svh
          </button>
        </div>
      </div>

      <div className="overflow-x-auto bg-[#0D1119] border border-[#1E293B] rounded">
        <table className="w-full text-left text-xs font-mono tabular-nums">
          <thead>
            <tr className="border-b border-[#1E293B] text-slate-400 bg-[#111827]">
              <th className="py-2.5 px-3 font-medium">Stage</th>
              <th className="py-2.5 px-3 font-medium text-right">Freq (Hz)</th>
              <th className="py-2.5 px-3 font-medium text-right">Gain (dB)</th>
              <th className="py-2.5 px-3 font-medium">b0 (Q2.30)</th>
              <th className="py-2.5 px-3 font-medium">b1 (Q2.30)</th>
              <th className="py-2.5 px-3 font-medium">b2 (Q2.30)</th>
              <th className="py-2.5 px-3 font-medium">a1 (Q2.30)</th>
              <th className="py-2.5 px-3 font-medium">a2 (Q2.30)</th>
              <th className="py-2.5 px-3 font-medium text-right">Max Err</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#161F2E]">
            {rows.map((row) => (
              <tr key={row.stage} className="hover:bg-[#111827]/70 transition-colors">
                <td className="py-2 px-3 text-slate-200 font-medium">{row.stage}</td>
                <td className="py-2 px-3 text-right text-slate-300">{row.freqHz}</td>
                <td
                  className={`py-2 px-3 text-right ${
                    row.gainDb > 0.05
                      ? 'text-[#06B6D4]'
                      : row.gainDb < -0.05
                        ? 'text-[#F59E0B]'
                        : 'text-slate-400'
                  }`}
                >
                  {row.gainDb >= 0 ? '+' : ''}
                  {row.gainDb.toFixed(2)}
                </td>
                <td className="py-2 px-3 text-slate-300">{row.b0Hex}</td>
                <td className="py-2 px-3 text-slate-300">{row.b1Hex}</td>
                <td className="py-2 px-3 text-slate-300">{row.b2Hex}</td>
                <td className="py-2 px-3 text-slate-300">{row.a1Hex}</td>
                <td className="py-2 px-3 text-slate-300">{row.a2Hex}</td>
                <td className="py-2 px-3 text-right text-slate-400">{row.maxQuantError.toExponential(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="bg-[#0D1119] border border-[#1E293B] rounded">
        <div className="flex items-center justify-between px-4 py-2.5 border-b border-[#1E293B] text-xs text-slate-400">
          <span>Generated Verilog-2001 / SystemVerilog ROM Parameters</span>
          <span className="font-mono">DSP48E1/E2 Ready</span>
        </div>
        <pre className="p-4 text-xs font-mono text-slate-300 overflow-x-auto max-h-[300px] leading-relaxed">
          {verilogText}
        </pre>
      </div>
    </div>
  );
}
