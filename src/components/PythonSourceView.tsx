import { useState } from 'react';
import { Check, Copy, Download, FileCode } from 'lucide-react';
import { PYTHON_PROJECT_FILES } from '../dsp/pythonFiles';

interface PythonSourceViewProps {
  onDownloadZip: () => void;
  downloadingZip: boolean;
}

export function PythonSourceView({ onDownloadZip, downloadingZip }: PythonSourceViewProps) {
  const [selectedPath, setSelectedPath] = useState<string>(
    PYTHON_PROJECT_FILES.find((f) => f.relativePath === 'main.py')?.relativePath ??
      PYTHON_PROJECT_FILES[0]?.relativePath ??
      '',
  );
  const [copied, setCopied] = useState(false);

  const activeFile = PYTHON_PROJECT_FILES.find((f) => f.relativePath === selectedPath) ?? PYTHON_PROJECT_FILES[0];

  const handleCopy = async () => {
    if (!activeFile) return;
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      /* ignore */
    }
  };

  const handleDownloadSingle = () => {
    if (!activeFile) return;
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = activeFile.relativePath.split('/').pop() || 'source.py';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1E293B] pb-4">
        <div>
          <h2 className="text-xl font-semibold text-slate-100">Windows Python Golden Reference Package</h2>
          <p className="mt-1 text-sm text-slate-400">
            {PYTHON_PROJECT_FILES.length} verified files inside <span className="font-mono text-slate-200">adaptive_audio_engine/</span> · Zero-allocation callback &amp; offline spectral fallback
          </p>
        </div>
        <button
          onClick={onDownloadZip}
          disabled={downloadingZip}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-[#07090E] bg-[#F59E0B] rounded hover:bg-[#FBBF24] transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60"
        >
          <Download className="w-3.5 h-3.5" />
          {downloadingZip ? 'Packaging Zip...' : 'Download Full ZIP'}
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[280px_minmax(0,1fr)] gap-4 items-start">
        <div className="bg-[#0D1119] border border-[#1E293B] rounded overflow-hidden">
          <div className="px-3.5 py-2.5 border-b border-[#1E293B] text-xs font-medium text-slate-400">
            Project Files
          </div>
          <div className="divide-y divide-[#161F2E] max-h-[540px] overflow-y-auto">
            {PYTHON_PROJECT_FILES.map((file) => {
              const isSelected = file.relativePath === activeFile?.relativePath;
              return (
                <button
                  key={file.path}
                  onClick={() => setSelectedPath(file.relativePath)}
                  className={`w-full text-left px-3.5 py-2.5 flex items-center gap-2.5 text-xs transition-colors cursor-pointer ${
                    isSelected
                      ? 'bg-[#111827] text-[#06B6D4]'
                      : 'text-slate-300 hover:bg-[#111827]/60'
                  }`}
                >
                  <FileCode className="w-3.5 h-3.5 shrink-0 opacity-80" />
                  <span className="font-mono truncate">{file.relativePath}</span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="bg-[#0D1119] border border-[#1E293B] rounded overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-[#1E293B] bg-[#111827]">
            <div className="text-xs font-mono text-slate-200">{activeFile?.path}</div>
            <div className="flex items-center gap-2">
              <button
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs text-slate-300 border border-[#1E293B] rounded hover:border-[#334155] transition-colors cursor-pointer"
              >
                {copied ? <Check className="w-3 h-3 text-[#06B6D4]" /> : <Copy className="w-3 h-3" />}
                {copied ? 'Copied' : 'Copy'}
              </button>
              <button
                onClick={handleDownloadSingle}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs text-slate-300 border border-[#1E293B] rounded hover:border-[#334155] transition-colors cursor-pointer"
              >
                <Download className="w-3 h-3" />
                Save File
              </button>
            </div>
          </div>
          <pre className="p-4 text-xs font-mono text-slate-200 overflow-x-auto max-h-[540px] leading-relaxed">
            {activeFile?.content}
          </pre>
        </div>
      </div>
    </div>
  );
}
