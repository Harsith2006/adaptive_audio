import { useState } from 'react';
import { Share, Smartphone, X } from 'lucide-react';
import { usePWAInstall } from '../hooks/usePWAInstall';

interface PWAInstallButtonProps {
  compact?: boolean;
}

export function PWAInstallButton({ compact = false }: PWAInstallButtonProps) {
  const { isInstallable, isInstalled, isIOS, install } = usePWAInstall();
  const [showGuide, setShowGuide] = useState(false);

  // Hide once already launched as an installed home-screen app
  if (isInstalled) {
    return null;
  }

  const handleClick = async () => {
    if (isInstallable) {
      await install();
    } else {
      setShowGuide(true);
    }
  };

  return (
    <>
      <button
        type="button"
        onClick={handleClick}
        className={`inline-flex items-center justify-center gap-2 font-semibold transition-all cursor-pointer whitespace-nowrap shrink-0 ${
          compact
            ? 'px-3 py-1.5 rounded-full text-[11px] bg-[#151C2C] border border-[#2C3A57] text-[#38BDF8] hover:border-[#38BDF8]'
            : 'w-full py-2.5 px-3 rounded-xl text-xs bg-[#151C2C] border border-[#26324B] text-[#38BDF8] hover:border-[#38BDF8]'
        }`}
      >
        <Smartphone className="w-3.5 h-3.5 shrink-0" />
        <span>{compact ? 'Install' : 'Install Phone / App'}</span>
      </button>

      {showGuide && (
        <div
          className="fixed inset-0 z-50 flex items-end sm:items-center justify-center bg-black/65 p-4"
          onClick={() => setShowGuide(false)}
        >
          <div
            className="w-full max-w-sm rounded-2xl border border-[#26324B] bg-[#0F131D] p-5 space-y-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="font-display text-lg font-semibold text-white">
                  Add to Home Screen
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Pin AudioDSP as a full-screen app on your {isIOS ? 'iPhone / iPad' : 'phone or laptop'}.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowGuide(false)}
                aria-label="Close install guide"
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-[#192236] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {isIOS ? (
              <ol className="space-y-2.5 text-sm text-slate-300 list-decimal list-inside">
                <li>
                  Tap the <strong className="text-white inline-flex items-center gap-1"><Share className="w-3.5 h-3.5 inline" /> Share</strong> button in Safari.
                </li>
                <li>
                  Scroll down and tap <strong className="text-white">Add to Home Screen</strong>.
                </li>
                <li>
                  Tap <strong className="text-white">Add</strong> — it will appear on your home screen as <strong className="text-white">AudioDSP</strong>.
                </li>
              </ol>
            ) : (
              <ol className="space-y-2.5 text-sm text-slate-300 list-decimal list-inside">
                <li>
                  Open the browser menu (<strong className="text-white">⋮</strong> in Chrome / Edge).
                </li>
                <li>
                  Tap <strong className="text-white">Install app</strong> or <strong className="text-white">Add to Home screen</strong>.
                </li>
                <li>
                  Launch <strong className="text-white">AudioDSP</strong> right from your home screen with no browser bar.
                </li>
              </ol>
            )}

            <button
              type="button"
              onClick={() => setShowGuide(false)}
              className="w-full py-2.5 rounded-xl text-xs font-semibold bg-[#38BDF8] text-[#080A10] hover:brightness-110 cursor-pointer"
            >
              Got It
            </button>
          </div>
        </div>
      )}
    </>
  );
}
