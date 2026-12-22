import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import JSZip from 'jszip';
import {
  Activity,
  Cpu,
  Disc3,
  Download,
  Film,
  FolderOpen,
  Guitar,
  Headphones,
  Mic,
  Music,
  Play,
  Save,
  Sliders,
  Sparkles,
  Square,
  Upload,
  Volume2,
  Waves,
} from 'lucide-react';
import {
  AudioSourceKind,
  LiveTelemetry,
  ScannedAudioDevices,
  WebAudioDspEngine,
  scanAudioDevices,
} from './dsp/audioEngine';
import {
  DEFAULT_CONTROLS,
  ListeningMode,
  OUTPUT_PROFILES,
  OutputProfile,
  PROFILES,
  UserControls,
  blendProfileParams,
  parseAutoEqTo10BandOffsets,
} from './dsp/profiles';
import { PYTHON_PROJECT_FILES } from './dsp/pythonFiles';
import { RotaryDial } from './components/RotaryDial';
import { SoundstageOrb } from './components/SoundstageOrb';
import { EqualizerStudio } from './components/EqualizerStudio';
import { SpectrumCanvas } from './components/SpectrumCanvas';
import { FpgaInspector } from './components/FpgaInspector';
import { PythonSourceView } from './components/PythonSourceView';
import { SignalChainView } from './components/SignalChainView';
import { PWAInstallButton } from './components/PWAInstallButton';
import { OfflineBanner } from './components/OfflineBanner';

type MainTab = 'audio' | 'eq' | 'test' | 'dev';
type DevSubTab = 'chain' | 'fpga' | 'source';

const PROFILE_ICONS = [Disc3, Music, Headphones, Guitar, Mic, Film];

const PROFILE_ACCENTS = [
  '#38BDF8',
  '#818CF8',
  '#34D399',
  '#FB7185',
  '#FBBF24',
  '#A78BFA',
];

const SYNTH_SOURCES: Array<{
  id: Exclude<AudioSourceKind, 'file' | 'mic'>;
  title: string;
  subtitle: string;
}> = [
  { id: 'synth_edm', title: 'EDM & Deep Bass', subtitle: 'Sub kicks, saw bassline, bright hats' },
  { id: 'synth_jazz', title: 'Jazz & Acoustic', subtitle: 'Warm dynamic chords & stereo stage' },
  { id: 'synth_rock', title: 'Rock & Metal', subtitle: 'Driven mid-range guitars & energy' },
  { id: 'synth_speech', title: 'Speech & Podcast', subtitle: 'Formant dialogue intelligibility test' },
  { id: 'synth_cinema', title: 'Movie & Cinematic', subtitle: 'Wide surround drone & sub impacts' },
];

export default function App() {
  const [tab, setTab] = useState<MainTab>('audio');
  const [devTab, setDevTab] = useState<DevSubTab>('chain');
  const [controls, setControls] = useState<UserControls>(DEFAULT_CONTROLS);
  const [activeSource, setActiveSource] = useState<AudioSourceKind | null>(null);
  const [sourceError, setSourceError] = useState<string | null>(null);
  const [downloadingZip, setDownloadingZip] = useState(false);

  // Separate visual toggle states so users can switch individual enhancers off/on seamlessly
  const [bassEnabled, setBassEnabled] = useState(true);
  const [surroundEnabled, setSurroundEnabled] = useState(true);
  const [vocalEnabled, setVocalEnabled] = useState(true);
  const [boostEnabled, setBoostEnabled] = useState(true);

  // Live VB-Cable / Windows speaker routing state (Chrome / Edge)
  const [deviceList, setDeviceList] = useState<ScannedAudioDevices>({
    inputs: [],
    outputs: [],
    detectedCableInputId: '',
    detectedSpeakerOutputId: '',
    supportsSinkId: false,
  });
  const [selectedInputId, setSelectedInputId] = useState('');
  const [selectedOutputId, setSelectedOutputId] = useState('');
  const [scanningDevices, setScanningDevices] = useState(false);
  const [testChimeStatus, setTestChimeStatus] = useState<string | null>(null);
  const [testChimeTone, setTestChimeTone] = useState<'ok' | 'warn' | 'err'>('ok');

  const engineRef = useRef<WebAudioDspEngine | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const telemetryRef = useRef<LiveTelemetry>({
    preSpectrumDb: new Float32Array(32).fill(-75),
    postSpectrumDb: new Float32Array(32).fill(-75),
    probabilities: [0.16, 0.24, 0.16, 0.14, 0.14, 0.16],
    dominantIndex: 1,
    blendedEqDb: [...PROFILES[1].eqGainsDb],
    effectiveBass: 0.48,
    effectiveWidth: 0.62,
    effectiveClarity: 0.55,
    rmsDb: -75,
    crestDb: 12,
    centroidHz: 1850,
    rolloffHz: 4200,
    spectralFlux: 0,
    limiterGrDb: 0,
    compressorGrDb: 0,
    deEssGrDb: 0,
    resTamerGrDb: 0,
    blockLatencyMs: 10.67,
    postRmsDb: -75,
    ctxState: 'idle',
    ctxSampleRate: 48000,
  });

  const [eqImportStatus, setEqImportStatus] = useState<string | null>(null);

  const [meterSnapshot, setMeterSnapshot] = useState(() => ({
    probabilities: [...telemetryRef.current.probabilities],
    dominantIndex: telemetryRef.current.dominantIndex,
    rmsDb: -75,
    postRmsDb: -75,
    ctxState: 'idle',
    ctxSampleRate: 48000,
    crestDb: 12,
    centroidHz: 1850,
    rolloffHz: 4200,
    limiterGrDb: 0,
    deEssGrDb: 0,
    resTamerGrDb: 0,
  }));

  useEffect(() => {
    const engine = new WebAudioDspEngine(DEFAULT_CONTROLS);
    engineRef.current = engine;

    const timer = window.setInterval(() => {
      const snap = engine.sampleTelemetry();
      telemetryRef.current = snap;
      setMeterSnapshot({
        probabilities: [...snap.probabilities],
        dominantIndex: snap.dominantIndex,
        rmsDb: snap.rmsDb,
        postRmsDb: snap.postRmsDb,
        ctxState: snap.ctxState,
        ctxSampleRate: snap.ctxSampleRate,
        crestDb: snap.crestDb,
        centroidHz: snap.centroidHz,
        rolloffHz: snap.rolloffHz,
        limiterGrDb: snap.limiterGrDb,
        deEssGrDb: snap.deEssGrDb,
        resTamerGrDb: snap.resTamerGrDb,
      });
    }, 90);

    return () => {
      window.clearInterval(timer);
      engine.dispose();
      engineRef.current = null;
    };
  }, []);

  // Push effective controls (respecting individual enhancer toggles) into Web Audio engine
  useEffect(() => {
    const effective: UserControls = {
      ...controls,
      bassPunch: bassEnabled ? controls.bassPunch : 0,
      spatialWidth: surroundEnabled ? controls.spatialWidth : 0,
      vocalClarity: vocalEnabled ? controls.vocalClarity : 0,
      dolbyDialogue: vocalEnabled && controls.dolbyDialogue,
      loudnessBoostDb: boostEnabled ? controls.loudnessBoostDb : 0,
      nightMode: controls.nightMode,
    };
    engineRef.current?.applyControls(effective);
  }, [controls, bassEnabled, surroundEnabled, vocalEnabled, boostEnabled]);

  const activeBlended = useMemo(() => {
    const probs = controls.autoMode
      ? meterSnapshot.probabilities
      : PROFILES.map((_, idx) => (idx === controls.manualProfileIndex ? 1 : 0));
    return blendProfileParams(probs, controls.eqUserOffsetDb, controls.genreEqAmount);
  }, [controls.autoMode, controls.manualProfileIndex, controls.eqUserOffsetDb, controls.genreEqAmount, meterSnapshot.probabilities]);

  const activeProfile = PROFILES[activeBlended.dominantIndex] ?? PROFILES[0];
  const activeAccent = PROFILE_ACCENTS[activeBlended.dominantIndex] ?? '#38BDF8';

  const handleStartSynth = async (kind: Exclude<AudioSourceKind, 'file' | 'mic'>) => {
    setSourceError(null);
    setTestChimeStatus(null);
    try {
      await engineRef.current?.startSynth(kind, selectedOutputId || '');
      setActiveSource(kind);
    } catch (err) {
      setSourceError(err instanceof Error ? err.message : 'Unable to start audio.');
    }
  };

  const handleStartMic = async () => {
    setSourceError(null);
    setTestChimeStatus(null);
    try {
      await engineRef.current?.startMic(selectedOutputId || '');
      setActiveSource('mic');
    } catch {
      setSourceError('Microphone access was blocked or unavailable.');
    }
  };

  const handleUploadFile = async (file: File) => {
    setSourceError(null);
    setTestChimeStatus(null);
    try {
      await engineRef.current?.startFile(file, selectedOutputId || '');
      setActiveSource('file');
    } catch {
      setSourceError('Could not decode the selected audio file.');
    }
  };

  const handleTestOutputChime = async () => {
    setSourceError(null);
    setTestChimeTone('ok');
    setTestChimeStatus('Playing Left → Right → Both...');
    try {
      const res = await engineRef.current?.playTestChime(selectedOutputId || '');
      if (!res?.ok) {
        setTestChimeTone('err');
        setTestChimeStatus(
          `Audio blocked by browser (${res?.state ?? 'suspended'}${res?.error ? `: ${res.error}` : ''}). Click inside page or open this link in a new Chrome/Edge tab.`,
        );
        return;
      }
      const picked = deviceList.outputs.find((d) => d.deviceId === selectedOutputId)?.label || 'System Default';
      if (res.usedFallback) {
        setTestChimeTone('warn');
        setTestChimeStatus(
          `Web Audio stayed "${res.state}", so played direct WAV beep → ${res.routed ? picked : 'System Default'}.`,
        );
        return;
      }
      if (selectedOutputId && !res.routed) {
        setTestChimeTone('warn');
        setTestChimeStatus(
          `Played on System Default (${res.sampleRate} Hz). This embedded frame blocks switching directly to "${picked}" — open the app URL in a new Chrome/Edge tab to route headphones directly.`,
        );
        return;
      }
      setTestChimeTone('ok');
      setTestChimeStatus(`Played L/R chime → ${picked} (${res.sampleRate} Hz, ${res.state})`);
    } catch (err) {
      setTestChimeTone('err');
      setTestChimeStatus(err instanceof Error ? err.message : 'Could not play test chime.');
    }
  };

  const handleDirectHtmlBeep = async () => {
    setSourceError(null);
    setTestChimeTone('ok');
    setTestChimeStatus('Playing direct speaker beep...');
    try {
      const res = await engineRef.current?.playDirectHtmlBeep(selectedOutputId || '');
      if (!res?.ok) {
        setTestChimeTone('err');
        setTestChimeStatus(`Direct beep blocked: ${res?.error ?? 'unknown error'}. Check site sound permission.`);
        return;
      }
      const picked = deviceList.outputs.find((d) => d.deviceId === selectedOutputId)?.label || 'System Default';
      setTestChimeTone(res.routed ? 'ok' : 'warn');
      setTestChimeStatus(
        res.routed
          ? `Direct WAV beep sent → ${picked} (bypasses Web Audio DSP).`
          : `Direct WAV beep sent → System Default (browser blocked switching to "${picked}").`,
      );
    } catch (err) {
      setTestChimeTone('err');
      setTestChimeStatus(err instanceof Error ? err.message : 'Direct beep failed.');
    }
  };

  const handleStop = () => {
    engineRef.current?.stopSource();
    setActiveSource(null);
    setSourceError(null);
  };

  const handleScanDevices = async (requestPermission = true) => {
    setScanningDevices(true);
    setSourceError(null);
    try {
      const scanned = await scanAudioDevices(requestPermission);
      setDeviceList(scanned);
      if (scanned.detectedCableInputId && !selectedInputId) {
        setSelectedInputId(scanned.detectedCableInputId);
      }
      // Keep System Default ("") unless the user manually picks a device — prevents routing to a silent HDMI/digital output.
    } catch {
      setSourceError('Could not scan audio devices in this browser.');
    } finally {
      setScanningDevices(false);
    }
  };

  const selectedOutputIsCable = deviceList.outputs.some(
    (d) => d.deviceId === selectedOutputId && /cable/i.test(d.label),
  );
  const cableOutputDetected = deviceList.outputs.some((d) => /cable input/i.test(d.label));

  const handleStartLiveDevice = async () => {
    setSourceError(null);
    if (selectedOutputIsCable) {
      setSourceError('Pick your real speakers or headphones as Output (never VB-Cable) to prevent feedback.');
      return;
    }
    const pickedInput = deviceList.inputs.find((d) => d.deviceId === selectedInputId);
    if (pickedInput && /\bmic\b|microphone|array/i.test(pickedInput.label) && !/cable/i.test(pickedInput.label)) {
      setSourceError(
        `"${pickedInput.label}" is a microphone — routing a live mic to speakers causes buzzing feedback. Pick "CABLE Output" instead, or use headphones.`,
      );
      return;
    }
    try {
      await engineRef.current?.startDeviceInput(
        selectedInputId || undefined,
        selectedOutputId || undefined,
      );
      setActiveSource('device');
      // Refresh labels after permission is granted
      const scanned = await scanAudioDevices(false);
      setDeviceList(scanned);
    } catch (err) {
      setSourceError(err instanceof Error ? err.message : 'Could not open selected audio input.');
    }
  };

  const handleSelectListeningMode = (mode: ListeningMode) => {
    if (mode === 'music') {
      setBassEnabled(true);
      setSurroundEnabled(true);
      setVocalEnabled(true);
      setControls((prev) => ({
        ...prev,
        listeningMode: 'music',
        autoMode: true,
        bassPunch: 0.62,
        spatialWidth: 0.58,
        vocalClarity: 0.5,
        dolbyDialogue: false,
      }));
    } else {
      setBassEnabled(true);
      setSurroundEnabled(true);
      setVocalEnabled(true);
      setBoostEnabled(true);
      setControls((prev) => ({
        ...prev,
        listeningMode: 'movie_atmos',
        autoMode: false,
        manualProfileIndex: 5, // Movie / Cinematic
        bassPunch: 0.68,
        spatialWidth: 0.85,
        vocalClarity: 0.72,
        dolbyDialogue: true,
        nightMode: true,
        loudnessBoostDb: Math.max(prev.loudnessBoostDb, 6),
      }));
    }
  };

  const handleSelectProfile = (idx: number) => {
    setControls((prev) => ({
      ...prev,
      autoMode: false,
      manualProfileIndex: idx,
    }));
  };

  const handleSavePreset = () => {
    const blob = new Blob([JSON.stringify(controls, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `audio-preference-${activeProfile.id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleLoadPreset = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result));
        setControls((prev) => ({
          listeningMode:
            parsed.listeningMode === 'movie_atmos' || parsed.listeningMode === 'music'
              ? parsed.listeningMode
              : prev.listeningMode,
          outputProfile:
            parsed.outputProfile === 'laptop' ||
            parsed.outputProfile === 'headphones' ||
            parsed.outputProfile === 'speakers'
              ? parsed.outputProfile
              : prev.outputProfile,
          autoMode: typeof parsed.autoMode === 'boolean' ? parsed.autoMode : prev.autoMode,
          manualProfileIndex:
            typeof parsed.manualProfileIndex === 'number'
              ? Math.max(0, Math.min(PROFILES.length - 1, parsed.manualProfileIndex))
              : prev.manualProfileIndex,
          bassPunch:
            typeof parsed.bassPunch === 'number' ? Math.max(0, Math.min(1, parsed.bassPunch)) : prev.bassPunch,
          spatialWidth:
            typeof parsed.spatialWidth === 'number' ? Math.max(0, Math.min(1, parsed.spatialWidth)) : prev.spatialWidth,
          vocalClarity:
            typeof parsed.vocalClarity === 'number' ? Math.max(0, Math.min(1, parsed.vocalClarity)) : prev.vocalClarity,
          airClarity:
            typeof parsed.airClarity === 'number' ? Math.max(0, Math.min(1, parsed.airClarity)) : prev.airClarity,
          dynamics:
            typeof parsed.dynamics === 'number' ? Math.max(0, Math.min(1, parsed.dynamics)) : prev.dynamics,
          genreEqAmount:
            typeof parsed.genreEqAmount === 'number' ? Math.max(0, Math.min(1, parsed.genreEqAmount)) : prev.genreEqAmount,
          matchLevel:
            typeof parsed.matchLevel === 'boolean' ? parsed.matchLevel : prev.matchLevel,
          dolbyDialogue:
            typeof parsed.dolbyDialogue === 'boolean' ? parsed.dolbyDialogue : prev.dolbyDialogue,
          dynamicLoudness:
            typeof parsed.dynamicLoudness === 'boolean' ? parsed.dynamicLoudness : prev.dynamicLoudness,
          fastDeess:
            typeof parsed.fastDeess === 'boolean' ? parsed.fastDeess : prev.fastDeess,
          loudnessBoostDb:
            typeof parsed.loudnessBoostDb === 'number'
              ? Math.max(0, Math.min(18, parsed.loudnessBoostDb))
              : prev.loudnessBoostDb,
          nightMode: typeof parsed.nightMode === 'boolean' ? parsed.nightMode : prev.nightMode,
          headphoneCrossfeed:
            typeof parsed.headphoneCrossfeed === 'boolean' ? parsed.headphoneCrossfeed : prev.headphoneCrossfeed,
          bypass: typeof parsed.bypass === 'boolean' ? parsed.bypass : prev.bypass,
          eqUserOffsetDb:
            Array.isArray(parsed.eqUserOffsetDb) && parsed.eqUserOffsetDb.length === 10
              ? parsed.eqUserOffsetDb.map((v: unknown) => Math.max(-12, Math.min(12, Number(v) || 0)))
              : prev.eqUserOffsetDb,
        }));
      } catch {
        setSourceError('Invalid JSON preset file.');
      }
    };
    reader.readAsText(file);
  };

  const handleImportAutoEq = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      const parsed = parseAutoEqTo10BandOffsets(String(reader.result ?? ''));
      if (!parsed) {
        setEqImportStatus('Unsupported EQ file (use AutoEQ GraphicEQ or Filter .txt).');
        return;
      }
      setControls((prev) => ({ ...prev, eqUserOffsetDb: parsed.offsetsDb }));
      setEqImportStatus(`Imported ${parsed.sourceLabel} (${parsed.pointsCount} pts)`);
      window.setTimeout(() => setEqImportStatus(null), 5000);
    };
    reader.readAsText(file);
  };

  const handleDownloadZip = useCallback(async () => {
    setDownloadingZip(true);
    try {
      const zip = new JSZip();
      PYTHON_PROJECT_FILES.forEach((entry) => {
        zip.file(`adaptive_audio_engine/${entry.relativePath}`, entry.content);
      });
      const blob = await zip.generateAsync({ type: 'blob' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'adaptive_audio_engine.zip';
      a.click();
      URL.revokeObjectURL(url);
    } finally {
      setDownloadingZip(false);
    }
  }, []);

  const updateOffset = (idx: number, val: number) => {
    setControls((prev) => {
      const next = [...prev.eqUserOffsetDb];
      next[idx] = val;
      return { ...prev, eqUserOffsetDb: next };
    });
  };

  const navItems: Array<{ id: MainTab; label: string; icon: typeof Volume2 }> = [
    { id: 'audio', label: 'Audio', icon: Volume2 },
    { id: 'eq', label: 'Equalizer', icon: Sliders },
    { id: 'test', label: 'Sound Test', icon: Activity },
    { id: 'dev', label: 'Setup & FPGA', icon: Cpu },
  ];

  return (
    <div className="min-h-screen bg-[#080A10] text-[#E8ECF4] flex flex-col lg:flex-row">
      {/* Slim Nahimic-style Left App Rail (Desktop) & Compact Top Bar (Mobile) */}
      <aside className="lg:w-[228px] lg:min-h-screen lg:sticky lg:top-0 bg-[#0B0E16]/95 backdrop-blur-md border-b lg:border-b-0 lg:border-r border-[#182032] flex flex-col justify-between shrink-0 z-20 sticky top-0">
        <div className="px-4 py-3 lg:p-5 flex lg:flex-col items-center lg:items-stretch justify-between gap-3">
          {/* Brand Title */}
          <button
            onClick={() => setTab('audio')}
            className="flex items-center gap-2.5 text-left cursor-pointer shrink-0"
          >
            <div className="w-8 h-8 lg:w-9 lg:h-9 rounded-xl bg-gradient-to-br from-[#38BDF8] to-[#6366F1] flex items-center justify-center shadow-[0_0_20px_rgba(56,189,248,0.28)]">
              <Waves className="w-4.5 h-4.5 lg:w-5 lg:h-5 text-[#080A10]" />
            </div>
            <div className="leading-tight">
              <div className="font-display font-semibold text-sm lg:text-base tracking-tight text-white">
                Adaptive Audio
              </div>
              <div className="text-[11px] text-slate-400 hidden lg:block">48 kHz Studio Engine</div>
            </div>
          </button>

          {/* Compact Mobile Header Actions */}
          <div className="flex lg:hidden items-center gap-2 shrink-0">
            <PWAInstallButton compact />
            <button
              onClick={() => setControls((c) => ({ ...c, bypass: !c.bypass }))}
              className={`px-3 py-1.5 rounded-full text-[11px] font-semibold border transition-colors cursor-pointer whitespace-nowrap ${
                controls.bypass
                  ? 'bg-[#F59E0B]/15 border-[#F59E0B]/70 text-[#FBBF24]'
                  : 'bg-[#101521] border-[#26324B] text-slate-200'
              }`}
            >
              {controls.bypass ? 'Raw' : 'FX ON'}
            </button>
          </div>

          {/* Desktop Navigation Links */}
          <nav className="hidden lg:flex lg:flex-col gap-1 lg:mt-8">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`inline-flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-all whitespace-nowrap shrink-0 cursor-pointer ${
                    isActive
                      ? 'bg-[#151C2C] text-white border border-[#26324B]'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-[#111622] border border-transparent'
                  }`}
                >
                  <Icon
                    className="w-4 h-4 shrink-0"
                    style={isActive ? { color: '#38BDF8' } : undefined}
                  />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        {/* Bottom Quick Actions (Desktop) */}
        <div className="hidden lg:flex flex-col gap-2.5 p-5 border-t border-[#182032]">
          <PWAInstallButton />

          <button
            onClick={() => setControls((c) => ({ ...c, bypass: !c.bypass }))}
            className={`w-full py-2.5 px-3 rounded-xl text-xs font-semibold border transition-all cursor-pointer ${
              controls.bypass
                ? 'bg-[#F59E0B]/15 border-[#F59E0B]/70 text-[#FBBF24]'
                : 'bg-[#101521] border-[#1F2940] text-slate-200 hover:border-[#38BDF8]/60'
            }`}
          >
            {controls.bypass ? 'Compare: Original Raw' : 'Compare: Enhanced ON'}
          </button>

          <button
            onClick={handleDownloadZip}
            disabled={downloadingZip}
            className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-3 rounded-xl text-xs font-semibold text-[#080A10] bg-gradient-to-r from-[#38BDF8] to-[#60A5FA] hover:brightness-110 transition-all cursor-pointer disabled:opacity-60"
          >
            <Download className="w-3.5 h-3.5" />
            {downloadingZip ? 'Packaging...' : 'Download Windows App'}
          </button>
        </div>
      </aside>

      {/* Main Content Stage */}
      <main className="flex-1 min-w-0 max-w-[1320px] w-full mx-auto px-4 sm:px-6 lg:px-8 py-5 lg:py-8 pb-24 lg:pb-8 space-y-5 lg:space-y-6">
        {tab === 'audio' && (
          <>
            {/* 2 Primary Mode Cards: Music vs Movie (Dolby Atmos-Style) */}
            <section className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <button
                onClick={() => handleSelectListeningMode('music')}
                className={`rounded-2xl border p-4 sm:p-5 text-left transition-all cursor-pointer flex items-center justify-between gap-4 ${
                  controls.listeningMode === 'music'
                    ? 'bg-[#121928] border-[#38BDF8] shadow-[0_0_26px_rgba(56,189,248,0.14)]'
                    : 'bg-[#0F131D] border-[#1D2536] hover:border-[#2B3854]'
                }`}
              >
                <div className="flex items-center gap-3.5">
                  <div
                    className={`w-11 h-11 rounded-xl flex items-center justify-center shrink-0 ${
                      controls.listeningMode === 'music'
                        ? 'bg-[#38BDF8]/20 text-[#38BDF8]'
                        : 'bg-[#171E2E] text-slate-400'
                    }`}
                  >
                    <Music className="w-5 h-5" />
                  </div>
                  <div>
                    <div className="font-display text-base font-semibold text-white">
                      Music Mode
                    </div>
                    <div className="text-xs text-slate-400">
                      Natural hi-fi stereo, punchy bass &amp; Auto-AI genre tuning
                    </div>
                  </div>
                </div>
                <span
                  className={`text-xs font-semibold shrink-0 ${
                    controls.listeningMode === 'music' ? 'text-[#38BDF8]' : 'text-slate-500'
                  }`}
                >
                  {controls.listeningMode === 'music' ? 'ACTIVE' : 'SELECT'}
                </span>
              </button>

              <button
                onClick={() => handleSelectListeningMode('movie_atmos')}
                className={`rounded-2xl border p-4 sm:p-5 text-left transition-all cursor-pointer flex items-center justify-between gap-4 ${
                  controls.listeningMode === 'movie_atmos'
                    ? 'bg-[#171429] border-[#A78BFA] shadow-[0_0_26px_rgba(167,139,250,0.18)]'
                    : 'bg-[#0F131D] border-[#1D2536] hover:border-[#2B3854]'
                }`}
              >
                <div className="flex items-center gap-3.5">
                  <div
                    className={`w-11 h-11 rounded-xl flex items-center justify-center shrink-0 ${
                      controls.listeningMode === 'movie_atmos'
                        ? 'bg-[#A78BFA]/20 text-[#A78BFA]'
                        : 'bg-[#171E2E] text-slate-400'
                    }`}
                  >
                    <Film className="w-5 h-5" />
                  </div>
                  <div>
                    <div className="font-display text-base font-semibold text-white">
                      Movie · Atmos-Style 3D
                    </div>
                    <div className="text-xs text-slate-400">
                      Spatial wraparound reflections, center voice lock &amp; quiet-scene lift
                    </div>
                  </div>
                </div>
                <span
                  className={`text-xs font-semibold shrink-0 ${
                    controls.listeningMode === 'movie_atmos' ? 'text-[#A78BFA]' : 'text-slate-500'
                  }`}
                >
                  {controls.listeningMode === 'movie_atmos' ? 'ACTIVE' : 'SELECT'}
                </span>
              </button>
            </section>

            {/* Output-Specific Speaker Tuning & AutoEQ Curve Import */}
            <section className="rounded-2xl border border-[#1D2536] bg-[#0C1018] px-4 py-3 flex flex-wrap items-center justify-between gap-3 overflow-hidden">
              <div className="flex flex-wrap items-center gap-2 min-w-0">
                <span className="text-xs font-medium text-slate-400 mr-1">Output Tuning</span>
                {(['laptop', 'headphones', 'speakers'] as OutputProfile[]).map((id) => {
                  const cfg = OUTPUT_PROFILES[id];
                  const active = controls.outputProfile === id;
                  return (
                    <button
                      key={id}
                      onClick={() =>
                        setControls((prev) => ({
                          ...prev,
                          outputProfile: id,
                          headphoneCrossfeed: id === 'laptop' ? false : prev.headphoneCrossfeed,
                        }))
                      }
                      title={cfg.description}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors cursor-pointer ${
                        active
                          ? 'bg-[#172136] border-[#38BDF8] text-[#38BDF8]'
                          : 'bg-[#101521] border-[#1F2940] text-slate-300 hover:text-white'
                      }`}
                    >
                      {cfg.shortLabel}
                    </button>
                  );
                })}
                <span className="hidden xl:inline text-[11px] text-slate-500 ml-2 truncate">
                  {OUTPUT_PROFILES[controls.outputProfile].description}
                </span>
              </div>

              <div className="flex items-center gap-2.5 shrink-0">
                {eqImportStatus && (
                  <span className="text-[11px] text-[#34D399] font-medium">{eqImportStatus}</span>
                )}
                <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-200 bg-[#101521] border border-[#25314B] hover:border-[#38BDF8] cursor-pointer transition-colors whitespace-nowrap">
                  <Upload className="w-3.5 h-3.5 text-[#38BDF8]" />
                  Import AutoEQ (.txt)
                  <input
                    type="file"
                    accept=".txt,.csv,text/plain"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleImportAutoEq(f);
                      e.target.value = '';
                    }}
                  />
                </label>
              </div>
            </section>

            {/* Hero Smart Auto-AI Control Stage */}
            <section className="audio-stage-glow rounded-3xl border border-[#1F2940] p-5 sm:p-6 flex flex-col gap-5 overflow-hidden">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 min-w-0">
                <div className="space-y-1.5 min-w-0">
                  <h1 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-white">
                    {controls.listeningMode === 'movie_atmos'
                      ? 'Atmos-Style 3D Virtualization'
                      : controls.autoMode
                        ? 'Smart Auto-AI Active'
                        : 'Custom Manual Profile'}
                  </h1>
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                    <span>48 kHz Stereo</span>
                    <span aria-hidden="true">·</span>
                    <span>4× True-Peak Limiter</span>
                  </div>
                </div>

                {activeSource ? (
                  <button
                    onClick={handleStop}
                    className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-full text-xs font-semibold bg-[#F59E0B] text-[#080A10] hover:bg-[#FBBF24] transition-colors cursor-pointer whitespace-nowrap shrink-0 self-start sm:self-center"
                  >
                    <Square className="w-3.5 h-3.5 fill-current" />
                    Stop Audio
                  </button>
                ) : (
                  <button
                    onClick={() => handleStartSynth(controls.listeningMode === 'movie_atmos' ? 'synth_cinema' : 'synth_edm')}
                    className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-full text-xs font-semibold bg-white text-[#080A10] hover:bg-slate-200 transition-colors cursor-pointer whitespace-nowrap shrink-0 self-start sm:self-center"
                  >
                    <Play className="w-3.5 h-3.5 fill-current" />
                    Preview Sound
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2.5 pt-4 border-t border-[#1F2940]/80 min-w-0">
                <button
                  onClick={() => setTab('test')}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-full text-xs font-semibold border border-[#25314B] bg-[#101521] text-slate-200 hover:border-[#38BDF8] transition-all cursor-pointer whitespace-nowrap"
                >
                  <Volume2 className="w-3.5 h-3.5 text-[#38BDF8]" />
                  {activeSource === 'device' ? 'PC Speakers: LIVE' : 'Connect PC Speakers'}
                </button>

                <button
                  onClick={() =>
                    setControls((c) => {
                      const nextDolby = !c.dolbyDialogue;
                      if (nextDolby) setVocalEnabled(true);
                      return {
                        ...c,
                        dolbyDialogue: nextDolby,
                        vocalClarity: nextDolby ? Math.max(c.vocalClarity, 0.72) : c.vocalClarity,
                      };
                    })
                  }
                  className={`inline-flex items-center gap-2 px-4 py-2 rounded-full text-xs font-semibold border transition-all cursor-pointer whitespace-nowrap ${
                    controls.dolbyDialogue && vocalEnabled
                      ? 'bg-[#34D399]/15 border-[#34D399] text-[#34D399]'
                      : 'bg-[#101521] border-[#25314B] text-slate-300 hover:text-white'
                  }`}
                >
                  <Mic className="w-3.5 h-3.5" />
                  {controls.dolbyDialogue && vocalEnabled ? 'Dialogue Lift: ON' : 'Dialogue Lift'}
                </button>

                <button
                  onClick={() => setControls((c) => ({ ...c, dynamicLoudness: !c.dynamicLoudness }))}
                  className={`inline-flex items-center gap-2 px-4 py-2 rounded-full text-xs font-semibold border transition-all cursor-pointer whitespace-nowrap ${
                    controls.dynamicLoudness
                      ? 'bg-[#818CF8]/15 border-[#818CF8] text-[#A5B4FC]'
                      : 'bg-[#101521] border-[#25314B] text-slate-300 hover:text-white'
                  }`}
                >
                  <Waves className="w-3.5 h-3.5" />
                  {controls.dynamicLoudness ? 'Smart Loudness: ON' : 'Smart Loudness'}
                </button>

                <button
                  onClick={() => setControls((c) => ({ ...c, fastDeess: !c.fastDeess }))}
                  className={`inline-flex items-center gap-2 px-4 py-2 rounded-full text-xs font-semibold border transition-all cursor-pointer whitespace-nowrap ${
                    controls.fastDeess
                      ? 'bg-[#34D399]/15 border-[#34D399] text-[#34D399]'
                      : 'bg-[#101521] border-[#25314B] text-slate-300 hover:text-white'
                  }`}
                >
                  <Sliders className="w-3.5 h-3.5" />
                  {controls.fastDeess ? 'Anti-Squeak & De-Harsh: ON' : 'Anti-Squeak & De-Harsh'}
                </button>

                <button
                  onClick={() => setControls((c) => ({ ...c, matchLevel: !c.matchLevel }))}
                  title="Match Raw vs Enhanced volume when comparing A/B bypass"
                  className={`inline-flex items-center gap-2 px-4 py-2 rounded-full text-xs font-semibold border transition-all cursor-pointer whitespace-nowrap ${
                    controls.matchLevel
                      ? 'bg-[#F59E0B]/15 border-[#F59E0B] text-[#FBBF24]'
                      : 'bg-[#101521] border-[#25314B] text-slate-300 hover:text-white'
                  }`}
                >
                  <Activity className="w-3.5 h-3.5" />
                  {controls.matchLevel ? 'Match A/B: ON' : 'Match A/B'}
                </button>

                <button
                  onClick={() => setControls((c) => ({ ...c, autoMode: !c.autoMode }))}
                  className={`inline-flex items-center gap-2 px-4 py-2 rounded-full text-xs font-semibold border transition-all cursor-pointer whitespace-nowrap ${
                    controls.autoMode
                      ? 'bg-[#38BDF8]/15 border-[#38BDF8] text-[#38BDF8]'
                      : 'bg-[#101521] border-[#25314B] text-slate-300 hover:text-white'
                  }`}
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  {controls.autoMode ? 'Auto-AI: ON' : 'Enable Auto-AI'}
                </button>
              </div>

              {/* Direct Output Device Selector & Instant L/R Sound Verification */}
              <div className="flex flex-col sm:flex-row sm:items-center gap-2.5 pt-4 border-t border-[#1F2940]/80 min-w-0">
                <div className="flex items-center gap-2 text-xs font-medium text-slate-300 whitespace-nowrap shrink-0">
                  <Volume2 className="w-3.5 h-3.5 text-[#38BDF8]" />
                  <span>Play Audio To:</span>
                </div>
                <select
                  value={selectedOutputId}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    setSelectedOutputId(nextId);
                    setTestChimeStatus(null);
                    if (!deviceList.outputs.some((d) => d.deviceId === nextId && /cable/i.test(d.label))) {
                      void engineRef.current?.setOutputDevice(nextId);
                    }
                  }}
                  aria-label="Play audio to output device"
                  className="flex-1 min-w-0 rounded-xl bg-[#0A0D14] border border-[#243047] px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-[#38BDF8]"
                >
                  <option value="">System Default (Speakers / Headphones)</option>
                  {deviceList.outputs
                    .filter((d) => !/cable/i.test(d.label))
                    .map((d) => (
                      <option key={d.deviceId} value={d.deviceId}>
                        {d.label || `Audio Output (${d.deviceId.slice(0, 6)})`}
                      </option>
                    ))}
                </select>
                <div className="flex flex-wrap items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={handleTestOutputChime}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full text-xs font-semibold bg-[#0284C7] text-white hover:bg-[#0EA5E9] transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Play className="w-3 h-3 fill-current" />
                    Test L/R
                  </button>
                  <button
                    type="button"
                    onClick={handleDirectHtmlBeep}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full text-xs font-semibold border border-[#25314B] bg-[#101521] text-slate-100 hover:border-[#34D399] transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Volume2 className="w-3 h-3 text-[#34D399]" />
                    Direct Beep
                  </button>
                  <button
                    type="button"
                    onClick={() => handleScanDevices(true)}
                    disabled={scanningDevices}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full text-xs font-semibold border border-[#25314B] bg-[#101521] text-slate-200 hover:border-[#38BDF8] transition-colors cursor-pointer whitespace-nowrap disabled:opacity-60"
                  >
                    {scanningDevices ? 'Scanning...' : 'Find Devices'}
                  </button>
                  {selectedOutputId && (
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedOutputId('');
                        setTestChimeStatus(null);
                        void engineRef.current?.setOutputDevice('');
                      }}
                      className="inline-flex items-center gap-1.5 px-3 py-2 rounded-full text-xs font-medium border border-[#25314B] bg-[#101521] text-slate-300 hover:text-white transition-colors cursor-pointer whitespace-nowrap"
                    >
                      Use Default
                    </button>
                  )}
                </div>
              </div>
              {(activeSource || meterSnapshot.ctxState !== 'idle') && (
                <div className="flex flex-wrap items-center gap-3 -mt-1 text-xs text-slate-300">
                  <span className="whitespace-nowrap">
                    Output: <strong className={meterSnapshot.ctxState === 'running' ? 'text-[#34D399]' : 'text-amber-300'}>{meterSnapshot.ctxState}</strong> · {meterSnapshot.ctxSampleRate} Hz
                  </span>
                  {activeSource && (
                    <>
                      <div className="flex-1 min-w-[120px] max-w-[260px] h-2 rounded-full bg-[#0A0D14] border border-[#1F2940] overflow-hidden">
                        <div
                          className="h-full bg-gradient-to-r from-[#38BDF8] to-[#34D399] transition-all duration-75"
                          style={{ width: `${Math.max(0, Math.min(100, ((meterSnapshot.postRmsDb + 60) / 60) * 100))}%` }}
                        />
                      </div>
                      <span className="tabular-nums text-slate-400">
                        {meterSnapshot.postRmsDb <= -74 ? 'No signal (-∞)' : `${meterSnapshot.postRmsDb.toFixed(1)} dB`}
                      </span>
                    </>
                  )}
                </div>
              )}
              {cableOutputDetected && !selectedOutputId && (
                <div className="text-xs text-amber-300/90 -mt-1">
                  VB-Cable detected: if you hear zero sound even on Direct Beep, check Windows Sound Output is set to your Speakers/Headphones (not CABLE Input), or click Find Devices and pick your headphones.
                </div>
              )}
              {testChimeStatus && (
                <div
                  className={`text-xs -mt-2 ${
                    testChimeTone === 'err'
                      ? 'text-rose-300'
                      : testChimeTone === 'warn'
                        ? 'text-amber-300'
                        : 'text-[#34D399]'
                  }`}
                >
                  {testChimeStatus}
                </div>
              )}
              {sourceError && (
                <div className="text-xs text-rose-300 -mt-2">{sourceError}</div>
              )}
            </section>

            {/* 6 Modern Interactive Profile Tiles */}
            <section className="space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="font-display text-lg font-medium text-slate-100">Sound Profiles</h2>
                <div className="flex items-center gap-2">
                  <button
                    onClick={handleSavePreset}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs text-slate-300 bg-[#101521] border border-[#1F2940] hover:border-[#33415C] cursor-pointer"
                  >
                    <Save className="w-3.5 h-3.5" />
                    Save Preset
                  </button>
                  <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs text-slate-300 bg-[#101521] border border-[#1F2940] hover:border-[#33415C] cursor-pointer">
                    <FolderOpen className="w-3.5 h-3.5" />
                    Load Preset
                    <input
                      type="file"
                      accept=".json,application/json"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) handleLoadPreset(f);
                      }}
                    />
                  </label>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-6 gap-3">
                {PROFILES.map((prof, idx) => {
                  const Icon = PROFILE_ICONS[idx] ?? Music;
                  const accent = PROFILE_ACCENTS[idx] ?? '#38BDF8';
                  const isActive = idx === activeBlended.dominantIndex;
                  const confidence = controls.autoMode
                    ? meterSnapshot.probabilities[idx] * 100
                    : isActive
                      ? 100
                      : 0;

                  return (
                    <button
                      key={prof.id}
                      onClick={() => handleSelectProfile(idx)}
                      className={`group rounded-2xl border p-4 text-left transition-all duration-200 cursor-pointer flex flex-col justify-between gap-4 ${
                        isActive
                          ? 'bg-[#141B2B] border-[#38BDF8]/70 shadow-[0_8px_30px_rgba(56,189,248,0.12)]'
                          : 'bg-[#0F131D] border-[#1D2536] hover:bg-[#131926] hover:border-[#2B3854]'
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <div
                          className="w-9 h-9 rounded-xl flex items-center justify-center transition-colors"
                          style={{
                            backgroundColor: isActive ? `${accent}24` : '#171E2E',
                            color: isActive ? accent : '#94A3B8',
                          }}
                        >
                          <Icon className="w-4.5 h-4.5" />
                        </div>
                        <span className="font-mono text-[11px] tabular-nums text-slate-400">
                          {confidence.toFixed(0)}%
                        </span>
                      </div>

                      <div className="space-y-2">
                        <div className="font-display text-sm font-medium text-slate-100 leading-tight">
                          {prof.shortName}
                        </div>
                        <div className="h-1 w-full rounded-full bg-[#1C2436] overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${Math.max(isActive ? 12 : 0, confidence)}%`,
                              backgroundColor: isActive ? accent : '#334155',
                            }}
                          />
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>

            {/* Core Enhancers (4 Box Sliders + Live 3D Soundstage Orb) */}
            <section className="grid grid-cols-1 xl:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)] gap-5">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <RotaryDial
                  label="Bass Boost"
                  description="Harmonic sub-bass punch tuned for small speakers"
                  value={Math.round(controls.bassPunch * 100)}
                  defaultValue={75}
                  accent="#38BDF8"
                  enabled={bassEnabled}
                  onToggle={setBassEnabled}
                  onChange={(v) => setControls((c) => ({ ...c, bassPunch: v / 100 }))}
                />
                <RotaryDial
                  label="Surround Sound"
                  description="Phase-safe M/S stereo widening above 150 Hz"
                  value={Math.round(controls.spatialWidth * 100)}
                  defaultValue={72}
                  accent="#818CF8"
                  enabled={surroundEnabled}
                  onToggle={setSurroundEnabled}
                  onChange={(v) => setControls((c) => ({ ...c, spatialWidth: v / 100 }))}
                />
                <RotaryDial
                  label="Voice Clarity"
                  description="Natural center dialogue & warm presence"
                  value={Math.round(controls.vocalClarity * 100)}
                  defaultValue={60}
                  accent="#34D399"
                  enabled={vocalEnabled}
                  onToggle={setVocalEnabled}
                  onChange={(v) => setControls((c) => ({ ...c, vocalClarity: v / 100 }))}
                />
                <RotaryDial
                  label="Volume Boost"
                  description="Up to +18 dB loud boost + auto quiet-voice lift"
                  value={Math.round((controls.loudnessBoostDb / 18) * 100)}
                  defaultValue={33}
                  accent="#F59E0B"
                  enabled={boostEnabled}
                  onToggle={(on) => {
                    setBoostEnabled(on);
                    setControls((c) => ({
                      ...c,
                      nightMode: on,
                      loudnessBoostDb: on && c.loudnessBoostDb === 0 ? 9 : c.loudnessBoostDb,
                    }));
                  }}
                  onChange={(v) => {
                    setBoostEnabled(v > 0);
                    setControls((c) => ({
                      ...c,
                      loudnessBoostDb: (v / 100) * 18,
                      nightMode: v > 0,
                    }));
                  }}
                />
              </div>

              {/* 3D Soundstage Visualizer Card */}
              <div className="rounded-3xl border border-[#1F2940] bg-[#0F131D] p-5 flex flex-col justify-between gap-4">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <h3 className="font-display text-base font-medium text-white">
                      3D Soundstage
                    </h3>
                    <p className="text-xs text-slate-400">
                      Real-time stereo width &amp; vocal center image
                    </p>
                  </div>
                  <button
                    onClick={() =>
                      setControls((c) => ({ ...c, headphoneCrossfeed: !c.headphoneCrossfeed }))
                    }
                    className={`px-3 py-1.5 rounded-full text-xs font-medium border transition-all cursor-pointer whitespace-nowrap ${
                      controls.headphoneCrossfeed
                        ? 'bg-[#818CF8]/20 border-[#818CF8] text-[#C7D2FE]'
                        : 'bg-[#141A28] border-[#25314B] text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Crossfeed {controls.headphoneCrossfeed ? 'ON' : 'OFF'}
                  </button>
                </div>

                <SoundstageOrb
                  telemetryRef={telemetryRef}
                  spatialWidth={surroundEnabled ? controls.spatialWidth : 0}
                  bassPunch={bassEnabled ? controls.bassPunch : 0}
                  vocalClarity={vocalEnabled ? controls.vocalClarity : 0}
                  crossfeed={controls.headphoneCrossfeed}
                  bypass={controls.bypass}
                />

                <div className="flex items-center justify-between text-xs text-slate-400 pt-2 border-t border-[#1A2234]">
                  <span>Mono Bass Lock &lt;150 Hz</span>
                  <span className="font-mono text-slate-200 tabular-nums">
                    Crest {meterSnapshot.crestDb.toFixed(1)} dB
                  </span>
                </div>
              </div>
            </section>

            {/* Studio Fine-Tuning (3 Squeak-Free Precision Sliders) */}
            <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <RotaryDial
                label="Profile Strength"
                description="Blend AI/manual genre EQ from clean flat (0%) to full curve (100%)"
                value={Math.round(controls.genreEqAmount * 100)}
                defaultValue={80}
                accent="#60A5FA"
                enabled={controls.genreEqAmount > 0}
                onToggle={(on) => setControls((c) => ({ ...c, genreEqAmount: on ? 0.8 : 0 }))}
                onChange={(v) => setControls((c) => ({ ...c, genreEqAmount: v / 100 }))}
              />
              <RotaryDial
                label="Air Clarity"
                description="Smooth 9 kHz air shelf with auto anti-squeak pullback at high volume"
                value={Math.round(controls.airClarity * 100)}
                defaultValue={38}
                accent="#A78BFA"
                enabled={controls.airClarity > 0}
                onToggle={(on) => setControls((c) => ({ ...c, airClarity: on ? 0.38 : 0 }))}
                onChange={(v) => setControls((c) => ({ ...c, airClarity: v / 100 }))}
              />
              <RotaryDial
                label="Dynamics"
                description="Controls punchy multiband glue independent of Night Mode"
                value={Math.round(controls.dynamics * 100)}
                defaultValue={40}
                accent="#2DD4BF"
                enabled={controls.dynamics > 0}
                onToggle={(on) => setControls((c) => ({ ...c, dynamics: on ? 0.4 : 0 }))}
                onChange={(v) => setControls((c) => ({ ...c, dynamics: v / 100 }))}
              />
            </section>

            {/* Sleek Live Spectrum Visualizer Bar */}
            <section className="rounded-3xl border border-[#1F2940] bg-[#0F131D] p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="font-display text-base font-medium text-white">
                    Live Acoustic Response
                  </h3>
                  <p className="text-xs text-slate-400">
                    32-band output spectrum comparing enhanced signal against raw input
                  </p>
                </div>
                <button
                  onClick={() => setTab('eq')}
                  className="text-xs font-medium text-[#38BDF8] hover:text-[#7DD3FC] transition-colors cursor-pointer"
                >
                  Open 10-Band Equalizer →
                </button>
              </div>
              <SpectrumCanvas telemetryRef={telemetryRef} bypass={controls.bypass} />
            </section>
          </>
        )}

        {tab === 'eq' && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div>
                <h1 className="font-display text-3xl font-semibold text-white">
                  10-Band Equalizer Studio
                </h1>
                <p className="mt-1 text-sm text-slate-400">
                  Drag any glowing node directly on the curve to customize{' '}
                  <span className="text-slate-200">{activeProfile.name}</span>. Protected by a 35 Hz subsonic filter.
                </p>
              </div>
              <button
                onClick={() => setControls((c) => ({ ...c, bypass: !c.bypass }))}
                className={`px-4 py-2 rounded-full text-xs font-semibold border transition-all cursor-pointer ${
                  controls.bypass
                    ? 'bg-[#F59E0B]/15 border-[#F59E0B] text-[#FBBF24]'
                    : 'bg-[#38BDF8]/15 border-[#38BDF8] text-[#38BDF8]'
                }`}
              >
                {controls.bypass ? 'Bypassed (Raw Audio)' : 'EQ Processing Active'}
              </button>
            </div>

            <EqualizerStudio
              telemetryRef={telemetryRef}
              blendedEqDb={activeBlended.eqGainsDb}
              userOffsets={controls.eqUserOffsetDb}
              bypass={controls.bypass}
              onUpdateOffset={updateOffset}
              onResetOffsets={() =>
                setControls((c) => ({ ...c, eqUserOffsetDb: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }))
              }
              onApplyProfilePreset={handleSelectProfile}
              activeProfileIndex={activeBlended.dominantIndex}
            />
          </div>
        )}

        {tab === 'test' && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div>
                <h1 className="font-display text-3xl font-semibold text-white">
                  Sound Test &amp; A/B Comparison
                </h1>
                <p className="mt-1 text-sm text-slate-400">
                  Audition synthesized tracks, your own music files, or live mic input and compare raw vs. enhanced audio instantly.
                </p>
              </div>
              {activeSource && (
                <button
                  onClick={handleStop}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-full text-xs font-semibold bg-[#F59E0B] text-[#080A10] cursor-pointer"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                  Stop Audio
                </button>
              )}
            </div>

            {sourceError && (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
                {sourceError}
              </div>
            )}

            {/* Live Windows Speakers / VB-Cable Browser Routing (Chrome / Edge) */}
            <section className="rounded-3xl border border-[#1F2940] bg-[#0F131D] p-5 sm:p-6 space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h2 className="font-display text-lg font-medium text-white">
                    Live Windows Speakers (VB-Cable in Browser)
                  </h2>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Set Windows default playback to <span className="text-slate-200">CABLE Input</span>, choose{' '}
                    <span className="text-slate-200">CABLE Output</span> as input and your real speakers as output.
                  </p>
                </div>
                <button
                  onClick={() => handleScanDevices(true)}
                  disabled={scanningDevices}
                  className="px-3.5 py-2 rounded-full text-xs font-semibold bg-[#141C2E] border border-[#25314B] text-slate-200 hover:border-[#38BDF8] cursor-pointer disabled:opacity-60"
                >
                  {scanningDevices ? 'Scanning...' : 'Scan Audio Devices'}
                </button>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <label className="space-y-1.5 text-xs text-slate-400 block">
                  <span>Input Device (pick CABLE Output)</span>
                  <select
                    value={selectedInputId}
                    onChange={(e) => setSelectedInputId(e.target.value)}
                    className="w-full rounded-xl bg-[#0A0D14] border border-[#243047] px-3 py-2.5 text-sm text-slate-100 focus:outline-none focus:border-[#38BDF8]"
                  >
                    <option value="">Default Input Device</option>
                    {deviceList.inputs.map((d) => (
                      <option key={d.deviceId} value={d.deviceId}>
                        {d.label || `Audio Input (${d.deviceId.slice(0, 6)})`}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="space-y-1.5 text-xs text-slate-400 block">
                  <span>Output Device (pick real Speakers / Headphones)</span>
                  <select
                    value={selectedOutputId}
                    onChange={(e) => {
                      const nextId = e.target.value;
                      setSelectedOutputId(nextId);
                      if (!deviceList.outputs.some((d) => d.deviceId === nextId && /cable/i.test(d.label))) {
                        void engineRef.current?.setOutputDevice(nextId);
                      }
                    }}
                    className="w-full rounded-xl bg-[#0A0D14] border border-[#243047] px-3 py-2.5 text-sm text-slate-100 focus:outline-none focus:border-[#38BDF8]"
                  >
                    <option value="">Default Speaker Output</option>
                    {deviceList.outputs.map((d) => (
                      <option key={d.deviceId} value={d.deviceId}>
                        {d.label || `Audio Output (${d.deviceId.slice(0, 6)})`}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              {selectedOutputIsCable && (
                <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
                  Warning: Never select VB-Cable as Output—pick your physical speakers or headphones to prevent an audio feedback loop.
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <span className="text-xs text-slate-400">
                  {deviceList.supportsSinkId
                    ? 'Direct speaker switching supported in this browser (Chrome/Edge).'
                    : 'Use your system default output on Safari/Firefox, or Chrome/Edge for device switching.'}
                </span>
                {activeSource === 'device' ? (
                  <button
                    onClick={handleStop}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full text-xs font-semibold bg-[#F59E0B] text-[#080A10] cursor-pointer"
                  >
                    <Square className="w-3.5 h-3.5 fill-current" />
                    Stop Live Routing
                  </button>
                ) : (
                  <button
                    onClick={handleStartLiveDevice}
                    disabled={selectedOutputIsCable}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full text-xs font-semibold bg-[#38BDF8] text-[#080A10] hover:brightness-110 cursor-pointer disabled:opacity-50"
                  >
                    <Volume2 className="w-3.5 h-3.5" />
                    Start Live PC Audio
                  </button>
                )}
              </div>
            </section>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {SYNTH_SOURCES.map((src) => {
                const isPlaying = activeSource === src.id;
                return (
                  <button
                    key={src.id}
                    onClick={() => handleStartSynth(src.id)}
                    className={`rounded-2xl border p-5 text-left transition-all cursor-pointer flex items-start justify-between gap-3 ${
                      isPlaying
                        ? 'bg-[#141D2E] border-[#38BDF8] shadow-[0_0_24px_rgba(56,189,248,0.14)]'
                        : 'bg-[#0F131D] border-[#1D2536] hover:border-[#2F3E5E]'
                    }`}
                  >
                    <div className="space-y-1">
                      <div className="font-display text-base font-medium text-white">
                        {src.title}
                      </div>
                      <p className="text-xs text-slate-400">{src.subtitle}</p>
                    </div>
                    <div
                      className={`w-9 h-9 rounded-full flex items-center justify-center shrink-0 ${
                        isPlaying ? 'bg-[#38BDF8] text-[#080A10]' : 'bg-[#192236] text-slate-200'
                      }`}
                    >
                      <Play className="w-4 h-4 fill-current ml-0.5" />
                    </div>
                  </button>
                );
              })}

              <button
                onClick={() => fileInputRef.current?.click()}
                className={`rounded-2xl border p-5 text-left transition-all cursor-pointer flex items-start justify-between gap-3 ${
                  activeSource === 'file'
                    ? 'bg-[#141D2E] border-[#38BDF8]'
                    : 'bg-[#0F131D] border-[#1D2536] hover:border-[#2F3E5E]'
                }`}
              >
                <div className="space-y-1">
                  <div className="font-display text-base font-medium text-white">
                    Upload Music File
                  </div>
                  <p className="text-xs text-slate-400">Play local MP3, WAV, FLAC, or OGG tracks</p>
                </div>
                <div className="w-9 h-9 rounded-full bg-[#192236] text-slate-200 flex items-center justify-center shrink-0">
                  <Upload className="w-4 h-4" />
                </div>
              </button>

              <button
                onClick={handleStartMic}
                className={`rounded-2xl border p-5 text-left transition-all cursor-pointer flex items-start justify-between gap-3 ${
                  activeSource === 'mic'
                    ? 'bg-[#141D2E] border-[#38BDF8]'
                    : 'bg-[#0F131D] border-[#1D2536] hover:border-[#2F3E5E]'
                }`}
              >
                <div className="space-y-1">
                  <div className="font-display text-base font-medium text-white">
                    Live Microphone Input
                  </div>
                  <p className="text-xs text-slate-400">Test real-time vocal clarity &amp; AI detection</p>
                </div>
                <div className="w-9 h-9 rounded-full bg-[#192236] text-slate-200 flex items-center justify-center shrink-0">
                  <Mic className="w-4 h-4" />
                </div>
              </button>
            </div>

            <input
              ref={fileInputRef}
              type="file"
              accept="audio/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleUploadFile(f);
                e.target.value = '';
              }}
            />

            <div className="rounded-3xl border border-[#1F2940] bg-[#0F131D] p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h2 className="font-display text-lg font-medium text-white">
                    Live Spectrum &amp; Acoustic Metrics
                  </h2>
                  <p className="text-xs text-slate-400">
                    Active profile: <span style={{ color: activeAccent }}>{activeProfile.name}</span>
                  </p>
                </div>
                <button
                  onClick={() => setControls((c) => ({ ...c, bypass: !c.bypass }))}
                  className={`px-4 py-2 rounded-full text-xs font-semibold border transition-all cursor-pointer ${
                    controls.bypass
                      ? 'bg-[#F59E0B]/15 border-[#F59E0B] text-[#FBBF24]'
                      : 'bg-[#38BDF8]/15 border-[#38BDF8] text-[#38BDF8]'
                  }`}
                >
                  {controls.bypass ? 'Listening: Original Raw' : 'Listening: Enhanced Audio'}
                </button>
              </div>

              <SpectrumCanvas telemetryRef={telemetryRef} bypass={controls.bypass} />

              <div className="grid grid-cols-2 sm:grid-cols-5 gap-4 pt-3 border-t border-[#1A2234]">
                <div>
                  <div className="text-xs text-slate-400">Input RMS</div>
                  <div className="font-display text-xl font-semibold tabular-nums text-white mt-0.5">
                    {meterSnapshot.rmsDb <= -74 ? '-∞' : `${meterSnapshot.rmsDb.toFixed(1)} dB`}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-400">Crest Factor</div>
                  <div className="font-display text-xl font-semibold tabular-nums text-white mt-0.5">
                    {meterSnapshot.crestDb.toFixed(1)} dB
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-400">Spectral Centroid</div>
                  <div className="font-display text-xl font-semibold tabular-nums text-white mt-0.5">
                    {Math.round(meterSnapshot.centroidHz)} Hz
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-400">De-Ess / Tamer</div>
                  <div className="font-display text-xl font-semibold tabular-nums text-[#34D399] mt-0.5">
                    {Math.min(meterSnapshot.deEssGrDb, meterSnapshot.resTamerGrDb).toFixed(1)} dB
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-400">Limiter Reduction</div>
                  <div className="font-display text-xl font-semibold tabular-nums text-[#F59E0B] mt-0.5">
                    {meterSnapshot.limiterGrDb.toFixed(1)} dB
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === 'dev' && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-1 p-1 rounded-full bg-[#0F131D] border border-[#1D2536] max-w-full overflow-x-auto">
                {(
                  [
                    { id: 'chain', label: 'Windows Setup' },
                    { id: 'fpga', label: 'FPGA Q2.30 Export' },
                    { id: 'source', label: 'Python Source' },
                  ] as Array<{ id: DevSubTab; label: string }>
                ).map((item) => (
                  <button
                    key={item.id}
                    onClick={() => setDevTab(item.id)}
                    className={`px-4 py-1.5 rounded-full text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                      devTab === item.id
                        ? 'bg-[#1A2438] text-white'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>

              <button
                onClick={handleDownloadZip}
                disabled={downloadingZip}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-full text-xs font-semibold text-[#080A10] bg-[#38BDF8] hover:brightness-110 transition-all cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                {downloadingZip ? 'Packaging...' : 'Download Full ZIP'}
              </button>
            </div>

            {devTab === 'chain' && <SignalChainView />}
            {devTab === 'fpga' && (
              <FpgaInspector
                activeEqDb={activeBlended.eqGainsDb}
                activeProfileName={activeProfile.name}
              />
            )}
            {devTab === 'source' && (
              <PythonSourceView
                onDownloadZip={handleDownloadZip}
                downloadingZip={downloadingZip}
              />
            )}
          </div>
        )}
      </main>

      {/* Native Mobile Bottom Navigation Bar */}
      <nav
        aria-label="Mobile navigation"
        className="lg:hidden fixed bottom-0 inset-x-0 z-30 bg-[#0B0E16]/95 backdrop-blur-lg border-t border-[#182032] grid grid-cols-4 px-2 pt-1.5"
        style={{ paddingBottom: 'max(0.5rem, env(safe-area-inset-bottom))' }}
      >
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = tab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => setTab(item.id)}
              className={`flex flex-col items-center justify-center gap-1 py-1.5 rounded-xl transition-colors cursor-pointer min-h-[44px] ${
                isActive ? 'text-[#38BDF8]' : 'text-slate-400'
              }`}
            >
              <Icon className="w-5 h-5" />
              <span className="text-[11px] font-medium whitespace-nowrap">
                {item.id === 'dev' ? 'Setup' : item.label === 'Sound Test' ? 'Test' : item.label}
              </span>
            </button>
          );
        })}
      </nav>

      <OfflineBanner />
    </div>
  );
}
