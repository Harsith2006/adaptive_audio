# Adaptive Audio Engine (Windows Real-Time DSP & AI Golden Reference)

Real-time, low-latency stereo audio DSP & adaptive AI engine targeting **48,000 Hz / 512-sample blocks (~10.67 ms)** via VB-Cable on Windows, structured as a fixed-point-ready golden reference model for future Verilog/FPGA implementation.

## Quick Setup (Windows PowerShell)

```powershell
cd adaptive_audio_engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Step 1: Audio Device Discovery

```powershell
python check_devices.py
```

Verify both `CABLE Output (VB-Audio Virtual Cable)` and your physical output (`Realtek Speakers` / `Headphones`) show **YES** for 48,000 Hz stereo.

## Step 2: Windows Routing

1. Install **VB-CABLE** from `https://vb-audio.com/Cable/` and reboot.
2. Set Windows Default Playback Device to **`CABLE Input (VB-Audio Virtual Cable)`**.
3. In Sound Control Panel, confirm both **CABLE Input** and **CABLE Output** use **24-bit, 48000 Hz**.

## Step 3: Self-Test & Launch

```powershell
python self_test.py
python main.py
```

## FPGA Fixed-Point Notes

- `dsp/biquad.py` exports every second-order section (35 Hz HPF + 10 parametric EQ bands) as signed **Q2.30** 32-bit integers via `eq.export_fpga_table()`.
- Difference equations strictly follow **Direct-Form II Transposed (DF2T)** so hardware multipliers/accumulators map directly to single-cycle pipelined DSP slices (`DSP48E1/E2`) without coefficient-change clicks.
