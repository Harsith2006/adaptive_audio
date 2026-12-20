"""
Hardware audio device discovery utility for Windows (WASAPI / WDM-KS / MME).

Detects exact device indices for VB-Cable ("CABLE Output") and the active
physical playback device (Realtek Speakers / Headphones), confirming 48,000 Hz
stereo support.
"""

from __future__ import annotations

import sys
from typing import Dict, List, Optional, Tuple

try:
    import sounddevice as sd
except ImportError as exc:
    print(f"[ERROR] sounddevice not installed: {exc}")
    print("Run: pip install sounddevice")
    sys.exit(1)

TARGET_SR = 48_000
TARGET_CHANNELS = 2
PREFERRED_HOSTAPI_ORDER = ("Windows WASAPI", "Windows WDM-KS", "Windows DirectSound", "MME")


def _hostapi_rank(name: str) -> int:
    for rank, preferred in enumerate(PREFERRED_HOSTAPI_ORDER):
        if preferred.lower() in name.lower():
            return rank
    return len(PREFERRED_HOSTAPI_ORDER)


def check_48k_stereo(device_index: int, is_input: bool) -> bool:
    """Confirm whether a device supports 48 kHz 2-channel audio."""
    try:
        if is_input:
            sd.check_input_settings(
                device=device_index,
                samplerate=TARGET_SR,
                channels=TARGET_CHANNELS,
                dtype="float32",
            )
        else:
            sd.check_output_settings(
                device=device_index,
                samplerate=TARGET_SR,
                channels=TARGET_CHANNELS,
                dtype="float32",
            )
        return True
    except Exception:
        return False


def discover_devices() -> Dict[str, Optional[dict]]:
    """Return all devices and best-matched input (VB-Cable) & physical output."""
    hostapis = sd.query_hostapis()
    devices = sd.query_devices()

    default_in, default_out = sd.default.device
    all_entries: List[dict] = []
    cable_candidates: List[Tuple[int, dict]] = []
    output_candidates: List[Tuple[int, dict]] = []

    for idx, dev in enumerate(devices):
        api_name = hostapis[dev["hostapi"]]["name"]
        entry = {
            "index": idx,
            "name": dev["name"],
            "hostapi": api_name,
            "max_in": dev["max_input_channels"],
            "max_out": dev["max_output_channels"],
            "default_sr": dev["default_samplerate"],
            "supports_48k_in": dev["max_input_channels"] >= 2 and check_48k_stereo(idx, True),
            "supports_48k_out": dev["max_output_channels"] >= 2 and check_48k_stereo(idx, False),
        }
        all_entries.append(entry)

        name_l = dev["name"].lower()
        rank = _hostapi_rank(api_name)
        if "cable output" in name_l and entry["supports_48k_in"]:
            cable_candidates.append((rank, entry))
        if (
            dev["max_output_channels"] >= 2
            and entry["supports_48k_out"]
            and "cable input" not in name_l
            and "vb-audio" not in name_l
        ):
            is_default_bonus = 0 if idx == default_out else 1
            output_candidates.append((rank * 2 + is_default_bonus, entry))

    cable_candidates.sort(key=lambda pair: pair[0])
    output_candidates.sort(key=lambda pair: pair[0])

    return {
        "cable_input": cable_candidates[0][1] if cable_candidates else None,
        "physical_output": output_candidates[0][1] if output_candidates else None,
        "all_outputs": [entry for _, entry in output_candidates],
        "all_devices": all_entries,
        "default_in": default_in,
        "default_out": default_out,
    }


def main() -> None:
    print("=" * 78)
    print("ADAPTIVE AUDIO ENGINE - HARDWARE DEVICE DISCOVERY (48,000 Hz STEREO)")
    print("=" * 78)

    result = discover_devices()
    print(f"\nFound {len(result['all_devices'])} audio endpoints:\n")
    print(f"{'IDX':>3} | {'HOST API':<20} | {'IN/OUT':<7} | {'48k IN':<6} | {'48k OUT':<7} | NAME")
    print("-" * 78)
    for d in result["all_devices"]:
        in_ok = "YES" if d["supports_48k_in"] else "-"
        out_ok = "YES" if d["supports_48k_out"] else "-"
        io = f"{d['max_in']}/{d['max_out']}"
        print(f"{d['index']:>3} | {d['hostapi']:<20} | {io:<7} | {in_ok:<6} | {out_ok:<7} | {d['name']}")

    print("\n" + "=" * 78)
    cable = result["cable_input"]
    phys_out = result["physical_output"]

    if cable:
        print(f"[OK] VB-Cable Capture : [{cable['index']}] {cable['name']} ({cable['hostapi']})")
    else:
        print("[WARN] 'CABLE Output' (48 kHz stereo) not found.")
        print("       Install VB-CABLE from https://vb-audio.com/Cable/ and reboot.")

    if phys_out:
        print(f"[OK] Physical Output  : [{phys_out['index']}] {phys_out['name']} ({phys_out['hostapi']})")
    else:
        print("[WARN] No physical 48 kHz stereo output device found.")

    print("\nWindows Routing Checklist:")
    print("  1. Set Windows Default Playback Device -> 'CABLE Input (VB-Audio Virtual Cable)'")
    print("  2. Ensure both 'CABLE Input' & 'CABLE Output' are set to 24-bit, 48000 Hz")
    print("  3. Run: python main.py")
    print("=" * 78)


if __name__ == "__main__":
    main()
