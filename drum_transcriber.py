"""
Drum transcription pipeline:
  Audio -> Demucs (htdemucs) -> drum stem -> frequency-band onset detection -> MIDI drum pattern

Splits the drum stem into frequency bands to identify individual drum hits:
  - Kick drum:   low band    (< 250 Hz)
  - Snare drum:  mid band    (250-5000 Hz)
  - Hi-hat:      high band   (> 5000 Hz)

Supports multiple MIDI mapping presets (default: Reason/Kong).
"""

from pathlib import Path
from typing import Optional, Callable

import numpy as np
import pretty_midi

# ── Drum MIDI mapping presets ──
# Each maps: kick, snare, hihat_closed
#
# Reason Kong Drum Designer: 16 pads mapped sequentially C1-D#2
#   Pad 1 (C1)  = Kick
#   Pad 2 (C#1) = Snare
#   Pad 3 (D1)  = Closed Hi-Hat
#   Pad 4 (D#1) = Open Hi-Hat
#
# Reason Redrum: 10 channels mapped C1-A1
#   Ch1 (C1)  = Kick
#   Ch2 (C#1) = Snare alt
#   Ch3 (D1)  = Snare
#   Ch5 (E1)  = Closed Hi-Hat
#   Ch6 (F1)  = Open Hi-Hat
#
# GM Standard (General MIDI Percussion):
#   Bass Drum 1 = 36, Snare = 38, Closed HH = 42

DRUM_MAPS = {
    "reason": {                     # Kong Drum Designer (default)
        "name": "Reason / Kong",
        "kick": 36,                 # C1  - Pad 1
        "snare": 37,                # C#1 - Pad 2
        "hihat_closed": 38,         # D1  - Pad 3
    },
    "redrum": {                     # Reason Redrum
        "name": "Reason / Redrum",
        "kick": 36,                 # C1  - Ch1
        "snare": 38,                # D1  - Ch3
        "hihat_closed": 40,         # E1  - Ch5
    },
    "gm": {                         # General MIDI standard
        "name": "General MIDI",
        "kick": 36,                 # C2 (Bass Drum 1)
        "snare": 38,                # D2 (Acoustic Snare)
        "hihat_closed": 42,         # F#2 (Closed Hi-Hat)
    },
}

DEFAULT_MAP = "reason"

# Frequency band boundaries (Hz)
KICK_UPPER = 250
SNARE_UPPER = 5000

DEFAULT_VELOCITY = 100


def get_drum_map(preset: str) -> dict:
    """Get a drum mapping preset by name. Raises ValueError if unknown."""
    key = preset.lower().strip()
    if key not in DRUM_MAPS:
        available = ", ".join(DRUM_MAPS.keys())
        raise ValueError(f"Unknown drum map '{preset}'. Available: {available}")
    return DRUM_MAPS[key]


def list_drum_maps() -> dict:
    """Return all available drum mapping presets."""
    return {k: v["name"] for k, v in DRUM_MAPS.items()}


def detect_bpm(audio_path: Path, verbose: bool = False) -> float:
    """Detect BPM of an audio file using librosa beat tracking."""
    import librosa

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=60)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

    # librosa can return an array or scalar depending on version
    bpm = float(np.atleast_1d(tempo)[0])
    # Round to nearest integer; fallback to 120 if detection fails
    bpm = round(bpm)
    if bpm < 20:
        bpm = 120

    if verbose:
        print(f"  Detected BPM: {bpm}")

    return float(bpm)


def separate_all_stems(
    audio_path: Path,
    device: str = "cpu",
    model_name: str = "htdemucs",
    verbose: bool = False,
    on_progress: Optional[Callable[[str], None]] = None,
) -> tuple:
    """
    Run Demucs to separate all stems.
    Returns (stems_dict, sample_rate) where stems_dict maps
    stem name -> numpy array of shape (channels, samples).
    Stem names: 'drums', 'bass', 'vocals', 'other'.
    """
    import torch
    import librosa
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    from demucs.audio import convert_audio

    def _status(msg):
        if verbose:
            print(msg)
        if on_progress:
            on_progress(msg)

    _status(f"  Loading Demucs {model_name} model...")

    model = get_model(model_name)
    model.to(device)
    model.eval()

    sr = model.samplerate  # 44100

    _status(f"  Loading audio: {audio_path.name}")

    audio_np, orig_sr = librosa.load(str(audio_path), sr=None, mono=False)
    if audio_np.ndim == 1:
        audio_np = np.stack([audio_np, audio_np])  # mono -> stereo
    wav = torch.from_numpy(audio_np).float()
    wav = convert_audio(wav, orig_sr, sr, model.audio_channels)

    duration = wav.shape[-1] / sr
    _status(f"  Audio: {duration:.1f}s, {sr}Hz")
    _status(f"  Running stem separation...")

    wav = wav.unsqueeze(0).to(device)

    with torch.no_grad():
        sources = apply_model(
            model, wav,
            shifts=0,
            split=True,
            overlap=0.25,
            progress=verbose,
            device=device,
        )

    # sources shape: (1, num_sources, channels, samples)
    stems = {}
    for i, name in enumerate(model.sources):
        stems[name] = sources[0, i].cpu().numpy()  # (channels, samples)

    _status(f"  Stems separated: {', '.join(model.sources)}")

    return stems, sr


def separate_drums(
    audio_path: Path,
    device: str = "cpu",
    model_name: str = "htdemucs",
    verbose: bool = False,
    on_progress: Optional[Callable[[str], None]] = None,
) -> tuple:
    """
    Run Demucs to extract the drum stem.
    Returns (drum_audio_mono_numpy, sample_rate).
    """
    stems, sr = separate_all_stems(
        audio_path, device=device, model_name=model_name,
        verbose=verbose, on_progress=on_progress,
    )
    drum_mono = stems["drums"].mean(axis=0)  # stereo -> mono
    return drum_mono, sr


def detect_onsets_in_band(
    audio: np.ndarray,
    sr: int,
    low_freq: Optional[float],
    high_freq: Optional[float],
    onset_strength_threshold: float = 0.3,
    verbose: bool = False,
    band_name: str = "",
) -> np.ndarray:
    """
    Filter audio to a frequency band and detect onsets.
    Returns array of onset times in seconds.
    """
    import librosa
    from scipy.signal import butter, sosfilt

    nyquist = sr / 2.0
    if low_freq and high_freq:
        sos = butter(4, [low_freq / nyquist, high_freq / nyquist], btype="band", output="sos")
    elif high_freq:
        sos = butter(4, high_freq / nyquist, btype="low", output="sos")
    elif low_freq:
        sos = butter(4, low_freq / nyquist, btype="high", output="sos")
    else:
        sos = None

    if sos is not None:
        filtered = sosfilt(sos, audio).astype(np.float32)
    else:
        filtered = audio

    onset_env = librosa.onset.onset_strength(y=filtered, sr=sr)
    if onset_env.max() > 0:
        onset_env = onset_env / onset_env.max()

    onsets = librosa.onset.onset_detect(
        y=filtered, sr=sr,
        onset_envelope=onset_env,
        delta=onset_strength_threshold,
        units="time",
    )

    if verbose and len(onsets) > 0:
        print(f"    {band_name}: {len(onsets)} hits detected")

    return onsets


def onsets_to_velocities(
    audio: np.ndarray,
    sr: int,
    onset_times: np.ndarray,
    low_freq: Optional[float],
    high_freq: Optional[float],
) -> list:
    """Estimate velocity for each onset based on local energy."""
    from scipy.signal import butter, sosfilt

    nyquist = sr / 2.0
    if low_freq and high_freq:
        sos = butter(4, [low_freq / nyquist, high_freq / nyquist], btype="band", output="sos")
    elif high_freq:
        sos = butter(4, high_freq / nyquist, btype="low", output="sos")
    elif low_freq:
        sos = butter(4, low_freq / nyquist, btype="high", output="sos")
    else:
        sos = None

    if sos is not None:
        filtered = sosfilt(sos, audio).astype(np.float32)
    else:
        filtered = audio

    frame_length = int(0.03 * sr)  # 30ms window
    velocities = []
    for t in onset_times:
        center = int(t * sr)
        start = max(0, center - frame_length // 2)
        end = min(len(filtered), center + frame_length // 2)
        chunk = filtered[start:end]
        rms = np.sqrt(np.mean(chunk ** 2)) if len(chunk) > 0 else 0
        velocities.append(rms)

    if not velocities:
        return []

    max_rms = max(velocities) if max(velocities) > 0 else 1.0
    midi_velocities = [int(40 + 87 * (v / max_rms)) for v in velocities]
    return midi_velocities


def build_drum_midi(
    kick_onsets: np.ndarray,
    snare_onsets: np.ndarray,
    hihat_onsets: np.ndarray,
    kick_velocities: list,
    snare_velocities: list,
    hihat_velocities: list,
    drum_map: dict,
    tempo: float = 120.0,
    note_duration: float = 0.05,
    fixed_velocity: bool = False,
) -> pretty_midi.PrettyMIDI:
    """Build a MIDI file with drum hits using the given drum_map preset."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    drum_inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")

    def add_hits(onsets, velocities, pitch):
        for i, t in enumerate(onsets):
            if fixed_velocity:
                vel = 127
            else:
                vel = velocities[i] if i < len(velocities) else DEFAULT_VELOCITY
                vel = max(1, min(127, vel))
            note = pretty_midi.Note(
                velocity=vel,
                pitch=pitch,
                start=float(t),
                end=float(t) + note_duration,
            )
            drum_inst.notes.append(note)

    add_hits(kick_onsets, kick_velocities, drum_map["kick"])
    add_hits(snare_onsets, snare_velocities, drum_map["snare"])
    add_hits(hihat_onsets, hihat_velocities, drum_map["hihat_closed"])

    drum_inst.notes.sort(key=lambda n: n.start)
    midi.instruments.append(drum_inst)

    return midi


def transcribe_drums(
    audio_path: Path,
    output_path: Optional[Path] = None,
    onset_sensitivity: float = 0.3,
    midi_tempo: Optional[float] = None,
    auto_bpm: bool = True,
    drum_map_preset: str = DEFAULT_MAP,
    device: str = "cpu",
    model_name: str = "htdemucs",
    fixed_velocity: bool = False,
    verbose: bool = False,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    Full drum transcription pipeline:
      1. (Optional) Auto-detect BPM
      2. Demucs -> extract drum stem
      3. Split into frequency bands (kick / snare / hi-hat)
      4. Onset detection per band
      5. Build drum MIDI using the selected mapping preset

    Returns path to the output MIDI file.
    """
    drum_map = get_drum_map(drum_map_preset)

    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if output_path is None:
        output_path = audio_path.with_name(audio_path.stem + "_drums.mid")
    output_path = Path(output_path)

    def _status(msg):
        if verbose:
            print(msg)
        if on_progress:
            on_progress(msg)

    # Step 0: Auto BPM
    if midi_tempo is None or auto_bpm:
        _status("[1/4] Detecting BPM...")
        detected = detect_bpm(audio_path, verbose=verbose)
        if midi_tempo is None:
            midi_tempo = detected
        _status(f"  BPM: {int(midi_tempo)}")
    step_offset = 1 if (midi_tempo is not None) else 0

    # Step 1: Separate drums
    _status(f"[{1+step_offset}/4] Separating drum stem with Demucs {model_name}...")
    drum_audio, sr = separate_drums(
        audio_path, device=device, model_name=model_name,
        verbose=verbose, on_progress=on_progress,
    )

    # Step 2: Onset detection per frequency band
    _status(f"[{2+step_offset}/4] Detecting drum hits per frequency band...")

    kick_onsets = detect_onsets_in_band(
        drum_audio, sr, low_freq=None, high_freq=KICK_UPPER,
        onset_strength_threshold=onset_sensitivity,
        verbose=verbose, band_name="Kick (<250Hz)",
    )
    snare_onsets = detect_onsets_in_band(
        drum_audio, sr, low_freq=KICK_UPPER, high_freq=SNARE_UPPER,
        onset_strength_threshold=onset_sensitivity,
        verbose=verbose, band_name="Snare (250-5kHz)",
    )
    hihat_onsets = detect_onsets_in_band(
        drum_audio, sr, low_freq=SNARE_UPPER, high_freq=None,
        onset_strength_threshold=onset_sensitivity,
        verbose=verbose, band_name="Hi-hat (>5kHz)",
    )

    kick_vel = onsets_to_velocities(drum_audio, sr, kick_onsets, None, KICK_UPPER)
    snare_vel = onsets_to_velocities(drum_audio, sr, snare_onsets, KICK_UPPER, SNARE_UPPER)
    hihat_vel = onsets_to_velocities(drum_audio, sr, hihat_onsets, SNARE_UPPER, None)

    # Step 3: Build MIDI
    total = len(kick_onsets) + len(snare_onsets) + len(hihat_onsets)
    _status(f"[{3+step_offset}/4] Building drum MIDI ({total} hits)...")

    midi = build_drum_midi(
        kick_onsets, snare_onsets, hihat_onsets,
        kick_vel, snare_vel, hihat_vel,
        drum_map=drum_map,
        tempo=midi_tempo,
        fixed_velocity=fixed_velocity,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(output_path))

    summary = (
        f"  Map: {drum_map['name']} (kick={drum_map['kick']}, snare={drum_map['snare']}, hh={drum_map['hihat_closed']})\n"
        f"  Kick: {len(kick_onsets)} | Snare: {len(snare_onsets)} | Hi-hat: {len(hihat_onsets)} | BPM: {int(midi_tempo)}"
    )
    _status(summary)

    return output_path
