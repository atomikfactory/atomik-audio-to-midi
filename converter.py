"""Core audio-to-MIDI conversion engine wrapping Spotify's basic-pitch and Meta's Demucs."""

import logging
import subprocess
import tempfile
import re
import shutil
from pathlib import Path
from typing import Optional, Callable

# Suppress warnings about unused ML backends (we use ONNX)
logging.getLogger("root").setLevel(logging.ERROR)

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".mp4", ".wma", ".aac", ".webm", ".opus"}

# Recommended basic-pitch defaults, tuned to produce cleaner, less cluttered
# transcriptions than the library's own (looser) defaults.
DEFAULT_ONSET_THRESHOLD = 0.65
DEFAULT_FRAME_THRESHOLD = 0.4
DEFAULT_MIN_NOTE_LENGTH = 150.0

# Frequency crossover between the "bass" and "other" (lead) stems, used to
# filter out cross-talk (e.g. bass harmonics detected an octave too high in
# the bass stem, or low-end bleed detected as notes in the lead stem).
# C3 (scientific pitch, MIDI 48) = 130.81 Hz, chosen to sit above a bass
# guitar's open strings (E1=41Hz .. G2=98Hz) while still filtering out
# octave-detection artifacts and unrelated low-end bleed in the lead stem.
STEM_FREQUENCY_SPLIT_HZ = 130.81

FIXED_VELOCITY = 127


def _apply_fixed_velocity(midi_data) -> None:
    """Set every note's velocity to FIXED_VELOCITY (127) in place."""
    for instrument in midi_data.instruments:
        for note in instrument.notes:
            note.velocity = FIXED_VELOCITY


def _strip_pitch_bends(midi_data) -> None:
    """Remove all pitch bend automation (basic-pitch's contour/glide data) in place."""
    for instrument in midi_data.instruments:
        instrument.pitch_bends = []


def is_url(text: str) -> bool:
    return bool(re.match(r"https?://", text.strip()))


def download_audio(url: str, output_dir: Path, verbose: bool = False) -> Path:
    """Download audio from a URL (YouTube, etc.) using yt-dlp. Returns path to audio file."""
    yt_dlp = shutil.which("yt-dlp")
    if yt_dlp is None:
        raise RuntimeError(
            "yt-dlp is not installed. Install it with: pip install yt-dlp"
        )

    output_template = str(output_dir / "%(title).80s.%(ext)s")

    cmd = [
        yt_dlp,
        "--extract-audio",
        "--audio-format", "wav",
        "--audio-quality", "0",
        "--output", output_template,
        "--no-playlist",
        "--no-overwrites",
        url.strip(),
    ]

    if verbose:
        print(f"  Downloading: {url}")

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp failed:\n{result.stderr}")

    wav_files = sorted(output_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not wav_files:
        raise RuntimeError("yt-dlp completed but no audio file was found.")
    return wav_files[0]


def convert_audio_to_midi(
    audio_path: Path,
    output_path: Optional[Path] = None,
    onset_threshold: float = DEFAULT_ONSET_THRESHOLD,
    frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
    minimum_note_length: float = DEFAULT_MIN_NOTE_LENGTH,
    minimum_frequency: Optional[float] = None,
    maximum_frequency: Optional[float] = None,
    midi_tempo: float = 120.0,
    fixed_velocity: bool = False,
    verbose: bool = False,
) -> Path:
    """Convert an audio file to MIDI using basic-pitch. Returns path to the MIDI file."""
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH

    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    if output_path is None:
        output_path = audio_path.with_suffix(".mid")
    output_path = Path(output_path)

    if verbose:
        print(f"  Converting: {audio_path.name}")
        print(f"  Model: ICASSP 2022 (ONNX)")
        print(f"  Onset threshold: {onset_threshold}, Frame threshold: {frame_threshold}")

    _, midi_data, note_events = predict(
        audio_path=str(audio_path),
        model_or_model_path=ICASSP_2022_MODEL_PATH,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length=minimum_note_length,
        minimum_frequency=minimum_frequency,
        maximum_frequency=maximum_frequency,
        multiple_pitch_bends=False,
        melodia_trick=True,
        midi_tempo=midi_tempo,
    )

    _strip_pitch_bends(midi_data)
    if fixed_velocity:
        _apply_fixed_velocity(midi_data)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    midi_data.write(str(output_path))

    if verbose:
        print(f"  Notes detected: {len(note_events)}")
        if note_events:
            pitches = [n[2] for n in note_events]
            print(f"  Pitch range: MIDI {min(pitches)}-{max(pitches)}")

    return output_path


def resolve_audio_source(source: str, verbose: bool = False) -> tuple:
    """
    Resolve a source string (file path or URL) to a local audio file path.
    Returns (audio_path: Path, tmp_dir: Path | None).
    Caller must clean up tmp_dir if not None.
    """
    source = source.strip()
    if is_url(source):
        if verbose:
            print("Downloading audio from URL...")
        tmp_dir = Path(tempfile.mkdtemp(prefix="audio2midi_"))
        audio_path = download_audio(source, tmp_dir, verbose=verbose)
        return audio_path, tmp_dir
    else:
        return Path(source), None


def process_input(
    source: str,
    output_path: Optional[str] = None,
    onset_threshold: float = DEFAULT_ONSET_THRESHOLD,
    frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
    minimum_note_length: float = DEFAULT_MIN_NOTE_LENGTH,
    minimum_frequency: Optional[float] = None,
    maximum_frequency: Optional[float] = None,
    midi_tempo: float = 120.0,
    fixed_velocity: bool = False,
    verbose: bool = False,
) -> Path:
    """
    Process any input source (file path or URL) and produce a MIDI file.
    Returns the path to the output MIDI file.
    """
    audio_path, tmp_dir = resolve_audio_source(source, verbose=verbose)
    try:
        if verbose:
            print("Converting to MIDI...")
        out = output_path
        if out is None and tmp_dir is not None:
            out = str(Path.cwd() / audio_path.with_suffix(".mid").name)
        return convert_audio_to_midi(
            audio_path=audio_path,
            output_path=Path(out) if out else None,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=minimum_note_length,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            midi_tempo=midi_tempo,
            fixed_velocity=fixed_velocity,
            verbose=verbose,
        )
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def process_drums(
    source: str,
    output_path: Optional[str] = None,
    onset_sensitivity: float = 0.3,
    midi_tempo: Optional[float] = None,
    auto_bpm: bool = True,
    drum_map_preset: str = "reason",
    device: str = "cpu",
    model_name: str = "htdemucs",
    fixed_velocity: bool = False,
    verbose: bool = False,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Path:
    """
    Full drum transcription pipeline: Demucs -> drum stem -> onset detection -> MIDI.
    Accepts file path or URL. Returns path to the output drum MIDI file.
    """
    from drum_transcriber import transcribe_drums

    audio_path, tmp_dir = resolve_audio_source(source, verbose=verbose)
    try:
        out = output_path
        if out is None and tmp_dir is not None:
            out = str(Path.cwd() / (audio_path.stem + "_drums.mid"))
        return transcribe_drums(
            audio_path=audio_path,
            output_path=Path(out) if out else None,
            onset_sensitivity=onset_sensitivity,
            midi_tempo=midi_tempo,
            auto_bpm=auto_bpm,
            drum_map_preset=drum_map_preset,
            device=device,
            model_name=model_name,
            fixed_velocity=fixed_velocity,
            verbose=verbose,
            on_progress=on_progress,
        )
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# Stem name -> friendly label for output filenames
STEM_LABELS = {
    "drums": "drums",
    "bass": "bass",
    "vocals": "vocals",
    "other": "lead",
}


def process_stems(
    source: str,
    output_dir: Optional[str] = None,
    onset_threshold: float = DEFAULT_ONSET_THRESHOLD,
    frame_threshold: float = DEFAULT_FRAME_THRESHOLD,
    minimum_note_length: float = DEFAULT_MIN_NOTE_LENGTH,
    midi_tempo: Optional[float] = None,
    auto_bpm: bool = True,
    drum_map_preset: str = "reason",
    onset_sensitivity: float = 0.3,
    device: str = "cpu",
    fixed_velocity: bool = False,
    verbose: bool = False,
    on_progress: Optional[Callable[[str], None]] = None,
) -> list:
    """
    Full stem separation pipeline:
      1. Demucs -> separate all stems (drums, bass, vocals, other)
      2. Drum stem -> drum transcriber -> kick/snare/hh MIDI
      3. Each melodic stem -> basic-pitch -> pitched MIDI

    Returns list of output MIDI file paths.
    """
    import soundfile as sf
    from drum_transcriber import (
        separate_all_stems, detect_bpm,
        detect_onsets_in_band, onsets_to_velocities, build_drum_midi,
        get_drum_map, KICK_UPPER, SNARE_UPPER,
    )
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH

    audio_path, tmp_dir = resolve_audio_source(source, verbose=verbose)

    try:
        def _status(msg):
            if verbose:
                print(msg)
            if on_progress:
                on_progress(msg)

        base_name = audio_path.stem
        if output_dir is None:
            out_dir = audio_path.parent if tmp_dir is None else Path.cwd()
        else:
            out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Step 1: BPM detection
        if midi_tempo is None or auto_bpm:
            _status("[1/4] Detecting BPM...")
            detected_bpm = detect_bpm(audio_path, verbose=verbose)
            if midi_tempo is None:
                midi_tempo = detected_bpm
            _status(f"  BPM: {int(midi_tempo)}")

        # Step 2: Full mix MIDI
        _status("[2/4] Transcribing full mix with basic-pitch...")
        full_midi_path = out_dir / f"{base_name}-full.mid"
        _, midi_data, note_events = predict(
            audio_path=str(audio_path),
            model_or_model_path=ICASSP_2022_MODEL_PATH,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=minimum_note_length,
            multiple_pitch_bends=False,
            melodia_trick=True,
            midi_tempo=midi_tempo,
        )
        _strip_pitch_bends(midi_data)
        if fixed_velocity:
            _apply_fixed_velocity(midi_data)
        midi_data.write(str(full_midi_path))
        _status(f"  full: {len(note_events)} notes -> {full_midi_path.name}")
        output_paths = [full_midi_path]

        # Step 3: Demucs separation
        _status("[3/4] Separating stems with Demucs...")
        stems, sr = separate_all_stems(
            audio_path, device=device, verbose=verbose, on_progress=on_progress,
        )

        # Write stems to temp WAVs so basic-pitch can read them
        stems_dir = Path(tempfile.mkdtemp(prefix="audio2midi_stems_"))
        stem_wav_paths = {}
        for sname, audio_data in stems.items():
            wav_path = stems_dir / f"{sname}.wav"
            sf.write(str(wav_path), audio_data.T, sr)  # (channels, samples) -> (samples, channels)
            stem_wav_paths[sname] = wav_path

        # Step 4: Convert each stem to MIDI
        _status("[4/4] Converting stems to MIDI...")

        for sname, wav_path in stem_wav_paths.items():
            label = STEM_LABELS.get(sname, sname)
            midi_path = out_dir / f"{base_name}-{label}.mid"

            if sname == "drums":
                _status(f"  {label}: drum transcription...")
                drum_audio = stems[sname].mean(axis=0)  # mono
                drum_map = get_drum_map(drum_map_preset)

                kick_onsets = detect_onsets_in_band(
                    drum_audio, sr, None, KICK_UPPER,
                    onset_strength_threshold=onset_sensitivity,
                    verbose=verbose, band_name="Kick",
                )
                snare_onsets = detect_onsets_in_band(
                    drum_audio, sr, KICK_UPPER, SNARE_UPPER,
                    onset_strength_threshold=onset_sensitivity,
                    verbose=verbose, band_name="Snare",
                )
                hihat_onsets = detect_onsets_in_band(
                    drum_audio, sr, SNARE_UPPER, None,
                    onset_strength_threshold=onset_sensitivity,
                    verbose=verbose, band_name="HiHat",
                )

                kick_vel = onsets_to_velocities(drum_audio, sr, kick_onsets, None, KICK_UPPER)
                snare_vel = onsets_to_velocities(drum_audio, sr, snare_onsets, KICK_UPPER, SNARE_UPPER)
                hihat_vel = onsets_to_velocities(drum_audio, sr, hihat_onsets, SNARE_UPPER, None)

                midi_data = build_drum_midi(
                    kick_onsets, snare_onsets, hihat_onsets,
                    kick_vel, snare_vel, hihat_vel,
                    drum_map=drum_map,
                    tempo=midi_tempo,
                    fixed_velocity=fixed_velocity,
                )
                midi_data.write(str(midi_path))
                total = len(kick_onsets) + len(snare_onsets) + len(hihat_onsets)
                _status(f"  {label}: {total} drum hits -> {midi_path.name}")
            else:
                # Constrain the bass/lead stems to their expected registers so
                # cross-talk (bass harmonics detected in the lead stem, or
                # low-end bleed detected as bass-stem notes) gets filtered out
                # before basic-pitch even looks for it.
                stem_min_freq = STEM_FREQUENCY_SPLIT_HZ if sname == "other" else None
                stem_max_freq = STEM_FREQUENCY_SPLIT_HZ if sname == "bass" else None

                _status(f"  {label}: basic-pitch transcription...")
                _, midi_data, note_events = predict(
                    audio_path=str(wav_path),
                    model_or_model_path=ICASSP_2022_MODEL_PATH,
                    onset_threshold=onset_threshold,
                    frame_threshold=frame_threshold,
                    minimum_note_length=minimum_note_length,
                    minimum_frequency=stem_min_freq,
                    maximum_frequency=stem_max_freq,
                    multiple_pitch_bends=False,
                    melodia_trick=True,
                    midi_tempo=midi_tempo,
                )
                _strip_pitch_bends(midi_data)
                if fixed_velocity:
                    _apply_fixed_velocity(midi_data)
                midi_data.write(str(midi_path))
                _status(f"  {label}: {len(note_events)} notes -> {midi_path.name}")

            output_paths.append(midi_path)

        shutil.rmtree(stems_dir, ignore_errors=True)

        _status(f"  All done: {len(output_paths)} MIDI files")
        return output_paths

    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)
