#!/usr/bin/env python3
"""
audio-to-midi -- CLI tool for converting audio files and YouTube URLs to MIDI.

Powered by Spotify's basic-pitch ML model and Meta's Demucs.

Usage:
    python cli.py song.wav                          # melodic -> song.mid
    python cli.py song.mp3 -o output.mid            # custom output path
    python cli.py https://youtube.com/watch?v=...   # YouTube -> MIDI
    python cli.py song.wav --drums                  # drum transcription
    python cli.py song.wav --stems                  # all stems -> per-stem MIDI
"""

import argparse
import sys
import time

from converter import (
    process_input, process_drums, process_stems,
    DEFAULT_ONSET_THRESHOLD, DEFAULT_FRAME_THRESHOLD, DEFAULT_MIN_NOTE_LENGTH,
)


BANNER = """
  +------------------------------------------+
  |  audio-to-midi                           |
  |  Powered by basic-pitch + Demucs         |
  +------------------------------------------+
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio-to-midi",
        description="Convert audio files or YouTube URLs to clean MIDI files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  %(prog)s song.wav                         # melodic transcription
  %(prog)s song.mp3 -o melody.mid
  %(prog)s "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
  %(prog)s input.flac --onset 0.6 --frame 0.4 --tempo 140
  %(prog)s song.wav --drums                 # drum pattern + auto BPM
  %(prog)s song.wav --drums --map gm        # GM drum mapping
  %(prog)s song.wav --stems                 # separate all stems -> per-stem MIDI
  %(prog)s song.wav --stems -o ./output/    # stems to output directory
        """,
    )

    parser.add_argument(
        "source",
        help="Audio file path or URL (YouTube, SoundCloud, etc.)",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output path: file (.mid) for melodic/drums, directory for --stems.",
    )

    # Mode selection
    mode = parser.add_argument_group("mode")
    mode.add_argument(
        "--drums", action="store_true",
        help="Drum transcription mode: Demucs -> drum stem -> onset detection.",
    )
    mode.add_argument(
        "--stems", action="store_true",
        help="Stem separation mode: Demucs -> all stems -> per-stem MIDI. "
             "Outputs: <name>-drums.mid, <name>-bass.mid, <name>-vocals.mid, <name>-lead.mid",
    )

    # Melodic tuning (basic-pitch)
    melodic = parser.add_argument_group("melodic tuning (basic-pitch)")
    melodic.add_argument(
        "--onset", type=float, default=DEFAULT_ONSET_THRESHOLD,
        help=f"Onset detection threshold 0.0-1.0 (default: {DEFAULT_ONSET_THRESHOLD}). Lower = more notes.",
    )
    melodic.add_argument(
        "--frame", type=float, default=DEFAULT_FRAME_THRESHOLD,
        help=f"Frame activation threshold 0.0-1.0 (default: {DEFAULT_FRAME_THRESHOLD}). Lower = more notes.",
    )
    melodic.add_argument(
        "--min-note-length", type=float, default=DEFAULT_MIN_NOTE_LENGTH,
        help=f"Minimum note duration in ms (default: {DEFAULT_MIN_NOTE_LENGTH}). Higher = fewer, longer notes.",
    )
    melodic.add_argument(
        "--min-freq", type=float, default=None,
        help="Minimum frequency in Hz (filter low notes).",
    )
    melodic.add_argument(
        "--max-freq", type=float, default=None,
        help="Maximum frequency in Hz (filter high notes).",
    )

    # Drum tuning (Demucs + onset detection)
    drum = parser.add_argument_group("drum tuning (Demucs)")
    drum.add_argument(
        "--sensitivity", type=float, default=0.3,
        help="Drum onset sensitivity 0.0-1.0 (default: 0.3). Lower = more hits.",
    )
    drum.add_argument(
        "--map", default="reason", dest="drum_map",
        help="Drum MIDI mapping preset (default: reason). Options: reason, redrum, gm.",
    )
    drum.add_argument(
        "--device", default="cpu",
        help="Torch device for Demucs (default: cpu). Use 'cuda' if you have a GPU.",
    )

    # Shared
    parser.add_argument(
        "--tempo", type=float, default=None,
        help="MIDI tempo in BPM. Auto-detected if not set.",
    )
    parser.add_argument(
        "--no-auto-bpm", action="store_true",
        help="Disable auto BPM detection (use --tempo value or default 120).",
    )
    parser.add_argument(
        "--same-velocity", action="store_true", dest="same_velocity",
        help="Write every note at max velocity (127) instead of the detected/estimated velocity.",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="Suppress progress output.",
    )

    return parser


def main(args=None) -> int:
    parser = build_parser()
    opts = parser.parse_args(args)

    if opts.drums and opts.stems:
        print("Error: --drums and --stems are mutually exclusive.", file=sys.stderr)
        return 1

    verbose = not opts.quiet
    if verbose:
        print(BANNER)

    t0 = time.time()
    auto_bpm = not opts.no_auto_bpm
    tempo = opts.tempo
    if opts.no_auto_bpm and tempo is None:
        tempo = 120.0

    try:
        if opts.stems:
            if verbose:
                print("  Mode: Stem separation (Demucs + basic-pitch per stem)")
                print(f"  Device: {opts.device}")
                bpm_str = f"{int(tempo)}" if tempo else "auto-detect"
                print(f"  BPM: {bpm_str}")
                print()
            midi_paths = process_stems(
                source=opts.source,
                output_dir=opts.output,
                onset_threshold=opts.onset,
                frame_threshold=opts.frame,
                minimum_note_length=opts.min_note_length,
                midi_tempo=tempo,
                auto_bpm=auto_bpm,
                drum_map_preset=opts.drum_map,
                onset_sensitivity=opts.sensitivity,
                device=opts.device,
                fixed_velocity=opts.same_velocity,
                verbose=verbose,
            )
            elapsed = time.time() - t0
            if verbose:
                print(f"\n  Done in {elapsed:.1f}s")
                for p in midi_paths:
                    print(f"  -> {p}")

        elif opts.drums:
            if verbose:
                print("  Mode: Drum transcription (Demucs htdemucs)")
                print(f"  Device: {opts.device}")
                bpm_str = f"{int(tempo)}" if tempo else "auto-detect"
                print(f"  BPM: {bpm_str}")
                print()
            midi_path = process_drums(
                source=opts.source,
                output_path=opts.output,
                onset_sensitivity=opts.sensitivity,
                midi_tempo=tempo,
                auto_bpm=auto_bpm,
                drum_map_preset=opts.drum_map,
                device=opts.device,
                fixed_velocity=opts.same_velocity,
                verbose=verbose,
            )
            elapsed = time.time() - t0
            if verbose:
                print(f"\n  Done in {elapsed:.1f}s")
                print(f"  MIDI saved to: {midi_path}")

        else:
            if tempo is None:
                tempo = 120.0
            if verbose:
                print("  Mode: Melodic transcription (basic-pitch)")
                print()
            midi_path = process_input(
                source=opts.source,
                output_path=opts.output,
                onset_threshold=opts.onset,
                frame_threshold=opts.frame,
                minimum_note_length=opts.min_note_length,
                minimum_frequency=opts.min_freq,
                maximum_frequency=opts.max_freq,
                midi_tempo=tempo,
                fixed_velocity=opts.same_velocity,
                verbose=verbose,
            )
            elapsed = time.time() - t0
            if verbose:
                print(f"\n  Done in {elapsed:.1f}s")
                print(f"  MIDI saved to: {midi_path}")

    except FileNotFoundError as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 1
    except RuntimeError as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"\nUnexpected error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
