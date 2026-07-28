#!/usr/bin/env python3
"""
audio-to-midi GUI -- Simple graphical wrapper around the audio-to-MIDI converter.

Powered by Spotify's basic-pitch ML model and Meta's Demucs.
"""

import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

from converter import (
    process_input, process_drums, process_stems, SUPPORTED_AUDIO_EXTENSIONS,
    DEFAULT_ONSET_THRESHOLD, DEFAULT_FRAME_THRESHOLD, DEFAULT_MIN_NOTE_LENGTH,
)
from drum_transcriber import DRUM_MAPS, DEFAULT_MAP


class AudioToMidiApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Audio to MIDI")
        self.root.configure(bg="#1e1e2e")
        self.root.minsize(580, 400)

        self.converting = False

        style = ttk.Style()
        style.theme_use("clam")

        # Colors
        BG = "#1e1e2e"
        SURFACE = "#2a2a3d"
        ACCENT = "#1db954"  # Spotify green
        TEXT = "#e0e0e0"
        DIM = "#888899"
        ENTRY_BG = "#33334d"

        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=BG, foreground=ACCENT, font=("Segoe UI", 16, "bold"))
        style.configure("Sub.TLabel", background=BG, foreground=DIM, font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI", 10))
        style.configure("TLabelframe", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("TLabelframe.Label", background=BG, foreground=DIM, font=("Segoe UI", 9))
        style.configure("TScale", background=BG, troughcolor=SURFACE)
        style.configure("TRadiobutton", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("TCheckbutton", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.map("TRadiobutton", background=[("active", SURFACE)])
        style.map("TCheckbutton", background=[("active", SURFACE)])

        # ── Header ──
        header = ttk.Frame(root)
        header.pack(fill="x", padx=20, pady=(16, 4))
        ttk.Label(header, text="Audio to MIDI", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="basic-pitch + Demucs", style="Sub.TLabel").pack(side="left", padx=(12, 0), pady=(6, 0))

        # ── Input ──
        input_frame = ttk.LabelFrame(root, text="  Input  ", padding=12)
        input_frame.pack(fill="x", padx=20, pady=(10, 6))

        row1 = ttk.Frame(input_frame)
        row1.pack(fill="x", pady=(0, 6))

        self.source_var = tk.StringVar()
        self.source_entry = tk.Entry(
            row1, textvariable=self.source_var,
            font=("Segoe UI", 10), bg=ENTRY_BG, fg=TEXT,
            insertbackground=TEXT, relief="flat", bd=4,
        )
        self.source_entry.pack(side="left", fill="x", expand=True, ipady=4)

        self.browse_btn = ttk.Button(row1, text="Browse...", command=self._browse_file)
        self.browse_btn.pack(side="right", padx=(8, 0))

        ttk.Label(input_frame, text="File path or URL (YouTube, SoundCloud, etc.)", style="Sub.TLabel").pack(anchor="w")

        # ── Output ──
        output_frame = ttk.LabelFrame(root, text="  Output  ", padding=12)
        output_frame.pack(fill="x", padx=20, pady=6)

        row2 = ttk.Frame(output_frame)
        row2.pack(fill="x")

        self.output_var = tk.StringVar()
        self.output_entry = tk.Entry(
            row2, textvariable=self.output_var,
            font=("Segoe UI", 10), bg=ENTRY_BG, fg=TEXT,
            insertbackground=TEXT, relief="flat", bd=4,
        )
        self.output_entry.pack(side="left", fill="x", expand=True, ipady=4)

        self.save_btn = ttk.Button(row2, text="Save As...", command=self._browse_save)
        self.save_btn.pack(side="right", padx=(8, 0))

        ttk.Label(output_frame, text="Leave empty for auto-naming", style="Sub.TLabel").pack(anchor="w", pady=(4, 0))

        # ── Mode selection ──
        mode_frame = ttk.LabelFrame(root, text="  Mode  ", padding=12)
        mode_frame.pack(fill="x", padx=20, pady=6)

        self.mode_var = tk.StringVar(value="melodic")

        mode_row = ttk.Frame(mode_frame)
        mode_row.pack(fill="x")

        ttk.Radiobutton(mode_row, text="Melodic", variable=self.mode_var,
                         value="melodic", command=self._on_mode_change).pack(side="left", padx=(0, 12))
        ttk.Radiobutton(mode_row, text="Drums", variable=self.mode_var,
                         value="drums", command=self._on_mode_change).pack(side="left", padx=(0, 12))
        ttk.Radiobutton(mode_row, text="All Stems", variable=self.mode_var,
                         value="stems", command=self._on_mode_change).pack(side="left")

        # ── Parameters ──
        self.params_frame = ttk.LabelFrame(root, text="  Parameters  ", padding=12)
        self.params_frame.pack(fill="x", padx=20, pady=6)

        # Container for swappable parameter panels
        self.melodic_panel = ttk.Frame(self.params_frame)
        self.drums_panel = ttk.Frame(self.params_frame)

        # -- Melodic parameters --
        mel_grid = ttk.Frame(self.melodic_panel)
        mel_grid.pack(fill="x")
        mel_grid.columnconfigure(1, weight=1)

        ttk.Label(mel_grid, text="Onset threshold:").grid(row=0, column=0, sticky="w", pady=2)
        self.onset_var = tk.DoubleVar(value=DEFAULT_ONSET_THRESHOLD)
        self.onset_label = ttk.Label(mel_grid, text=f"{DEFAULT_ONSET_THRESHOLD:.2f}", width=5)
        self.onset_label.grid(row=0, column=2, padx=(6, 0))
        ttk.Scale(mel_grid, from_=0.05, to=0.95, variable=self.onset_var,
                  command=lambda v: self.onset_label.config(text=f"{float(v):.2f}")).grid(row=0, column=1, sticky="ew", padx=8, pady=2)

        ttk.Label(mel_grid, text="Frame threshold:").grid(row=1, column=0, sticky="w", pady=2)
        self.frame_var = tk.DoubleVar(value=DEFAULT_FRAME_THRESHOLD)
        self.frame_label = ttk.Label(mel_grid, text=f"{DEFAULT_FRAME_THRESHOLD:.2f}", width=5)
        self.frame_label.grid(row=1, column=2, padx=(6, 0))
        ttk.Scale(mel_grid, from_=0.05, to=0.95, variable=self.frame_var,
                  command=lambda v: self.frame_label.config(text=f"{float(v):.2f}")).grid(row=1, column=1, sticky="ew", padx=8, pady=2)

        ttk.Label(mel_grid, text="Min note length (ms):").grid(row=2, column=0, sticky="w", pady=2)
        self.min_note_var = tk.IntVar(value=int(DEFAULT_MIN_NOTE_LENGTH))
        self.min_note_label = ttk.Label(mel_grid, text=str(int(DEFAULT_MIN_NOTE_LENGTH)), width=5)
        self.min_note_label.grid(row=2, column=2, padx=(6, 0))
        ttk.Scale(mel_grid, from_=10, to=500, variable=self.min_note_var,
                  command=lambda v: self.min_note_label.config(text=f"{int(float(v))}")).grid(row=2, column=1, sticky="ew", padx=8, pady=2)

        # -- Drum parameters --
        drum_grid = ttk.Frame(self.drums_panel)
        drum_grid.pack(fill="x")
        drum_grid.columnconfigure(1, weight=1)

        ttk.Label(drum_grid, text="Onset sensitivity:").grid(row=0, column=0, sticky="w", pady=2)
        self.sensitivity_var = tk.DoubleVar(value=0.3)
        self.sensitivity_label = ttk.Label(drum_grid, text="0.30", width=5)
        self.sensitivity_label.grid(row=0, column=2, padx=(6, 0))
        ttk.Scale(drum_grid, from_=0.05, to=0.95, variable=self.sensitivity_var,
                  command=lambda v: self.sensitivity_label.config(text=f"{float(v):.2f}")).grid(row=0, column=1, sticky="ew", padx=8, pady=2)

        # Drum mapping preset
        ttk.Label(drum_grid, text="MIDI mapping:").grid(row=1, column=0, sticky="w", pady=2)
        self.drum_map_var = tk.StringVar(value=DEFAULT_MAP)
        map_choices = [f"{k} - {v['name']}" for k, v in DRUM_MAPS.items()]
        self.map_combo = ttk.Combobox(drum_grid, values=map_choices, state="readonly", width=28)
        self.map_combo.set(map_choices[0])  # "reason - Reason / Kong"
        self.map_combo.grid(row=1, column=1, sticky="ew", padx=8, pady=2)
        self.map_combo.bind("<<ComboboxSelected>>", self._on_map_change)
        self.map_note_label = ttk.Label(drum_grid, text="", style="Sub.TLabel")
        self.map_note_label.grid(row=2, column=0, columnspan=3, sticky="w", pady=(2, 0))
        self._update_map_label()

        # -- Shared: tempo + auto BPM --
        shared_frame = ttk.Frame(self.params_frame)
        shared_frame.pack(fill="x", pady=(8, 0))
        shared_frame.columnconfigure(1, weight=1)

        ttk.Label(shared_frame, text="MIDI tempo (BPM):").grid(row=0, column=0, sticky="w", pady=2)
        self.tempo_var = tk.IntVar(value=120)
        self.tempo_label = ttk.Label(shared_frame, text="120", width=5)
        self.tempo_label.grid(row=0, column=2, padx=(6, 0))
        self.tempo_scale = ttk.Scale(shared_frame, from_=40, to=300, variable=self.tempo_var,
                  command=lambda v: self.tempo_label.config(text=f"{int(float(v))}"))
        self.tempo_scale.grid(row=0, column=1, sticky="ew", padx=8, pady=2)

        self.bpm_hint_label = ttk.Label(shared_frame, text="", style="Sub.TLabel")
        self.bpm_hint_label.grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 0))

        self.same_velocity_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            shared_frame, text="Same velocity (all notes at max, 127)",
            variable=self.same_velocity_var,
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

        # Show melodic panel by default
        self._on_mode_change()

        # ── Convert button + progress ──
        action_frame = ttk.Frame(root)
        action_frame.pack(fill="x", padx=20, pady=(12, 6))

        self.convert_btn = tk.Button(
            action_frame, text="Convert to MIDI", font=("Segoe UI", 12, "bold"),
            bg=ACCENT, fg="#ffffff", activebackground="#1aa34a", activeforeground="#ffffff",
            relief="flat", bd=0, padx=24, pady=8, cursor="hand2",
            command=self._start_conversion,
        )
        self.convert_btn.pack(fill="x", ipady=2)

        self.progress = ttk.Progressbar(action_frame, mode="indeterminate", length=200)
        self.progress.pack(fill="x", pady=(8, 0))

        # ── Status bar ──
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(root, textvariable=self.status_var, style="Sub.TLabel")
        status_bar.pack(fill="x", padx=20, pady=(4, 12))

        # Right-click to paste
        self.source_entry.bind("<Button-3>", lambda e: self._paste_clipboard())

    def _get_selected_map_key(self) -> str:
        """Extract the preset key (e.g. 'reason') from the combobox display string."""
        return self.map_combo.get().split(" - ")[0]

    def _on_map_change(self, _event=None):
        self.drum_map_var.set(self._get_selected_map_key())
        self._update_map_label()

    def _update_map_label(self):
        key = self._get_selected_map_key()
        m = DRUM_MAPS[key]
        self.map_note_label.config(
            text=f"Kick={m['kick']}  Snare={m['snare']}  HH={m['hihat_closed']}"
        )

    def _detect_and_set_bpm(self, path: str):
        """Run BPM detection in a background thread and update the slider."""
        def _run():
            try:
                from drum_transcriber import detect_bpm
                bpm = detect_bpm(Path(path))
                self.root.after(0, self._apply_detected_bpm, int(bpm))
            except Exception:
                pass  # silently keep current value
        threading.Thread(target=_run, daemon=True).start()
        self.bpm_hint_label.config(text="Detecting BPM...")

    def _apply_detected_bpm(self, bpm: int):
        self.tempo_var.set(bpm)
        self.tempo_label.config(text=str(bpm))
        self.bpm_hint_label.config(text=f"Detected: {bpm} BPM (adjust if needed)")

    def _on_mode_change(self):
        mode = self.mode_var.get()
        shared = self.params_frame.winfo_children()[-1]  # tempo/bpm frame is always last
        self.melodic_panel.pack_forget()
        self.drums_panel.pack_forget()
        if mode == "melodic":
            self.melodic_panel.pack(fill="x", before=shared)
        elif mode == "drums":
            self.drums_panel.pack(fill="x", before=shared)
        else:  # stems — show both panels
            self.melodic_panel.pack(fill="x", before=shared)
            self.drums_panel.pack(fill="x", before=shared)
        # Auto-resize window to fit content
        self.root.update_idletasks()
        self.root.geometry("")

    def _browse_file(self):
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_AUDIO_EXTENSIONS))
        path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("Audio files", exts), ("All files", "*.*")],
        )
        if path:
            self.source_var.set(path)
            if not self.output_var.get():
                suffix = "_drums.mid" if self.mode_var.get() == "drums" else ".mid"
                stem = Path(path).stem
                self.output_var.set(str(Path(path).parent / (stem + suffix)))
            self._detect_and_set_bpm(path)

    def _browse_save(self):
        path = filedialog.asksaveasfilename(
            title="Save MIDI As",
            defaultextension=".mid",
            filetypes=[("MIDI files", "*.mid"), ("All files", "*.*")],
        )
        if path:
            self.output_var.set(path)

    def _paste_clipboard(self):
        try:
            text = self.root.clipboard_get()
            self.source_var.set(text.strip())
        except tk.TclError:
            pass

    def _set_status(self, text: str):
        self.status_var.set(text)
        self.root.update_idletasks()

    def _progress_callback(self, msg: str):
        """Called from the worker thread to push status updates to the GUI."""
        self.root.after(0, self._set_status, msg.strip())

    def _start_conversion(self):
        source = self.source_var.get().strip()
        if not source:
            messagebox.showwarning("No Input", "Please select an audio file or enter a URL.")
            return

        if self.converting:
            return

        self.converting = True
        mode = self.mode_var.get()
        self.convert_btn.config(state="disabled", text="Converting...")
        self.progress.start(12)
        self._set_status(f"Starting {'drum' if mode == 'drums' else 'melodic'} conversion...")

        output = self.output_var.get().strip() or None

        thread = threading.Thread(
            target=self._run_conversion,
            args=(source, output, mode),
            daemon=True,
        )
        thread.start()

    def _run_conversion(self, source: str, output: str | None, mode: str):
        try:
            from converter import is_url
            if is_url(source):
                self._progress_callback("Downloading audio from URL...")

            t0 = time.time()

            tempo = float(self.tempo_var.get())

            if mode == "stems":
                midi_paths = process_stems(
                    source=source,
                    output_dir=output,
                    onset_threshold=self.onset_var.get(),
                    frame_threshold=self.frame_var.get(),
                    minimum_note_length=float(self.min_note_var.get()),
                    midi_tempo=tempo,
                    auto_bpm=False,
                    drum_map_preset=self.drum_map_var.get(),
                    onset_sensitivity=self.sensitivity_var.get(),
                    fixed_velocity=self.same_velocity_var.get(),
                    on_progress=self._progress_callback,
                    verbose=False,
                )
                elapsed = time.time() - t0
                result = "\n".join(str(p) for p in midi_paths)
                self.root.after(0, self._on_success, result, f"{elapsed:.0f}")

            elif mode == "drums":
                midi_path = process_drums(
                    source=source,
                    output_path=output,
                    onset_sensitivity=self.sensitivity_var.get(),
                    midi_tempo=tempo,
                    auto_bpm=False,
                    drum_map_preset=self.drum_map_var.get(),
                    fixed_velocity=self.same_velocity_var.get(),
                    on_progress=self._progress_callback,
                    verbose=False,
                )
                elapsed = time.time() - t0
                self.root.after(0, self._on_success, str(midi_path), f"{elapsed:.0f}")

            else:
                self._progress_callback("Running basic-pitch ML model...")
                midi_path = process_input(
                    source=source,
                    output_path=output,
                    onset_threshold=self.onset_var.get(),
                    frame_threshold=self.frame_var.get(),
                    minimum_note_length=float(self.min_note_var.get()),
                    midi_tempo=tempo,
                    fixed_velocity=self.same_velocity_var.get(),
                    verbose=False,
                )
                elapsed = time.time() - t0
                self.root.after(0, self._on_success, str(midi_path), f"{elapsed:.0f}")

        except Exception as e:
            self.root.after(0, self._on_error, str(e))

    def _on_success(self, result: str, elapsed: str):
        self.progress.stop()
        self.converting = False
        self.convert_btn.config(state="normal", text="Convert to MIDI")
        paths = result.strip().split("\n")
        if len(paths) == 1:
            self.output_var.set(paths[0])
            self._set_status(f"Done in {elapsed}s - saved to {Path(paths[0]).name}")
            messagebox.showinfo("Success", f"MIDI file saved:\n{paths[0]}\n\nCompleted in {elapsed}s")
        else:
            self.output_var.set(str(Path(paths[0]).parent))
            self._set_status(f"Done in {elapsed}s - {len(paths)} MIDI files saved")
            listing = "\n".join(f"  {Path(p).name}" for p in paths)
            messagebox.showinfo("Success", f"{len(paths)} MIDI files saved:\n{listing}\n\nCompleted in {elapsed}s")

    def _on_error(self, error_msg: str):
        self.progress.stop()
        self.converting = False
        self.convert_btn.config(state="normal", text="Convert to MIDI")
        self._set_status(f"Error: {error_msg[:80]}")
        messagebox.showerror("Conversion Failed", error_msg)


def main():
    root = tk.Tk()
    AudioToMidiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
