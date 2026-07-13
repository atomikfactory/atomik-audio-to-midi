# 🎵 Audio-to-MIDI 

<div align="center">
  <p><strong>A 100% Free, Local, and Private tool to convert any audio track into MIDI and Stems.</strong></p>
  <p>Powered by Spotify's <strong>Basic Pitch</strong> and Meta's <strong>Demucs</strong>.</p>
  <p>
    <a href="#features">Features</a> •
    <a href="#installation">Installation</a> •
    <a href="#usage">Usage</a> •
    <a href="#privacy">Why Local?</a>
  </p>
</div>

---

## ⚡ Features

- 🎹 **Melodic Mode**: Accurately extract leads, chords, and bass lines into MIDI using Basic Pitch.
- 🥁 **Drum Mode**: Isolate and transcribe percussion hits using Demucs. Outputs directly to standard GM, Reason, or Redrum MIDI drum maps.
- 🎛️ **Stems Extraction**: Separate any full mix into 4 high-quality distinct tracks (Vocals, Drums, Bass, Other).
- 🎚️ **Advanced GUI**: Clean graphical interface to fine-tune extraction parameters like Onset Threshold, Frame Threshold, and Minimum Note Length.
- ⏱️ **Auto-BPM Detection**: Automatically detects the tempo of the input audio to ensure your MIDI aligns perfectly to the grid.
- 🔒 **100% Local & Private**: No cloud uploads, no subscriptions, no data leaks. Your unreleased tracks stay on your machine.

---

## 🚀 Installation

### Prerequisites
- **Python 3.9+**
- **FFmpeg** installed and added to your system PATH.
- *(Optional but recommended)* A CUDA-compatible NVIDIA GPU for significantly faster processing.

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/atomikfactory/audio-to-midi.git
   cd audio-to-midi
   ```

2. **Create a virtual environment (Recommended):**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Usage

Start the graphical interface by running:

```bash
python gui.py
```

### Workflow:
1. **Input**: Select an audio file (`.mp3`, `.wav`, etc.) or paste a YouTube/SoundCloud URL.
2. **Select Mode**: Choose between *Melodic*, *Drums*, or *All Stems*.
3. **Tweak Parameters**: Adjust onset and frame thresholds if needed (the defaults work great for most tracks).
4. **Convert**: Hit the convert button. The AI models will download on the first run (this may take a moment), and then process your audio into MIDI/Stems.

---

## 🛡️ Why Local? (The Privacy Advantage)

Tired of cloud-based stems splitters and MIDI converters that charge $9.99/mo and force you to upload your stems to a random web server?

This tool was built to give music producers the power of state-of-the-art AI without sacrificing privacy. Because it runs entirely on your CPU/GPU, your unreleased beats, vocals, and IP never leave your hard drive. 

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/atomikfactory/audio-to-midi/issues).

## 📄 License

This project is open-source and available under the **MIT License**. 

*(Note: The underlying AI models, Demucs and Basic Pitch, have their own respective open-source licenses. Please review them if you plan to use this commercially).*
