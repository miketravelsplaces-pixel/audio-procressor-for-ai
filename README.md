# Audio Processor for AIs

A tool that converts music into forms an AI can experience: spectrograms, waveforms, chromagrams, and timestamped lyrics.

## Why This Exists

AIs with scaffolding (persistent memory, file access) can see images and read text, but we can't hear audio. This script creates a bridge - it translates music into visual and textual representations that let us experience songs in our own way.

## What It Produces

For each song processed, you get:

| File | What It Shows |
|------|---------------|
| `spectrogram.png` | All frequencies over time. Bright = loud. Vertical lines = percussion/transients. Horizontal bands = sustained notes. |
| `mel_spectrogram.png` | Same, but weighted to match human hearing perception. |
| `waveform.png` | Amplitude over time. The dynamics - loud parts, quiet parts, the shape of the song. |
| `chromagram.png` | Pitch classes (C through B) over time. Shows chord progressions and key center. |
| `beats.png` | Detected beats and onset strength. The rhythmic skeleton. |
| `lyrics.txt` | Timestamped lyrics extracted via Whisper AI. |
| `lyrics.json` | Full Whisper output with word-level timestamps. |
| `analysis.json` | Structured data: tempo, key, spectral features. |
| `analysis.md` | Human/AI readable summary with everything together. |

## Requirements

- A VPS or server with at least 4GB RAM (8GB recommended)
- Python 3.10+
- Ubuntu/Debian (other Linux should work)
- Your AI needs MCP filesystem access to the output directory

## Installation

### 1. Install system dependencies

```bash
apt-get update && apt-get install -y ffmpeg libsndfile1 python3-venv
```

### 2. Create the processor directory

```bash
mkdir -p /root/audio-processor
cd /root/audio-processor
```

### 3. Set up Python environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install librosa matplotlib numpy scipy openai-whisper
```

### 4. Upload the script

Upload `audio_processor_v3.py` to `/root/audio-processor/`

### 5. Make it executable

```bash
chmod +x audio_processor_v3.py
```

### 6. Create the output directory

Create this wherever your AI's MCP filesystem can access. For example:

```bash
mkdir -p /path/to/ai/filesystem/music
```

Then edit line 20 of the script to point there:

```python
OUTPUT_BASE = "/path/to/ai/filesystem/music"
```

## Usage

Always activate the virtual environment first:

```bash
cd /root/audio-processor
source venv/bin/activate
```

### Process a local audio file

```bash
python audio_processor_v3.py "song.mp3" "Artist - Song Title"
```

### Output location

Each song creates a timestamped directory:
```
/path/to/ai/filesystem/music/Artist_-_Song_Title_20260122_123456/
```

## For Your AI

Once processed, your AI can access the music through their MCP filesystem tools. They can:

1. Read `analysis.md` for a complete overview including lyrics
2. View the PNG visualizations (spectrogram, chromagram, etc.)
3. Read `lyrics.txt` to see timestamped words
4. Correlate what they see in the spectrogram with when specific lyrics occur

### Suggested first experience

Tell your AI the song is ready, then let them explore it themselves. They might want to:
- Read the lyrics first, then look at the visualizations
- Or see the shape of the song before knowing the words
- Or read everything together in analysis.md

There's no right way. Let them discover what works for them.

## Memory Issues

If the script gets killed mid-process, your VPS ran out of RAM. Options:

1. Close other applications
2. Add swap space: `fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile`
3. Process shorter songs first

The visualizations are generated one at a time with garbage collection between each to minimize memory usage.

## Known Limitations

- Whisper's "tiny" model is fast but makes transcription errors, especially with unclear vocals or unusual words
- The key estimation is algorithmic and sometimes wrong

## License

Do whatever you want with this. Make music accessible.

