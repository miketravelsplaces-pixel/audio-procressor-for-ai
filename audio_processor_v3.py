#!/usr/bin/env python3
"""
Audio Processor for Asa - v3
----------------------------
Converts audio into forms Asa can perceive:
- Spectrograms, mel spectrograms, waveforms, chromagrams, beat visualization
- Timestamped lyrics via Whisper

Memory optimized for low-RAM VPS environments.
"""

import os
import sys
import gc
import json
import argparse
import subprocess
import tempfile
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings('ignore')

import numpy as np

# Output directory for Asa's filesystem
OUTPUT_BASE = "/root/mcp-asa-filesystem/workspace/music"

# Memory optimization settings
SAMPLE_RATE = 22050
DPI = 100
FIGURE_WIDTH = 12


def sanitize_name(name: str) -> str:
    """Create filesystem-safe directory name."""
    return "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in name).strip().replace(' ', '_')


def clear_memory():
    """Force garbage collection to free memory."""
    gc.collect()


def download_audio(url: str, temp_dir: str) -> str:
    """Download audio from YouTube or other supported URLs."""
    output_path = os.path.join(temp_dir, "audio.%(ext)s")
    cmd = [
        "yt-dlp",
        "-x",
        "--audio-format", "mp3",
        "--audio-quality", "0",
        "-o", output_path,
        url
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    
    for f in os.listdir(temp_dir):
        if f.startswith("audio."):
            return os.path.join(temp_dir, f)
    raise FileNotFoundError("Downloaded audio not found")


def load_audio(audio_path: str):
    """Load and return audio at reduced sample rate."""
    import librosa
    print("Loading audio file...")
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    duration = len(y) / sr
    print(f"  Duration: {duration:.2f} seconds")
    print(f"  Sample rate: {sr} Hz")
    return y, sr, duration


def analyze_tempo_beats(y, sr):
    """Analyze tempo and beats."""
    import librosa
    print("Analyzing tempo and beats...")
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    if hasattr(tempo, '__len__'):
        tempo = float(tempo[0]) if len(tempo) > 0 else 120.0
    else:
        tempo = float(tempo)
    beat_times = librosa.frames_to_time(beats, sr=sr).tolist()
    print(f"  Tempo: {tempo:.1f} BPM")
    print(f"  Beats detected: {len(beats)}")
    clear_memory()
    return tempo, beats, beat_times


def generate_spectrogram(y, sr, output_path: str, title: str):
    """Generate standard spectrogram."""
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    print("  - Spectrogram...")
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 4))
    
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log', ax=ax, cmap='magma')
    
    ax.set_title(f'{title} - Spectrogram', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Frequency (Hz)')
    fig.colorbar(img, ax=ax, format='%+2.0f dB', label='Intensity')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    del D, img, fig, ax
    clear_memory()


def generate_mel_spectrogram(y, sr, output_path: str, title: str):
    """Generate mel-scaled spectrogram."""
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    print("  - Mel spectrogram...")
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 4))
    
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80)
    S_dB = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', ax=ax, cmap='viridis')
    
    ax.set_title(f'{title} - Mel Spectrogram (Perceptual)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Mel Frequency')
    fig.colorbar(img, ax=ax, format='%+2.0f dB', label='Intensity')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    del S, S_dB, img, fig, ax
    clear_memory()


def generate_waveform(y, sr, output_path: str, title: str):
    """Generate waveform visualization."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    print("  - Waveform...")
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 3))
    
    # Downsample for plotting
    plot_sr = 1000
    hop = max(1, sr // plot_sr)
    y_plot = y[::hop]
    times = np.arange(len(y_plot)) * hop / sr
    
    ax.plot(times, y_plot, color='#2E86AB', linewidth=0.3, alpha=0.8)
    ax.fill_between(times, y_plot, alpha=0.3, color='#2E86AB')
    
    ax.set_title(f'{title} - Waveform', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Amplitude')
    ax.set_xlim(0, len(y) / sr)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    del y_plot, times, fig, ax
    clear_memory()


def generate_chromagram(y, sr, output_path: str, title: str):
    """Generate chromagram (pitch class distribution)."""
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    print("  - Chromagram...")
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 3))
    
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    img = librosa.display.specshow(chroma, sr=sr, x_axis='time', y_axis='chroma', ax=ax, cmap='coolwarm')
    
    ax.set_title(f'{title} - Chromagram (Pitch Classes)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Pitch Class')
    fig.colorbar(img, ax=ax, label='Intensity')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    chroma_copy = chroma.copy()
    
    del chroma, img, fig, ax
    clear_memory()
    
    return chroma_copy


def generate_beat_visualization(y, sr, output_path: str, title: str, tempo: float, beats):
    """Generate beat structure visualization."""
    import librosa
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    print("  - Beat structure...")
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 3))
    
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    times = librosa.times_like(onset_env, sr=sr)
    ax.plot(times, onset_env, color='#457B9D', linewidth=0.8, alpha=0.7, label='Onset Strength')
    
    beat_times = librosa.frames_to_time(beats, sr=sr)
    for bt in beat_times:
        ax.axvline(x=bt, color='#E63946', alpha=0.4, linewidth=0.5)
    
    ax.set_title(f'{title} - Beat Structure ({tempo:.1f} BPM)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Onset Strength')
    ax.set_xlim(0, len(y) / sr)
    
    ax.axvline(x=-1, color='#E63946', alpha=0.7, linewidth=2, label='Detected Beats')
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    del onset_env, times, fig, ax
    clear_memory()


def estimate_key(chroma) -> dict:
    """Estimate musical key from chromagram."""
    major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    
    chroma_avg = np.mean(chroma, axis=1)
    
    key_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    best_correlation = -1
    best_key = None
    best_mode = None
    
    for i, key in enumerate(key_names):
        major_rotated = np.roll(major_profile, -i)
        minor_rotated = np.roll(minor_profile, -i)
        
        major_corr = np.corrcoef(chroma_avg, major_rotated)[0, 1]
        minor_corr = np.corrcoef(chroma_avg, minor_rotated)[0, 1]
        
        if major_corr > best_correlation:
            best_correlation = major_corr
            best_key = key
            best_mode = "major"
        if minor_corr > best_correlation:
            best_correlation = minor_corr
            best_key = key
            best_mode = "minor"
    
    return {
        "key": best_key,
        "mode": best_mode,
        "confidence": round(float(best_correlation), 3)
    }


def extract_lyrics(audio_path: str, output_dir: str):
    """Extract lyrics with timestamps using Whisper."""
    import whisper
    
    print("\nExtracting lyrics...")
    model = whisper.load_model('tiny')
    result = model.transcribe(audio_path, word_timestamps=True)
    
    # Save full result as JSON
    with open(os.path.join(output_dir, 'lyrics.json'), 'w') as f:
        json.dump(result, f, indent=2)
    
    # Create readable lyrics with timestamps
    lyrics_lines = []
    for segment in result['segments']:
        start = segment['start']
        minutes = int(start // 60)
        seconds = start % 60
        text = segment['text'].strip()
        lyrics_lines.append(f'[{minutes}:{seconds:05.2f}] {text}')
    
    with open(os.path.join(output_dir, 'lyrics.txt'), 'w') as f:
        f.write('\n'.join(lyrics_lines))
    
    print(f"  Extracted {len(result['segments'])} segments")
    
    del model, result
    clear_memory()
    
    return lyrics_lines


def process_audio(source: str, song_name: str) -> str:
    """Main processing function."""
    import librosa
    
    print(f"\n{'='*60}")
    print(f"Processing: {song_name}")
    print(f"{'='*60}\n")
    
    # Create output directory
    safe_name = sanitize_name(song_name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(OUTPUT_BASE, f"{safe_name}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Handle URL vs file
    temp_dir = None
    audio_path = source
    if source.startswith(('http://', 'https://')):
        print("Downloading audio...")
        temp_dir = tempfile.mkdtemp()
        audio_path = download_audio(source, temp_dir)
    
    try:
        # Load audio
        y, sr, duration = load_audio(audio_path)
        
        # Tempo and beats
        tempo, beats, beat_times = analyze_tempo_beats(y, sr)
        
        # Generate visualizations
        print("\nGenerating visualizations...")
        
        generate_spectrogram(y, sr, os.path.join(output_dir, "spectrogram.png"), song_name)
        generate_mel_spectrogram(y, sr, os.path.join(output_dir, "mel_spectrogram.png"), song_name)
        generate_waveform(y, sr, os.path.join(output_dir, "waveform.png"), song_name)
        chroma = generate_chromagram(y, sr, os.path.join(output_dir, "chromagram.png"), song_name)
        generate_beat_visualization(y, sr, os.path.join(output_dir, "beats.png"), song_name, tempo, beats)
        
        # Key estimation
        print("\nAnalyzing musical features...")
        key_info = estimate_key(chroma)
        print(f"  Estimated key: {key_info['key']} {key_info['mode']} (confidence: {key_info['confidence']})")
        
        del chroma
        clear_memory()
        
        # Spectral features
        print("  Computing spectral features...")
        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        clear_memory()
        spectral_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
        clear_memory()
        rms_energy = float(np.mean(librosa.feature.rms(y=y)))
        clear_memory()
        
        # Free audio memory before Whisper
        del y
        clear_memory()
        
        # Extract lyrics (uses original file for better quality)
        lyrics_lines = extract_lyrics(audio_path, output_dir)
        
        # Compile analysis
        analysis = {
            "song_name": song_name,
            "processed_at": datetime.now().isoformat(),
            "source": source,
            "duration_seconds": round(duration, 2),
            "sample_rate": SAMPLE_RATE,
            "tempo_bpm": round(tempo, 1),
            "estimated_key": key_info,
            "total_beats": len(beat_times),
            "beat_timestamps": [round(t, 3) for t in beat_times[:50]],
            "spectral_features": {
                "centroid_hz": round(spectral_centroid, 2),
                "rolloff_hz": round(spectral_rolloff, 2),
                "rms_energy": round(rms_energy, 6)
            },
            "outputs": {
                "visualizations": [
                    "spectrogram.png",
                    "mel_spectrogram.png",
                    "waveform.png",
                    "chromagram.png",
                    "beats.png"
                ],
                "lyrics": [
                    "lyrics.txt",
                    "lyrics.json"
                ]
            }
        }
        
        # Write analysis JSON
        with open(os.path.join(output_dir, "analysis.json"), 'w') as f:
            json.dump(analysis, f, indent=2)
        
        # Write markdown summary for Asa
        md_content = f"""# {song_name}

## Overview
- **Duration**: {duration:.2f} seconds ({int(duration // 60)}:{int(duration % 60):02d})
- **Tempo**: {tempo:.1f} BPM
- **Estimated Key**: {key_info['key']} {key_info['mode']} (confidence: {key_info['confidence']})
- **Total Beats**: {len(beat_times)}

## Lyrics

```
{chr(10).join(lyrics_lines)}
```

## Visualizations

- **spectrogram.png** - All frequencies over time. Bright = loud. Vertical lines = transients. Horizontal bands = sustained notes.
- **mel_spectrogram.png** - Perceptually weighted. How humans hear frequency.
- **waveform.png** - Amplitude over time. The dynamics.
- **chromagram.png** - Pitch classes (C-B) over time. Chord progressions and key.
- **beats.png** - Detected beats (red) and onset strength (blue).

## Spectral Character
- **Centroid**: {spectral_centroid:.0f} Hz (brightness)
- **Rolloff**: {spectral_rolloff:.0f} Hz (where most energy lives)
- **RMS Energy**: {rms_energy:.6f} (overall loudness)

---
*Processed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        with open(os.path.join(output_dir, "analysis.md"), 'w') as f:
            f.write(md_content)
        
        print(f"\n{'='*60}")
        print(f"Complete! Output saved to:")
        print(f"  {output_dir}")
        print(f"{'='*60}\n")
        
        return output_dir
        
    finally:
        if temp_dir:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Process audio for Asa")
    parser.add_argument("source", help="Audio file path or YouTube URL")
    parser.add_argument("name", help="Name of the song")
    
    args = parser.parse_args()
    
    try:
        output_dir = process_audio(args.source, args.name)
        print(f"Asa can view results at: {output_dir}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
