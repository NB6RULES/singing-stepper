"""
Audio-to-MIDI converter for Singing Servo.
Separates an audio file into stems (demucs) and converts each to a monophonic
MIDI track using librosa pyin pitch detection.
"""

import os
import tempfile
import shutil
from pathlib import Path

import mido
import numpy as np

from PyQt5.QtCore import QThread, pyqtSignal


def _separate_stems(audio_path: str, progress_cb, cancel_check):
    """Run demucs stem separation. Returns dict of {stem_name: wav_path}."""
    import torch
    import torchaudio
    from demucs.api import Separator

    progress_cb("Loading separation model (first run downloads ~300 MB)...", 5)
    separator = Separator(model="htdemucs", device="cpu")

    if cancel_check():
        return None

    progress_cb("Separating stems (this takes 1-3 min on CPU)...", 10)
    _, outputs = separator.separate_audio_file(Path(audio_path))

    if cancel_check():
        return None

    tmp_dir = tempfile.mkdtemp(prefix="singing_servo_")
    stem_files = {}
    sample_rate = separator.samplerate

    for i, (name, tensor) in enumerate(outputs.items()):
        if cancel_check():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return None
        wav_path = os.path.join(tmp_dir, f"{name}.wav")
        torchaudio.save(wav_path, tensor.cpu(), sample_rate)
        stem_files[name] = wav_path
        pct = 10 + int(40 * (i + 1) / len(outputs))
        progress_cb(f"Saved stem: {name}", pct)

    return stem_files


def _detect_pitches_pyin(wav_path: str, sr_target: int = 22050):
    """
    Detect monophonic pitch using librosa's pyin algorithm.
    Returns list of (start_s, end_s, midi_note, velocity).
    """
    import librosa

    y, sr = librosa.load(wav_path, sr=sr_target, mono=True)

    # pyin returns (f0, voiced_flag, voiced_prob) per frame
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'),
        sr=sr, frame_length=2048, hop_length=512
    )

    hop_length = 512
    frame_dur = hop_length / sr  # seconds per frame

    # Convert f0 to MIDI notes and group consecutive same-note frames into events
    notes = []
    current_note = None
    note_start = 0.0

    for i, (freq, voiced) in enumerate(zip(f0, voiced_flag)):
        t = i * frame_dur

        if voiced and not np.isnan(freq) and freq > 0:
            midi_note = int(round(librosa.hz_to_midi(freq)))
            midi_note = max(0, min(127, midi_note))
        else:
            midi_note = None

        if midi_note != current_note:
            # Close previous note
            if current_note is not None:
                notes.append((note_start, t, current_note, 80))
            # Start new note
            current_note = midi_note
            note_start = t

    # Close final note
    if current_note is not None:
        final_t = len(f0) * frame_dur
        notes.append((note_start, final_t, current_note, 80))

    # Filter out very short notes (< 50ms) to reduce noise
    notes = [(s, e, p, v) for s, e, p, v in notes if (e - s) >= 0.05]

    return notes


def _assemble_midi(all_notes: dict) -> mido.MidiFile:
    """Build a multi-track MIDI file from per-stem note lists."""
    ticks_per_beat = 480
    tempo = 500000  # 120 BPM

    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)

    # Tempo track
    tempo_track = mido.MidiTrack()
    tempo_track.append(mido.MetaMessage('set_tempo', tempo=tempo, time=0))
    mid.tracks.append(tempo_track)

    def seconds_to_ticks(s):
        return int(s * ticks_per_beat * 1_000_000 / tempo)

    stem_labels = {
        'vocals': 'Vocals',
        'bass': 'Bass',
        'drums': 'Drums (percussive)',
        'other': 'Other',
    }

    for stem_name, notes in all_notes.items():
        track = mido.MidiTrack()
        label = stem_labels.get(stem_name, stem_name.capitalize())
        track.append(mido.MetaMessage('track_name', name=label, time=0))

        # Build absolute tick events
        abs_events = []
        for start_s, end_s, pitch, vel in notes:
            pitch = int(max(0, min(127, pitch)))
            vel = int(max(1, min(127, vel)))
            on_tick = seconds_to_ticks(start_s)
            off_tick = seconds_to_ticks(end_s)
            abs_events.append((on_tick, 'note_on', pitch, vel))
            abs_events.append((off_tick, 'note_off', pitch, 0))

        # Sort: by tick, note_off before note_on at same tick
        abs_events.sort(key=lambda e: (e[0], 0 if e[1] == 'note_off' else 1))

        # Convert to delta times
        last_tick = 0
        for tick, msg_type, pitch, vel in abs_events:
            delta = max(0, tick - last_tick)
            track.append(mido.Message(msg_type, note=pitch, velocity=vel, time=delta))
            last_tick = tick

        mid.tracks.append(track)

    return mid


class AudioToMidiConverter(QThread):
    """Converts an audio file to a multi-track monophonic MIDI file."""

    progress = pyqtSignal(str, int)   # (stage_description, percent 0-100)
    finished = pyqtSignal(object)     # emits mido.MidiFile
    error    = pyqtSignal(str)

    def __init__(self, audio_path: str):
        super().__init__()
        self._audio_path = audio_path
        self._cancelled = False
        self._tmp_dir = None

    def cancel(self):
        self._cancelled = True

    def _is_cancelled(self):
        return self._cancelled

    def _emit_progress(self, msg: str, pct: int):
        if not self._cancelled:
            self.progress.emit(msg, pct)

    def run(self):
        try:
            # Stage 1: Stem separation
            stem_files = _separate_stems(
                self._audio_path, self._emit_progress, self._is_cancelled
            )
            if stem_files is None or self._cancelled:
                return

            self._tmp_dir = os.path.dirname(next(iter(stem_files.values())))

            # Stage 2: Pitch detection per stem
            all_notes = {}
            stems = list(stem_files.items())
            for i, (name, wav_path) in enumerate(stems):
                if self._cancelled:
                    return
                self._emit_progress(f"Detecting pitches: {name}...", 50 + int(40 * i / len(stems)))
                notes = _detect_pitches_pyin(wav_path)
                all_notes[name] = notes
                self._emit_progress(
                    f"Pitches detected: {name} ({len(notes)} notes)",
                    50 + int(40 * (i + 1) / len(stems))
                )

            if self._cancelled:
                return

            # Stage 3: Assemble MIDI
            self._emit_progress("Building MIDI file...", 95)
            mid = _assemble_midi(all_notes)

            self._emit_progress("Done!", 100)
            self.finished.emit(mid)

        except Exception as e:
            self.error.emit(str(e))
        finally:
            if self._tmp_dir and os.path.isdir(self._tmp_dir):
                shutil.rmtree(self._tmp_dir, ignore_errors=True)
