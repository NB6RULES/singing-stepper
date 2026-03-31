"""
Singing Servo — Desktop App
Converts MIDI files to frequency events and streams them to the ESP32 over serial.

Requirements:
    pip install PyQt5 mido pyserial

Usage:
    python app.py
"""

import sys
import time
import threading
import math
from pathlib import Path

import serial
import serial.tools.list_ports
import mido

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton, QFileDialog, QTableWidget,
    QTableWidgetItem, QProgressBar, QGroupBox, QMessageBox,
    QHeaderView, QSizePolicy, QProgressDialog
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont

from audio_converter import AudioToMidiConverter


# ─── MIDI → frequency conversion ─────────────────────────────────────────────

def midi_note_to_freq(note: int) -> int:
    """Convert MIDI note number to frequency in Hz (rounded)."""
    return round(440.0 * (2.0 ** ((note - 69) / 12.0)))


def midi_to_events(mid: mido.MidiFile, track_motor_map: dict) -> list:
    """
    Convert a MIDI file to a sorted list of (time_ms, motor, freq_hz) tuples.
    track_motor_map: {track_index: motor_index or None}

    Handles tempo changes globally by building a tempo map from all tracks first
    (Type 1 MIDI files store tempo events in track 0).
    """
    ticks_per_beat = mid.ticks_per_beat

    # Build global tempo map: list of (abs_tick, tempo_uspb)
    tempo_map = [(0, 500000)]  # default 120 BPM
    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.type == 'set_tempo':
                tempo_map.append((abs_tick, msg.tempo))
    tempo_map.sort(key=lambda x: x[0])

    # Remove duplicate ticks, keep last tempo at each tick
    deduped = {}
    for tick, tempo in tempo_map:
        deduped[tick] = tempo
    tempo_map = sorted(deduped.items())

    def ticks_to_ms(abs_tick: int) -> float:
        """Convert absolute tick to absolute milliseconds using the tempo map."""
        ms = 0.0
        prev_tick = 0
        prev_tempo = 500000
        for t_tick, t_tempo in tempo_map:
            if t_tick >= abs_tick:
                break
            delta = t_tick - prev_tick
            ms += (delta / ticks_per_beat) * (prev_tempo / 1000.0)
            prev_tick = t_tick
            prev_tempo = t_tempo
        # Remaining ticks after last tempo change before abs_tick
        delta = abs_tick - prev_tick
        ms += (delta / ticks_per_beat) * (prev_tempo / 1000.0)
        return ms

    events = []

    for track_idx, track in enumerate(mid.tracks):
        motor = track_motor_map.get(track_idx)
        if motor is None:
            continue

        abs_tick = 0
        for msg in track:
            abs_tick += msg.time

            if msg.type == 'note_on' and msg.velocity > 0:
                freq = midi_note_to_freq(msg.note)
                events.append((int(ticks_to_ms(abs_tick)), motor, freq))

            elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                events.append((int(ticks_to_ms(abs_tick)), motor, 0))

    events.sort(key=lambda e: e[0])
    return events


def get_track_names(mid: mido.MidiFile) -> list:
    """Return display names for each track."""
    names = []
    for i, track in enumerate(mid.tracks):
        name = track.name.strip() if track.name else f"Track {i}"
        notes = sum(1 for m in track if m.type == 'note_on' and m.velocity > 0)
        names.append(f"{name}  ({notes} notes)")
    return names


# ─── Serial worker thread ─────────────────────────────────────────────────────

ACK_INTERVAL = 50  # must match firmware

class SerialWorker(QThread):
    connected = pyqtSignal(bool, str)
    progress  = pyqtSignal(int, int)   # (current, total)
    status    = pyqtSignal(str)
    done      = pyqtSignal()
    error     = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.port = None
        self.baud = 115200
        self.ser  = None
        self._task = None   # 'connect' | 'upload_play'
        self._events = []
        self._stop_requested = False

    # ── Public interface (called from main thread) ────────────────────────────

    def do_connect(self, port: str):
        self._cleanup_serial()
        self.port  = port
        self._task = 'connect'
        self._stop_requested = False
        self.start()

    def do_upload_play(self, events: list):
        self._cleanup_serial()
        self._events = events
        self._task   = 'upload_play'
        self._stop_requested = False
        self.start()

    def do_stop(self):
        self._stop_requested = True
        if self.ser and self.ser.is_open:
            try:
                self.ser.write(b'STOP\n')
                self.ser.flush()
            except Exception:
                pass
        self.status.emit("Stopped")

    def _cleanup_serial(self):
        """Safely close any existing serial connection and wait for thread."""
        if self.isRunning():
            self._stop_requested = True
            self.wait(3000)
        if self.ser and self.ser.is_open:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None

    # ── Thread run ────────────────────────────────────────────────────────────

    def run(self):
        if self._task == 'connect':
            self._run_connect()
        elif self._task == 'upload_play':
            self._run_upload_play()

    def _open_serial(self) -> bool:
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=3)
            time.sleep(2)  # wait for ESP32 reset
            self.ser.reset_input_buffer()
            self.ser.write(b'PING\n')
            resp = self.ser.readline().decode(errors='ignore').strip()
            if resp != 'PONG':
                self.error.emit(f"No PONG from ESP32 (got: '{resp}')")
                return False
            return True
        except serial.SerialException as e:
            self.error.emit(str(e))
            return False

    def _run_connect(self):
        self.status.emit(f"Connecting to {self.port}…")
        if self._open_serial():
            self.connected.emit(True, self.port)
            self.status.emit(f"Connected: {self.port}")
        else:
            self.connected.emit(False, "")

    def _run_upload_play(self):
        self.status.emit(f"Connecting to {self.port}…")
        if not self._open_serial():
            return

        events = self._events
        total  = len(events)

        self.status.emit("Uploading song…")
        try:
            self.ser.write(b'SONG_START\n')
            resp = self.ser.readline().decode(errors='ignore').strip()
            if resp != 'OK':
                self.error.emit(f"SONG_START error: {resp}")
                return

            for i, (t, m, f) in enumerate(events):
                if self._stop_requested:
                    return

                line = f"EVENT {t} {m} {f}\n".encode()
                self.ser.write(line)
                self.progress.emit(i, total)

                # Wait for ACK from firmware every ACK_INTERVAL events
                if (i + 1) % ACK_INTERVAL == 0:
                    ack = self.ser.readline().decode(errors='ignore').strip()
                    if ack != 'ACK':
                        self.error.emit(f"Expected ACK, got: '{ack}'")
                        return

            self.ser.write(b'SONG_END\n')

            # Wait for READY with timeout
            deadline = time.time() + 10
            while time.time() < deadline:
                if self._stop_requested:
                    return
                resp = self.ser.readline().decode(errors='ignore').strip()
                if resp == 'READY':
                    break
            else:
                self.error.emit("Timed out waiting for READY")
                return

            self.progress.emit(total, total)
            self.status.emit("Playing…")
            self.ser.write(b'PLAY\n')

            # Wait for DONE with timeout (max song duration + 30s margin)
            max_wait = 600  # 10 minute max
            if events:
                max_wait = max(events[-1][0] / 1000.0 + 30, 30)
            deadline = time.time() + max_wait

            while time.time() < deadline:
                if self._stop_requested:
                    return
                resp = self.ser.readline().decode(errors='ignore').strip()
                if resp in ('DONE', 'STOPPED'):
                    break
            else:
                self.error.emit("Timed out waiting for playback to finish")
                return

            self.status.emit("Finished")
            self.done.emit()

        except Exception as e:
            self.error.emit(str(e))


# ─── Main Window ──────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Singing Servo")
        self.setMinimumWidth(700)

        self.midi_file   = None
        self.track_names = []
        self.worker      = SerialWorker()
        self._connect_worker_signals()

        self._build_ui()
        self._scan_ports()

        self._play_timer  = QTimer()
        self._play_start  = 0
        self._play_timer.timeout.connect(self._tick_timer)

    # ── Worker signal connections ─────────────────────────────────────────────

    def _connect_worker_signals(self):
        self.worker.connected.connect(self._on_connected)
        self.worker.progress.connect(self._on_progress)
        self.worker.status.connect(self._on_status)
        self.worker.done.connect(self._on_done)
        self.worker.error.connect(self._on_error)

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(12)
        root.setContentsMargins(16, 16, 16, 16)

        # ── Serial ──
        serial_box = QGroupBox("Serial Connection")
        sl = QHBoxLayout(serial_box)

        self.port_combo = QComboBox()
        self.port_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.refresh_btn = QPushButton("⟳")
        self.refresh_btn.setFixedWidth(32)
        self.refresh_btn.clicked.connect(self._scan_ports)
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.clicked.connect(self._on_connect_click)

        sl.addWidget(QLabel("Port:"))
        sl.addWidget(self.port_combo)
        sl.addWidget(self.refresh_btn)
        sl.addWidget(self.connect_btn)
        root.addWidget(serial_box)

        # ── File ──
        file_box = QGroupBox("Music File")
        fl = QHBoxLayout(file_box)

        self.file_label = QLabel("No file loaded")
        self.file_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        browse_midi_btn = QPushButton("Load MIDI…")
        browse_midi_btn.clicked.connect(self._browse_file)
        browse_audio_btn = QPushButton("Load Audio…")
        browse_audio_btn.setToolTip("MP3, WAV, FLAC, OGG → auto-splits into stems")
        browse_audio_btn.clicked.connect(self._browse_audio)

        fl.addWidget(self.file_label)
        fl.addWidget(browse_midi_btn)
        fl.addWidget(browse_audio_btn)
        root.addWidget(file_box)

        # ── Track → Motor assignment ──
        track_box = QGroupBox("Track → Motor Assignment")
        tl = QVBoxLayout(track_box)

        self.track_table = QTableWidget(0, 2)
        self.track_table.setHorizontalHeaderLabels(["MIDI Track", "Motor"])
        self.track_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.track_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.track_table.setColumnWidth(1, 120)
        self.track_table.verticalHeader().setVisible(False)
        self.track_table.setEditTriggers(QTableWidget.NoEditTriggers)
        tl.addWidget(self.track_table)
        root.addWidget(track_box)

        # ── Playback controls ──
        ctrl_box = QGroupBox("Playback")
        cl = QVBoxLayout(ctrl_box)

        btn_row = QHBoxLayout()
        self.play_btn = QPushButton("▶  Upload & Play")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._on_play_click)
        self.stop_btn = QPushButton("■  Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop_click)
        btn_row.addWidget(self.play_btn)
        btn_row.addWidget(self.stop_btn)
        cl.addLayout(btn_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("Ready")
        self.progress_bar.setValue(0)
        cl.addWidget(self.progress_bar)

        self.elapsed_label = QLabel("Elapsed: 0:00")
        self.elapsed_label.setAlignment(Qt.AlignCenter)
        cl.addWidget(self.elapsed_label)

        root.addWidget(ctrl_box)

        # ── Status bar ──
        self.statusBar().showMessage("Not connected")

    # ── Port scanning ─────────────────────────────────────────────────────────

    def _scan_ports(self):
        self.port_combo.clear()
        ports = serial.tools.list_ports.comports()
        for p in ports:
            self.port_combo.addItem(f"{p.device}  —  {p.description}", p.device)
        if not ports:
            self.port_combo.addItem("No ports found")

    # ── File loading ──────────────────────────────────────────────────────────

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open MIDI File", "", "MIDI Files (*.mid *.midi)"
        )
        if not path:
            return
        try:
            self.midi_file = mido.MidiFile(path)
        except Exception as e:
            QMessageBox.critical(self, "MIDI Error", str(e))
            return

        self.file_label.setText(Path(path).name)
        self.track_names = get_track_names(self.midi_file)
        self._populate_track_table()
        self._update_play_btn()

    def _populate_track_table(self):
        self.track_table.setRowCount(0)
        motor_options = ["None"] + [f"Motor {i}" for i in range(5)]

        for i, name in enumerate(self.track_names):
            row = self.track_table.rowCount()
            self.track_table.insertRow(row)
            self.track_table.setItem(row, 0, QTableWidgetItem(name))

            combo = QComboBox()
            combo.addItems(motor_options)
            if i < 5:
                combo.setCurrentIndex(i + 1)
            self.track_table.setCellWidget(row, 1, combo)

    # ── Audio conversion ──────────────────────────────────────────────────────

    def _browse_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Audio File", "",
            "Audio Files (*.mp3 *.wav *.flac *.ogg);;All Files (*)"
        )
        if not path:
            return

        self._converter = AudioToMidiConverter(path)
        self._converter.progress.connect(self._on_convert_progress)
        self._converter.finished.connect(self._on_convert_finished)
        self._converter.error.connect(self._on_convert_error)

        self._convert_dialog = QProgressDialog(
            "Starting audio conversion...", "Cancel", 0, 100, self
        )
        self._convert_dialog.setWindowTitle("Converting Audio to MIDI")
        self._convert_dialog.setMinimumWidth(400)
        self._convert_dialog.canceled.connect(self._on_convert_cancel)
        self._convert_dialog.show()

        self.file_label.setText(f"Converting: {Path(path).name}")
        self._converter.start()

    def _on_convert_progress(self, msg: str, pct: int):
        if hasattr(self, '_convert_dialog') and self._convert_dialog:
            self._convert_dialog.setLabelText(msg)
            self._convert_dialog.setValue(pct)

    def _on_convert_finished(self, mid):
        if hasattr(self, '_convert_dialog') and self._convert_dialog:
            self._convert_dialog.close()
            self._convert_dialog = None

        self.midi_file = mid
        self.track_names = get_track_names(self.midi_file)
        self._populate_track_table()
        self._update_play_btn()
        self.file_label.setText("Audio converted (stems ready)")
        self.statusBar().showMessage("Audio converted to MIDI successfully")

    def _on_convert_error(self, msg: str):
        if hasattr(self, '_convert_dialog') and self._convert_dialog:
            self._convert_dialog.close()
            self._convert_dialog = None

        self.file_label.setText("No file loaded")
        QMessageBox.critical(self, "Conversion Error", msg)

    def _on_convert_cancel(self):
        if hasattr(self, '_converter') and self._converter:
            self._converter.cancel()
            self._converter.wait(5000)
        self.file_label.setText("No file loaded")

    # ── Connection ────────────────────────────────────────────────────────────

    def _on_connect_click(self):
        port = self.port_combo.currentData()
        if not port:
            QMessageBox.warning(self, "No Port", "Please select a serial port.")
            return
        self.worker.port = port
        self.connect_btn.setEnabled(False)
        self.statusBar().showMessage(f"Connecting to {port}…")
        self.worker.do_connect(port)

    def _on_connected(self, ok: bool, port: str):
        if ok:
            self.statusBar().showMessage(f"Connected: {port}")
            self.connect_btn.setText("Reconnect")
        else:
            self.statusBar().showMessage("Connection failed")
        self.connect_btn.setEnabled(True)
        self._update_play_btn()

    # ── Playback ──────────────────────────────────────────────────────────────

    def _get_track_motor_map(self) -> dict:
        mapping = {}
        for row in range(self.track_table.rowCount()):
            combo = self.track_table.cellWidget(row, 1)
            idx = combo.currentIndex()
            if idx == 0:
                mapping[row] = None
            else:
                mapping[row] = idx - 1
        return mapping

    def _on_play_click(self):
        if not self.midi_file:
            return

        track_motor_map = self._get_track_motor_map()
        events = midi_to_events(self.midi_file, track_motor_map)

        if not events:
            QMessageBox.warning(self, "No Events", "No note events found for assigned motors.")
            return

        self.play_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Uploading…")
        self._play_start = time.time()
        self._play_timer.start(500)

        self.worker.port = self.port_combo.currentData()
        self.worker.do_upload_play(events)

    def _on_stop_click(self):
        self.worker.do_stop()
        self._play_timer.stop()
        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setFormat("Stopped")

    def _on_progress(self, current: int, total: int):
        if total > 0:
            pct = int(current * 100 / total)
            self.progress_bar.setValue(pct)
            self.progress_bar.setFormat(f"Uploading… {current}/{total}")

    def _on_status(self, msg: str):
        self.statusBar().showMessage(msg)

    def _on_done(self):
        self._play_timer.stop()
        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("Done")

    def _on_error(self, msg: str):
        self._play_timer.stop()
        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setFormat("Error")
        QMessageBox.critical(self, "Error", msg)

    def _tick_timer(self):
        elapsed = int(time.time() - self._play_start)
        m, s = divmod(elapsed, 60)
        self.elapsed_label.setText(f"Elapsed: {m}:{s:02d}")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _update_play_btn(self):
        has_file = self.midi_file is not None
        has_port = bool(self.port_combo.currentData())
        self.play_btn.setEnabled(has_file and has_port)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
