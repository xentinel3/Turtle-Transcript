from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QPoint, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QFont, QFontMetrics, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizeGrip,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from turtle_transcription.transcription import TranscriptionConfig
from turtle_transcription.config import ASSET_DIR


SOURCE_LABELS = {
    "system": "System audio",
    "mixed": "System audio + microphone",
    "mic": "Microphone",
}
SOURCE_BADGES = {
    "system": ("▣", "System"),
    "mixed": ("◈", "System + Mic"),
    "mic": ("●", "Mic"),
}
COLOR_TEXT_BOLD = "#29683d"
COLOR_TEXT_NORMAL = "#5bbf7a"
COLOR_BACKGROUND = "#d6f0e8"
COLOR_ACCENT = "#e5877e"
APP_ICON_PATH = ASSET_DIR / "turtle_transcript.png"
APP_ICO_PATH = ASSET_DIR / "turtle_transcript.ico"


def _style(template: str) -> str:
    return (
        template.replace("{COLOR_TEXT_BOLD}", COLOR_TEXT_BOLD)
        .replace("{COLOR_TEXT_NORMAL}", COLOR_TEXT_NORMAL)
        .replace("{COLOR_BACKGROUND}", COLOR_BACKGROUND)
        .replace("{COLOR_ACCENT}", COLOR_ACCENT)
    )


class SettingsDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        system_devices: list[object],
        microphone_devices: list[object],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.setModal(True)
        self.system_devices = system_devices
        self.microphone_devices = microphone_devices
        self._build_ui()
        self._apply_style()
        self._refresh_source_state()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        title = QLabel("Settings")
        title.setObjectName("dialogTitle")
        layout.addWidget(title)

        self.source_combo = QComboBox()
        for source, label in SOURCE_LABELS.items():
            self.source_combo.addItem(label, source)
        self.source_combo.currentIndexChanged.connect(self._refresh_source_state)

        self.system_combo = QComboBox()
        default_system_index = 0
        for index, device in enumerate(self.system_devices):
            label = f"{device.name} {'(default)' if device.is_default else ''}".strip()
            self.system_combo.addItem(label, device.name)
            if device.is_default:
                default_system_index = index
        if self.system_combo.count() > 0:
            self.system_combo.setCurrentIndex(default_system_index)

        self.microphone_combo = QComboBox()
        default_microphone_index = 0
        for index, device in enumerate(self.microphone_devices):
            label = f"{device.name} {'(default)' if device.is_default else ''}".strip()
            self.microphone_combo.addItem(label, device.name)
            if device.is_default:
                default_microphone_index = index
        if self.microphone_combo.count() > 0:
            self.microphone_combo.setCurrentIndex(default_microphone_index)

        self.language_edit = QLineEdit("en")
        self.chunk_spin = QDoubleSpinBox()
        self.chunk_spin.setRange(0.5, 10.0)
        self.chunk_spin.setSingleStep(0.5)
        self.chunk_spin.setValue(1.0)
        self.chunk_spin.setSuffix(" s")

        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(14, 42)
        self.font_size_spin.setValue(22)

        self.bold_check = QCheckBox("Bold transcript text")
        self.bold_check.setChecked(True)

        self.polish_check = QCheckBox("Generate final full-audio transcript on stop")
        self.polish_check.setChecked(True)

        form = QFormLayout()
        form.setSpacing(12)
        form.addRow("Source", self.source_combo)
        form.addRow("System device", self.system_combo)
        form.addRow("Microphone", self.microphone_combo)
        form.addRow("Language", self.language_edit)
        form.addRow("Latency", self.chunk_spin)
        form.addRow("Caption size", self.font_size_spin)
        form.addRow("", self.bold_check)
        form.addRow("", self.polish_check)
        layout.addLayout(form)

        self.status_label = QLabel("")
        self.status_label.setObjectName("dialogStatus")
        layout.addWidget(self.status_label)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            _style(
                """
            QDialog {
                background: {COLOR_BACKGROUND};
            }
            QLabel#dialogTitle {
                color: {COLOR_TEXT_BOLD};
                font-size: 22px;
                font-weight: 800;
            }
            QLabel#dialogStatus {
                color: {COLOR_TEXT_NORMAL};
            }
            QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox {
                background: rgba(255, 255, 255, 220);
                border: 1px solid {COLOR_TEXT_NORMAL};
                border-radius: 11px;
                padding: 9px 10px;
                min-height: 24px;
                color: {COLOR_TEXT_BOLD};
            }
            QCheckBox {
                color: {COLOR_TEXT_BOLD};
                spacing: 8px;
            }
            """
            )
        )

    def _refresh_source_state(self) -> None:
        source = self.source_combo.currentData()
        needs_system = source in {"system", "mixed"}
        needs_mic = source in {"mic", "mixed"}
        self.system_combo.setEnabled(needs_system and self.system_combo.count() > 0)
        self.microphone_combo.setEnabled(needs_mic and self.microphone_combo.count() > 0)
        if needs_mic and self.microphone_combo.count() == 0:
            self.status_label.setText("No microphone device was found. Use system audio for now.")
        else:
            self.status_label.setText("")

    def values(self) -> dict[str, object]:
        source = self.source_combo.currentData()
        return {
            "source": source,
            "system_device_name": self.system_combo.currentData()
            if source in {"system", "mixed"}
            else None,
            "microphone_device_name": self.microphone_combo.currentData()
            if source in {"mic", "mixed"}
            else None,
            "language": self.language_edit.text().strip() or "en",
            "chunk_seconds": float(self.chunk_spin.value()),
            "caption_size": self.font_size_spin.value(),
            "bold": self.bold_check.isChecked(),
            "polish_on_stop": self.polish_check.isChecked(),
        }


class LiveWorker(QThread):
    transcript = Signal(str, str)
    status = Signal(str)
    failed = Signal(str)
    completed = Signal(object)

    def __init__(self, config: object) -> None:
        super().__init__()
        from turtle_transcription.live_engine import LiveTranscriptionEngine

        self.engine = LiveTranscriptionEngine(
            config=config,
            on_text=self.transcript.emit,
            on_status=self.status.emit,
        )

    def run(self) -> None:
        try:
            result = self.engine.run()
        except Exception as error:  # pragma: no cover - UI boundary
            self.failed.emit(str(error))
            return
        self.completed.emit(result)

    def stop(self) -> None:
        self.status.emit("Stopping")
        self.engine.stop()


class FloatingTranscriptBar(QWidget):
    stop_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._drag_offset: QPoint | None = None
        self._caption_text = ""
        self._last_text_chunk = ""
        self._max_caption_chars = 120
        self._settings = QSettings("Turtle", "TurtleTranscript")
        self.setWindowTitle("Turtle Transcript")
        self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            |
            Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        shell = QFrame(self)
        shell.setObjectName("shell")
        layout = QVBoxLayout(shell)
        layout.setContentsMargins(20, 16, 16, 16)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        self.rec_indicator = QLabel()
        self.rec_indicator.setObjectName("recIndicator")
        self.rec_indicator.setFixedSize(12, 12)
        self._blink_phase = 0.0
        self._blink_timer = QTimer(self)
        self._blink_timer.setInterval(50)
        self._blink_timer.timeout.connect(self._blink_indicator)
        self._blink_timer.start()

        self.app_title_label = QLabel("Turtle Transcript")
        self.app_title_label.setObjectName("appTitle")

        self.time_label = QLabel("--:--:--")
        self.time_label.setObjectName("timeLabel")

        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("stopButton")
        self.stop_button.setMinimumSize(76, 36)
        self.stop_button.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Fixed,
        )
        self.stop_button.clicked.connect(self.stop_requested.emit)

        top_row.addWidget(self.rec_indicator)
        top_row.addWidget(self.app_title_label)
        top_row.addWidget(self.time_label)
        top_row.addStretch(1)
        top_row.addWidget(self.stop_button)

        self.text_label = QLabel("Listening...")
        self.text_label.setObjectName("textLabel")
        self.text_label.setWordWrap=True
        self.text_label.setMinimumWidth(420)
        self.text_label.setMinimumHeight(64)
        self.text_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.text_label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)

        layout.addLayout(top_row)
        layout.addWidget(self.text_label)

        bottom_row = QHBoxLayout()
        bottom_row.setContentsMargins(0, 0, 0, 0)
        bottom_row.addStretch(1)
        grip = QSizeGrip(shell)
        grip.setObjectName("resizeGrip")
        bottom_row.addWidget(grip, 0, Qt.AlignmentFlag.AlignRight)
        layout.addLayout(bottom_row)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(shell)
        self.setMinimumSize(720, 150)
        self._restore_geometry()

        self.setStyleSheet(
            _style(
                """
            #shell {
                background: rgba(214, 240, 232, 244);
                border-radius: 22px;
            }
            #recIndicator {
                background: #e03030;
                border-radius: 6px;
                min-width: 12px;
                min-height: 12px;
                max-width: 12px;
                max-height: 12px;
            }
            #appTitle {
                color: {COLOR_TEXT_BOLD};
                font-size: 17px;
                font-weight: 800;
            }
            #timeLabel {
                color: {COLOR_TEXT_NORMAL};
                font-size: 13px;
                font-weight: 700;
            }
            #textLabel {
                color: {COLOR_TEXT_BOLD};
                font-size: 24px;
                font-weight: 800;
                line-height: 130%;
                padding-right: 4px;
            }
            #stopButton {
                background: {COLOR_ACCENT};
                color: white;
                border: 0;
                border-radius: 13px;
                padding: 8px 18px;
                font-weight: 700;
            }
            #stopButton:hover {
                background: #d87369;
            }
            #stopButton:disabled {
                background: rgba(180, 180, 180, 200);
                color: rgba(255, 255, 255, 160);
            }
            #resizeGrip {
                width: 16px;
                height: 16px;
            }
            """
            )
        )

    def set_caption_font(self, point_size: int, bold: bool) -> None:
        font = QFont("Segoe UI", point_size)
        font.setBold(bold)
        self.text_label.setFont(font)
        self._recalculate_caption_limit()

    def update_transcript(self, timestamp: str, text: str) -> None:
        self.time_label.setText(timestamp)
        self._last_text_chunk = text
        next_text = f"{self._caption_text} {text}".strip()
        if self._caption_text and len(next_text) > self._max_caption_chars:
            next_text = text
        self._caption_text = next_text
        self.text_label.setText(self._caption_text)

    def _blink_indicator(self) -> None:
        import math
        self._blink_phase = (self._blink_phase + 0.035) % (2 * math.pi)
        t = (math.sin(self._blink_phase) + 1) / 2
        if getattr(self, "_is_stopping", False):
            r = int(220 + 35 * t)
            g = int(100 + 100 * t)
            b = int(0 + 60 * t)
        else:
            r = int(210 + 45 * t)
            g = int(30 + 200 * t)
            b = int(30 + 200 * t)
        self.rec_indicator.setStyleSheet(
            f"background: rgb({r},{g},{b}); border-radius: 6px;"
            " min-width: 12px; min-height: 12px;"
            " max-width: 12px; max-height: 12px;"
        )

    def update_status(self, status: str) -> None:
        if "stop" in status.lower():
            self._is_stopping = True
            self.stop_button.setEnabled(False)
            self.stop_button.setText("Stopping…")
            self.text_label.setText("Finalizing transcript, please wait…")
        elif not self._caption_text:
            self.text_label.setText("Preparing transcription…")

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._recalculate_caption_limit()
        self._save_geometry()

    def _recalculate_caption_limit(self) -> None:
        metrics = QFontMetrics(self.text_label.font())
        average_char_width = max(1, int(metrics.averageCharWidth() * 1.25))
        line_height = max(1, metrics.lineSpacing())
        available_width = max(1, self.text_label.width() - 16)
        available_height = max(line_height, self.text_label.contentsRect().height())
        line_count = max(1, min(2, available_height // line_height))
        chars_per_line = max(20, available_width // average_char_width)
        self._max_caption_chars = max(48, int(chars_per_line * line_count * 0.72))
        if self._caption_text and len(self._caption_text) > self._max_caption_chars:
            self._caption_text = self._last_text_chunk or self._caption_text[-self._max_caption_chars :]
            self.text_label.setText(self._caption_text)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if (
            event.button() == Qt.MouseButton.LeftButton
            and not self.stop_button.geometry().contains(event.position().toPoint())
        ):
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_offset = None
        self._save_geometry()
        event.accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._save_geometry()
        self.stop_requested.emit()
        super().closeEvent(event)

    def _save_geometry(self) -> None:
        self._settings.setValue("floating_bar_geometry", self.saveGeometry())

    def _restore_geometry(self) -> None:
        geometry = self._settings.value("floating_bar_geometry")
        if geometry:
            self.restoreGeometry(geometry)


class SettingsWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.worker: LiveWorker | None = None
        self._stopping = False
        self.overlay: FloatingTranscriptBar | None = None
        self._settings = QSettings("Turtle", "TurtleTranscript")
        from turtle_transcription.audio import list_capture_devices

        self.system_devices, self.microphone_devices = list_capture_devices()
        self._live_options = self._default_live_options()

        self.setWindowTitle("Turtle Transcript")
        self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.setMinimumSize(560, 420)
        self._build_ui()
        self._apply_style()
        self._restore_main_geometry()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(12)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        logo = QLabel()
        logo.setObjectName("logo")
        logo_pixmap = QPixmap(str(APP_ICON_PATH))
        if not logo_pixmap.isNull():
            logo.setPixmap(
                logo_pixmap.scaled(
                    200,
                    200,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        logo.setFixedSize(200, 200)
        logo.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignHCenter)

        title = QLabel("Turtle Transcript")
        title.setObjectName("title")
        title.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        subtitle = QLabel("A quiet live-caption bar for the audio already playing on your PC.")
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        subtitle.setAlignment(Qt.AlignmentFlag.AlignLeft)
        subtitle.setMinimumHeight(42)
        subtitle.setMaximumWidth(380)

        text_col = QVBoxLayout()
        text_col.setSpacing(6)
        text_col.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        text_col.addWidget(title)
        text_col.addWidget(subtitle)

        header_row = QHBoxLayout()
        header_row.setSpacing(20)
        header_row.addStretch(1)
        header_row.addWidget(logo)
        header_row.addLayout(text_col)
        header_row.addStretch(1)

        self.start_button = QPushButton("Start Live Transcription")
        self.start_button.setObjectName("startButton")
        self.start_button.setMinimumSize(270, 52)
        self.start_button.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.start_button.clicked.connect(self._start_live)

        self.settings_button = QPushButton("⚙")
        self.settings_button.setObjectName("settingsButton")
        self.settings_button.setToolTip("Settings")
        self.settings_button.setMinimumSize(52, 52)
        self.settings_button.setSizePolicy(
            QSizePolicy.Policy.Fixed,
            QSizePolicy.Policy.Fixed,
        )
        self.settings_button.clicked.connect(self._open_settings)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)
        action_row.addWidget(self.start_button, 1)
        action_row.addWidget(self.settings_button)

        self.source_badge = QLabel("")
        self.source_badge.setObjectName("quickBadge")
        self.language_badge = QLabel("")
        self.language_badge.setObjectName("quickBadge")
        self.final_badge = QLabel("")
        self.final_badge.setObjectName("quickBadge")
        quick_row = QHBoxLayout()
        quick_row.setSpacing(8)
        quick_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        quick_row.addWidget(self.source_badge)
        quick_row.addWidget(self.language_badge)
        quick_row.addWidget(self.final_badge)

        self.status_label = QLabel("")
        self.status_label.setObjectName("status")

        layout.addLayout(header_row)
        layout.addSpacing(4)
        layout.addLayout(quick_row)
        layout.addSpacing(10)
        layout.addLayout(action_row)
        layout.addWidget(self.status_label)
        self._refresh_quick_status()

    def _apply_style(self) -> None:
        self.setStyleSheet(
            _style(
                """
            QMainWindow {
                background: {COLOR_BACKGROUND};
            }
            QLabel#title {
                color: {COLOR_TEXT_BOLD};
                font-size: 27px;
                font-weight: 800;
            }
            QLabel#subtitle {
                color: {COLOR_TEXT_NORMAL};
                font-size: 14px;
                padding-bottom: 4px;
            }
            QLabel#status {
                color: {COLOR_TEXT_NORMAL};
                font-size: 13px;
                qproperty-alignment: AlignCenter;
            }
            QPushButton#startButton {
                background: {COLOR_ACCENT};
                color: white;
                border: 0;
                border-radius: 14px;
                padding: 0 22px;
                font-size: 16px;
                font-weight: 800;
            }
            QPushButton#startButton:hover {
                background: #d87369;
            }
            QPushButton#settingsButton {
                background: rgba(255, 255, 255, 190);
                color: {COLOR_TEXT_BOLD};
                border: 1px solid {COLOR_TEXT_NORMAL};
                border-radius: 14px;
                min-width: 48px;
                min-height: 48px;
                font-size: 20px;
                font-weight: 800;
            }
            QPushButton#settingsButton:hover {
                background: rgba(255, 255, 255, 235);
            }
            QLabel#quickBadge {
                background: rgba(255, 255, 255, 170);
                color: {COLOR_TEXT_BOLD};
                border: 1px solid rgba(91, 191, 122, 120);
                border-radius: 12px;
                padding: 5px 10px;
                font-size: 12px;
                font-weight: 800;
            }
            """
            )
        )

    def _default_live_options(self) -> dict[str, object]:
        system_device = next(
            (device.name for device in self.system_devices if device.is_default),
            self.system_devices[0].name if self.system_devices else None,
        )
        microphone_device = next(
            (device.name for device in self.microphone_devices if device.is_default),
            self.microphone_devices[0].name if self.microphone_devices else None,
        )
        return {
            "source": "system",
            "system_device_name": system_device,
            "microphone_device_name": microphone_device,
            "language": "en",
            "chunk_seconds": 1.0,
            "caption_size": 22,
            "bold": True,
            "polish_on_stop": True,
        }

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self, self.system_devices, self.microphone_devices)
        self._apply_options_to_dialog(dialog)
        self._place_dialog_beside_main(dialog)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._live_options = dialog.values()
            self._refresh_quick_status()
            self.status_label.setText("Settings saved.")

    def _refresh_quick_status(self) -> None:
        source = str(self._live_options["source"])
        source_icon, source_text = SOURCE_BADGES.get(source, ("▣", source))
        language = str(self._live_options["language"]).upper()
        final_enabled = bool(self._live_options["polish_on_stop"])
        self.source_badge.setText(f"{source_icon} {source_text}")
        self.language_badge.setText(f"Lang {language}")
        self.final_badge.setText(
            "◆ Final on" if final_enabled else "◇ Final off"
        )

    def _place_dialog_beside_main(self, dialog: QDialog) -> None:
        dialog.adjustSize()
        margin = 14
        main_geometry = self.frameGeometry()
        dialog_size = dialog.sizeHint()
        screen = self.screen()
        available = screen.availableGeometry() if screen else QApplication.primaryScreen().availableGeometry()

        right_x = main_geometry.right() + margin
        left_x = main_geometry.left() - dialog_size.width() - margin
        y = main_geometry.top()

        if right_x + dialog_size.width() <= available.right():
            x = right_x
        elif left_x >= available.left():
            x = left_x
        else:
            x = max(available.left(), min(main_geometry.left(), available.right() - dialog_size.width()))

        y = max(available.top(), min(y, available.bottom() - dialog_size.height()))
        dialog.move(x, y)

    def _apply_options_to_dialog(self, dialog: SettingsDialog) -> None:
        source = str(self._live_options["source"])
        source_index = dialog.source_combo.findData(source)
        if source_index >= 0:
            dialog.source_combo.setCurrentIndex(source_index)

        system_device_name = self._live_options.get("system_device_name")
        if system_device_name:
            system_index = dialog.system_combo.findData(system_device_name)
            if system_index >= 0:
                dialog.system_combo.setCurrentIndex(system_index)

        microphone_device_name = self._live_options.get("microphone_device_name")
        if microphone_device_name:
            microphone_index = dialog.microphone_combo.findData(microphone_device_name)
            if microphone_index >= 0:
                dialog.microphone_combo.setCurrentIndex(microphone_index)

        dialog.language_edit.setText(str(self._live_options["language"]))
        dialog.chunk_spin.setValue(float(self._live_options["chunk_seconds"]))
        dialog.font_size_spin.setValue(int(self._live_options["caption_size"]))
        dialog.bold_check.setChecked(bool(self._live_options["bold"]))
        dialog.polish_check.setChecked(bool(self._live_options["polish_on_stop"]))
        dialog._refresh_source_state()

    def _start_live(self) -> None:
        from turtle_transcription.live_engine import LiveSessionConfig

        if self.worker is not None and self.worker.isRunning():
            self.status_label.setText("A transcription session is already running.")
            return

        self._stopping = False
        source = str(self._live_options["source"])
        if source in {"system", "mixed"} and not self._live_options.get("system_device_name"):
            QMessageBox.warning(self, "Missing device", "No system audio device was found.")
            return
        if source in {"mic", "mixed"} and not self._live_options.get("microphone_device_name"):
            QMessageBox.warning(self, "Missing device", "No microphone device was found.")
            return

        config = LiveSessionConfig(
            source=source,
            system_device_name=self._live_options.get("system_device_name")
            if source in {"system", "mixed"}
            else None,
            microphone_device_name=self._live_options.get("microphone_device_name")
            if source in {"mic", "mixed"}
            else None,
            chunk_seconds=float(self._live_options["chunk_seconds"]),
            min_peak=0.01,
            queue_size=8,
            output_path=None,
            audio_output_path=None,
            polish_on_stop=bool(self._live_options["polish_on_stop"]),
            final_output_path=None,
            transcription=TranscriptionConfig(
                model_name="large-v3-turbo",
                device="cuda",
                compute_type="float16",
                language=str(self._live_options["language"]),
                beam_size=1,
            ),
        )

        self.overlay = FloatingTranscriptBar()
        self.overlay.set_caption_font(
            int(self._live_options["caption_size"]),
            bool(self._live_options["bold"]),
        )
        self.overlay.stop_requested.connect(self._stop_live)
        self.overlay.resize(940, 120)
        self.overlay.show()

        self.worker = LiveWorker(config)
        self.worker.transcript.connect(self.overlay.update_transcript)
        self.worker.status.connect(self._update_status)
        self.worker.failed.connect(self._live_failed)
        self.worker.completed.connect(self._live_completed)
        self.worker.finished.connect(self._worker_finished)
        self.start_button.setEnabled(False)
        self.worker.start()
        self._save_main_geometry()
        self.hide()

    def _update_status(self, status: str) -> None:
        if self.overlay:
            self.overlay.update_status(status)
        self.status_label.setText(status)

    def _stop_live(self) -> None:
        if self._stopping:
            return

        self._stopping = True
        if self.worker and self.worker.isRunning():
            self.worker.stop()
        if self.overlay:
            self.overlay.update_status("Stopping...")

    def _live_failed(self, message: str) -> None:
        self._stopping = False
        if self.overlay:
            self.overlay.close()
            self.overlay = None
        self.show()
        self.start_button.setEnabled(True)
        QMessageBox.critical(self, "Live transcription failed", message)

    def _live_completed(self, result: object) -> None:
        self._stopping = False
        if self.overlay:
            self.overlay.close()
            self.overlay = None
        self.show()
        self._restore_main_geometry()
        details = [f"Live transcript: {result.transcript_path}"]
        if result.audio_path:
            details.append(f"Audio: {result.audio_path}")
        if result.final_transcript_path:
            details.append(f"Final transcript: {result.final_transcript_path}")
        self.status_label.setText("Stopped. " + " | ".join(details))

    def _worker_finished(self) -> None:
        if self.worker:
            self.worker.deleteLater()
            self.worker = None
        self._stopping = False
        self.start_button.setEnabled(True)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._save_main_geometry()
        super().closeEvent(event)

    def _save_main_geometry(self) -> None:
        if self.isVisible():
            self._settings.setValue("settings_window_geometry", self.saveGeometry())

    def _restore_main_geometry(self) -> None:
        geometry = self._settings.value("settings_window_geometry")
        if geometry:
            self.restoreGeometry(geometry)
        else:
            self.resize(600, 460)


def run_ui() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Turtle Transcript")
    app.setWindowIcon(QIcon(str(APP_ICON_PATH)))
    window = SettingsWindow()
    window.show()
    return app.exec()
