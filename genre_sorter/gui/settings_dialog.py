"""Settings dialog for application-wide preferences."""

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QPushButton, QLabel, QDoubleSpinBox, QSpinBox,
    QRadioButton, QButtonGroup, QComboBox, QGroupBox, QLineEdit,
    QFileDialog, QMessageBox,
)

from genre_sorter.cache.db import FeatureCache, DEFAULT_CACHE_PATH


class SettingsDialog(QDialog):
    """Application settings dialog."""

    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self._settings = settings
        self.setWindowTitle("Settings")
        self.setMinimumWidth(450)

        self._build_ui()
        self._load_settings()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # Defaults group
        defaults_box = QGroupBox("Defaults")
        form = QFormLayout(defaults_box)

        self._threshold = QDoubleSpinBox()
        self._threshold.setRange(0.0, 1.0)
        self._threshold.setSingleStep(0.05)
        form.addRow("Confidence threshold:", self._threshold)

        self._min_samples = QSpinBox()
        self._min_samples.setRange(2, 50)
        form.addRow("Min samples per genre:", self._min_samples)

        # File mode
        mode_widget = QHBoxLayout()
        self._copy_radio = QRadioButton("Copy")
        self._move_radio = QRadioButton("Move")
        mode_group = QButtonGroup(self)
        mode_group.addButton(self._copy_radio)
        mode_group.addButton(self._move_radio)
        mode_widget.addWidget(self._copy_radio)
        mode_widget.addWidget(self._move_radio)
        mode_widget.addStretch()
        form.addRow("Default file mode:", mode_widget)

        # Feature mode
        self._feature_mode = QComboBox()
        self._feature_mode.addItems(["combined", "librosa", "panns"])
        self._feature_mode.setToolTip(
            "combined = librosa + PANNs (best accuracy)\n"
            "librosa = handcrafted features only (faster, no model download)\n"
            "panns = pretrained embeddings only"
        )
        form.addRow("Feature extraction:", self._feature_mode)

        layout.addWidget(defaults_box)

        # Cache group
        cache_box = QGroupBox("Feature Cache")
        cache_layout = QVBoxLayout(cache_box)

        path_row = QHBoxLayout()
        self._cache_path = QLineEdit()
        self._cache_path.setPlaceholderText(str(DEFAULT_CACHE_PATH))
        path_row.addWidget(self._cache_path, stretch=1)

        browse_btn = QPushButton("Browse")
        browse_btn.setProperty("secondary", True)
        browse_btn.clicked.connect(self._browse_cache)
        path_row.addWidget(browse_btn)

        cache_layout.addLayout(path_row)

        self._cache_info = QLabel("")
        cache_layout.addWidget(self._cache_info)

        clear_btn = QPushButton("Clear Cache")
        clear_btn.setProperty("danger", True)
        clear_btn.clicked.connect(self._clear_cache)
        cache_layout.addWidget(clear_btn)

        layout.addWidget(cache_box)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setProperty("secondary", True)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self._save)
        btn_row.addWidget(save_btn)

        layout.addLayout(btn_row)

    def _load_settings(self):
        self._threshold.setValue(float(self._settings.value("confidence_threshold", 0.5)))
        self._min_samples.setValue(int(self._settings.value("min_samples", 3)))

        mode = self._settings.value("file_mode", "copy")
        if mode == "move":
            self._move_radio.setChecked(True)
        else:
            self._copy_radio.setChecked(True)

        saved_mode = self._settings.value("feature_mode", "combined")
        idx = self._feature_mode.findText(saved_mode)
        if idx >= 0:
            self._feature_mode.setCurrentIndex(idx)

        cache_path = self._settings.value("cache_path", "")
        self._cache_path.setText(cache_path or "")
        self._update_cache_info()

    def _update_cache_info(self):
        try:
            path = self._cache_path.text() or None
            cache = FeatureCache(path)
            self._cache_info.setText(f"Cache entries: {cache.size}")
            cache.close()
        except Exception as e:
            self._cache_info.setText(f"Cache error: {e}")

    def _browse_cache(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Cache Database Location", "", "SQLite (*.db)"
        )
        if path:
            self._cache_path.setText(path)

    def _clear_cache(self):
        reply = QMessageBox.question(
            self, "Clear Cache",
            "Delete all cached features? This will require re-extraction.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            try:
                path = self._cache_path.text() or None
                cache = FeatureCache(path)
                cache.clear()
                cache.close()
                self._update_cache_info()
                QMessageBox.information(self, "Cache Cleared", "Feature cache has been cleared.")
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Failed to clear cache: {e}")

    def _save(self):
        self._settings.setValue("confidence_threshold", self._threshold.value())
        self._settings.setValue("min_samples", self._min_samples.value())
        self._settings.setValue("file_mode", "move" if self._move_radio.isChecked() else "copy")
        self._settings.setValue("feature_mode", self._feature_mode.currentText())

        cache_path = self._cache_path.text().strip()
        if cache_path:
            self._settings.setValue("cache_path", cache_path)
        else:
            self._settings.remove("cache_path")

        self.accept()
