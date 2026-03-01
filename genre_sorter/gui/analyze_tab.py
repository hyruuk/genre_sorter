"""Recommend tab — cross-validated genre analysis with recommendations."""

from PyQt6.QtCore import Qt, QSettings
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QProgressBar, QComboBox, QSpinBox, QDoubleSpinBox,
    QCheckBox, QGroupBox, QSplitter, QFrame,
)

from genre_sorter.core.scanner import scan_genre_tree
from genre_sorter.core.analyze import AnalyzeResult, AnalyzeTrackResult
from .folder_selector import FolderSelector
from .results_table import create_results_table
from .prob_chart import ProbabilityBarWidget
from .workers import AnalyzeWorker

# Table column indices
COL_TRACK = 0
COL_CURRENT = 1
COL_PREDICTED = 2
COL_CONFIDENCE = 3
COL_MATCH = 4


class RecommendTab(QWidget):
    """Recommend mode — cross-validate existing genre assignments."""

    def __init__(self, settings: QSettings, folder_selector: FolderSelector, parent=None):
        super().__init__(parent)
        self._settings = settings
        self._folder_selector = folder_selector
        self._worker: AnalyzeWorker | None = None
        self._result: AnalyzeResult | None = None
        self._track_results: list[AnalyzeTrackResult] = []

        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # Settings row
        settings_row = QHBoxLayout()

        settings_row.addWidget(QLabel("Min samples:"))
        self._min_samples = QSpinBox()
        self._min_samples.setRange(2, 50)
        self._min_samples.setValue(int(self._settings.value("min_samples", 3)))
        self._min_samples.setToolTip("Minimum tracks per genre to include in analysis")
        settings_row.addWidget(self._min_samples)

        settings_row.addSpacing(20)

        settings_row.addWidget(QLabel("Features:"))
        self._feature_mode = QComboBox()
        self._feature_mode.addItems(["combined", "librosa", "panns"])
        saved_mode = self._settings.value("feature_mode", "combined")
        idx = self._feature_mode.findText(saved_mode)
        if idx >= 0:
            self._feature_mode.setCurrentIndex(idx)
        self._feature_mode.setToolTip(
            "combined = librosa + PANNs (best accuracy)\n"
            "librosa = handcrafted features only (faster)\n"
            "panns = pretrained embeddings only"
        )
        settings_row.addWidget(self._feature_mode)

        settings_row.addSpacing(20)

        settings_row.addWidget(QLabel("Confidence threshold:"))
        self._threshold = QDoubleSpinBox()
        self._threshold.setRange(0.0, 1.0)
        self._threshold.setSingleStep(0.05)
        self._threshold.setValue(float(self._settings.value("confidence_threshold", 0.5)))
        settings_row.addWidget(self._threshold)

        settings_row.addSpacing(20)

        self._parallel_check = QCheckBox("Parallel")
        self._parallel_check.setChecked(
            self._settings.value("parallel", "false") == "true"
        )
        self._parallel_check.setToolTip("Parallelize librosa extraction across CPU cores")
        self._parallel_check.toggled.connect(self._on_parallel_toggled)
        settings_row.addWidget(self._parallel_check)

        self._workers_spin = QSpinBox()
        self._workers_spin.setRange(2, 32)
        self._workers_spin.setValue(int(self._settings.value("n_workers", 4)))
        self._workers_spin.setPrefix("Workers: ")
        self._workers_spin.setEnabled(self._parallel_check.isChecked())
        settings_row.addWidget(self._workers_spin)

        settings_row.addStretch()

        self._analyze_btn = QPushButton("Recommend")
        self._analyze_btn.clicked.connect(self._on_analyze)
        settings_row.addWidget(self._analyze_btn)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setProperty("danger", True)
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self._on_cancel)
        settings_row.addWidget(self._cancel_btn)

        layout.addLayout(settings_row)

        # Progress
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)

        # CV accuracy display
        self._accuracy_label = QLabel("")
        self._accuracy_label.setProperty("heading", True)
        self._accuracy_label.setVisible(False)
        layout.addWidget(self._accuracy_label)

        # Filter row
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Show:"))
        self._filter_combo = QComboBox()
        self._filter_combo.addItems(["All tracks", "Mismatches only"])
        self._filter_combo.currentIndexChanged.connect(self._apply_filters)
        filter_row.addWidget(self._filter_combo)

        filter_row.addSpacing(20)
        filter_row.addWidget(QLabel("Min confidence:"))
        self._confidence_filter = QDoubleSpinBox()
        self._confidence_filter.setRange(0.0, 1.0)
        self._confidence_filter.setSingleStep(0.05)
        self._confidence_filter.setValue(0.0)
        self._confidence_filter.valueChanged.connect(self._apply_filters)
        filter_row.addWidget(self._confidence_filter)

        filter_row.addStretch()

        self._count_label = QLabel("")
        filter_row.addWidget(self._count_label)

        layout.addLayout(filter_row)

        # Splitter: table + detail panel
        splitter = QSplitter(Qt.Orientation.Vertical)

        # Results table
        headers = ["Track", "Current Genre", "Predicted Genre", "Confidence", "Match"]
        self._table, self._model, self._proxy = create_results_table(headers, self)
        self._table.selectionModel().selectionChanged.connect(self._on_selection_changed)
        splitter.addWidget(self._table)

        # Detail panel
        detail_frame = QFrame()
        detail_layout = QVBoxLayout(detail_frame)
        detail_layout.setContentsMargins(4, 4, 4, 4)

        self._detail_label = QLabel("Select a track to see probability distribution")
        detail_layout.addWidget(self._detail_label)

        self._prob_chart = ProbabilityBarWidget()
        detail_layout.addWidget(self._prob_chart)

        splitter.addWidget(detail_frame)
        splitter.setSizes([500, 200])

        layout.addWidget(splitter, stretch=1)

    def _on_parallel_toggled(self, checked: bool):
        self._workers_spin.setEnabled(checked)

    def _on_analyze(self):
        folder = self._folder_selector.folder_path
        if not folder:
            self._status_label.setText("Please select a genre folder first.")
            return

        # Save settings
        self._settings.setValue("analyze/folder", folder)
        self._settings.setValue("min_samples", self._min_samples.value())
        self._settings.setValue("confidence_threshold", self._threshold.value())
        self._settings.setValue("feature_mode", self._feature_mode.currentText())
        self._settings.setValue("parallel", "true" if self._parallel_check.isChecked() else "false")
        self._settings.setValue("n_workers", self._workers_spin.value())

        # Scan
        excluded = self._folder_selector.excluded_folders
        genre_tree = scan_genre_tree(folder, exclude_folders=excluded)

        if genre_tree.total_tracks == 0:
            self._status_label.setText("No WAV files found in selected folder.")
            return

        # Clear previous
        self._model.clear()
        self._prob_chart.clear()
        self._accuracy_label.setVisible(False)
        self._track_results = []

        # Start worker
        self._analyze_btn.setEnabled(False)
        self._cancel_btn.setVisible(True)
        self._progress_bar.setVisible(True)
        self._progress_bar.setValue(0)

        cache_path = self._settings.value("cache_path", None)
        feature_mode = self._feature_mode.currentText()
        self._worker = AnalyzeWorker(
            genre_tree,
            min_samples=self._min_samples.value(),
            feature_mode=feature_mode,
            parallel=self._parallel_check.isChecked(),
            n_workers=self._workers_spin.value(),
            cache_path=cache_path,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_result.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_cancel(self):
        if self._worker:
            self._worker.cancel()
            self._worker.wait()
        self._finish_ui()
        self._status_label.setText("Cancelled.")

    def _on_progress(self, current: int, total: int, filename: str):
        self._progress_bar.setMaximum(total)
        self._progress_bar.setValue(current)
        self._status_label.setText(f"Extracting features: {current}/{total} — {filename}")

    def _on_finished(self, result: AnalyzeResult):
        self._result = result
        self._track_results = result.track_results
        self._finish_ui()

        # Show accuracy
        acc = result.cv_results.accuracy
        k = result.cv_results.k_folds
        self._accuracy_label.setText(
            f"Cross-validation accuracy: {acc:.1%}  ({k}-fold, "
            f"{result.total_tracks_analyzed} tracks, "
            f"{len(result.cv_results.per_class_f1)} genres)"
        )
        self._accuracy_label.setVisible(True)

        if result.excluded_genres:
            excluded_str = ", ".join(sorted(result.excluded_genres))
            self._status_label.setText(
                f"Done. Excluded genres (< {self._min_samples.value()} samples): {excluded_str}"
            )
        else:
            self._status_label.setText("Analysis complete.")

        # Populate table
        self._populate_table(result.track_results)

    def _on_error(self, msg: str):
        self._finish_ui()
        self._status_label.setText(f"Error: {msg}")

    def _finish_ui(self):
        self._analyze_btn.setEnabled(True)
        self._cancel_btn.setVisible(False)
        self._progress_bar.setVisible(False)
        self._worker = None

    def _populate_table(self, results: list[AnalyzeTrackResult]):
        green = QColor("#a6e3a1")
        red = QColor("#f38ba8")
        yellow = QColor("#f9e2af")

        rows = []
        colors = []
        for r in results:
            conf_display = round(r.confidence, 4)
            match_str = "Yes" if r.is_match else "No"
            rows.append([r.filename, r.current_genre, r.predicted_genre, conf_display, match_str])

            row_color = [None, None, None, None, None]
            if r.is_match:
                row_color[COL_MATCH] = green
            else:
                row_color[COL_MATCH] = red
                row_color[COL_PREDICTED] = yellow
            colors.append(row_color)

        self._model.set_data(rows, colors)
        self._table.resizeColumnsToContents()
        self._apply_filters()

    def _apply_filters(self):
        show_all = self._filter_combo.currentIndex() == 0
        min_conf = self._confidence_filter.value()

        if show_all:
            self._proxy.set_match_filter(COL_MATCH, None)
        else:
            self._proxy.set_match_filter(COL_MATCH, "No")

        self._proxy.set_confidence_filter(COL_CONFIDENCE, min_conf)

        visible = self._proxy.rowCount()
        total = self._model.rowCount()
        self._count_label.setText(f"Showing {visible} / {total} tracks")

    def _on_selection_changed(self):
        indexes = self._table.selectionModel().selectedRows()
        if not indexes:
            self._prob_chart.clear()
            self._detail_label.setText("Select a track to see probability distribution")
            return

        source_row = self._proxy.mapToSource(indexes[0]).row()

        row_data = self._model.get_row_data(source_row)
        if row_data is None:
            return

        # Find matching track result
        filename = row_data[COL_TRACK]
        track = None
        for tr in self._track_results:
            if tr.filename == filename:
                track = tr
                break

        if track:
            self._detail_label.setText(
                f"{track.filename}  —  Current: {track.current_genre}  |  "
                f"Predicted: {track.predicted_genre}  |  "
                f"Confidence: {track.confidence:.2%}"
            )
            self._prob_chart.set_probabilities(track.probabilities, track.current_genre)
