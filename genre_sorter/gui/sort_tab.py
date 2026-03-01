"""Sort tab — classify new tracks and sort into genre folders (two-step)."""

import os
from PyQt6.QtCore import Qt, QSettings
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QProgressBar, QSpinBox, QDoubleSpinBox, QRadioButton,
    QButtonGroup, QCheckBox, QComboBox, QGroupBox, QFrame,
    QSplitter,
)

from genre_sorter.core.scanner import scan_genre_tree
from genre_sorter.core.sort import SortTrackResult
from genre_sorter.core.file_ops import safe_copy, safe_move
from .folder_selector import FolderSelector, SimpleFolderSelector
from .results_table import create_results_table
from .prob_chart import ProbabilityBarWidget
from .workers import SortWorker

# Column indices
COL_TRACK = 0
COL_GENRE = 1
COL_CONF = 2
COL_STATUS = 3


class SortTab(QWidget):
    """Sort mode — classify new tracks and organize into genre folders.

    Two-step workflow:
    1. Click "Predict" to classify tracks (preview only).
    2. Review results and probability weights.
    3. Click "Generate folder structure" to actually copy/move files.
    """

    def __init__(self, settings: QSettings, folder_selector: FolderSelector, parent=None):
        super().__init__(parent)
        self._settings = settings
        self._folder_selector = folder_selector
        self._worker: SortWorker | None = None
        self._predictions: list[SortTrackResult] = []

        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # To-sort folder
        self._tosort_selector = SimpleFolderSelector("To sort folder:")
        self._tosort_selector.folder_path = self._settings.value(
            "sort/tosort_folder", ""
        )
        layout.addWidget(self._tosort_selector)

        # Output folder
        self._output_selector = SimpleFolderSelector("Output folder:")
        self._output_selector.folder_path = self._settings.value(
            "sort/output_folder", ""
        )
        layout.addWidget(self._output_selector)

        # Options row
        options_box = QGroupBox("Options")
        options_layout = QHBoxLayout(options_box)

        # Copy/Move
        self._copy_radio = QRadioButton("Copy")
        self._move_radio = QRadioButton("Move")
        mode_group = QButtonGroup(self)
        mode_group.addButton(self._copy_radio)
        mode_group.addButton(self._move_radio)
        default_mode = self._settings.value("file_mode", "copy")
        if default_mode == "move":
            self._move_radio.setChecked(True)
        else:
            self._copy_radio.setChecked(True)
        options_layout.addWidget(self._copy_radio)
        options_layout.addWidget(self._move_radio)

        options_layout.addSpacing(20)

        # Skip below threshold
        self._skip_check = QCheckBox("Skip below threshold")
        self._skip_check.setChecked(
            self._settings.value("skip_below_threshold", "false") == "true"
        )
        options_layout.addWidget(self._skip_check)

        options_layout.addSpacing(20)

        options_layout.addWidget(QLabel("Threshold:"))
        self._threshold = QDoubleSpinBox()
        self._threshold.setRange(0.0, 1.0)
        self._threshold.setSingleStep(0.05)
        self._threshold.setValue(float(self._settings.value("confidence_threshold", 0.5)))
        options_layout.addWidget(self._threshold)

        options_layout.addSpacing(20)

        options_layout.addWidget(QLabel("Min samples:"))
        self._min_samples = QSpinBox()
        self._min_samples.setRange(2, 50)
        self._min_samples.setValue(int(self._settings.value("min_samples", 3)))
        options_layout.addWidget(self._min_samples)

        options_layout.addSpacing(20)

        options_layout.addWidget(QLabel("Features:"))
        self._feature_mode = QComboBox()
        self._feature_mode.addItems(["combined", "librosa", "panns"])
        saved_mode = self._settings.value("feature_mode", "combined")
        idx = self._feature_mode.findText(saved_mode)
        if idx >= 0:
            self._feature_mode.setCurrentIndex(idx)
        options_layout.addWidget(self._feature_mode)

        options_layout.addSpacing(20)

        self._parallel_check = QCheckBox("Parallel")
        self._parallel_check.setChecked(
            self._settings.value("parallel", "false") == "true"
        )
        self._parallel_check.toggled.connect(
            lambda checked: self._workers_spin.setEnabled(checked)
        )
        options_layout.addWidget(self._parallel_check)

        self._workers_spin = QSpinBox()
        self._workers_spin.setRange(2, 32)
        self._workers_spin.setValue(int(self._settings.value("n_workers", 4)))
        self._workers_spin.setPrefix("Workers: ")
        self._workers_spin.setEnabled(self._parallel_check.isChecked())
        options_layout.addWidget(self._workers_spin)

        options_layout.addStretch()
        layout.addWidget(options_box)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        self._predict_btn = QPushButton("Predict")
        self._predict_btn.clicked.connect(self._on_predict)
        btn_row.addWidget(self._predict_btn)

        self._generate_btn = QPushButton("Generate folder structure")
        self._generate_btn.setEnabled(False)
        self._generate_btn.clicked.connect(self._on_generate)
        btn_row.addWidget(self._generate_btn)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setProperty("danger", True)
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._cancel_btn)

        layout.addLayout(btn_row)

        # Progress
        self._progress_bar = QProgressBar()
        self._progress_bar.setVisible(False)
        layout.addWidget(self._progress_bar)

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)

        # Splitter: table + detail panel
        splitter = QSplitter(Qt.Orientation.Vertical)

        # Results table
        headers = ["Track", "Predicted Genre", "Confidence", "Status"]
        self._table, self._model, self._proxy = create_results_table(headers, self)
        self._table.selectionModel().selectionChanged.connect(self._on_selection_changed)
        splitter.addWidget(self._table)

        # Detail panel (probability distribution)
        detail_frame = QFrame()
        detail_layout = QVBoxLayout(detail_frame)
        detail_layout.setContentsMargins(4, 4, 4, 4)

        self._detail_label = QLabel("Select a track to see probability distribution")
        detail_layout.addWidget(self._detail_label)

        self._prob_chart = ProbabilityBarWidget()
        detail_layout.addWidget(self._prob_chart)

        splitter.addWidget(detail_frame)
        splitter.setSizes([400, 200])

        layout.addWidget(splitter, stretch=1)

        # Summary
        self._summary_frame = QFrame()
        summary_layout = QHBoxLayout(self._summary_frame)
        summary_layout.setContentsMargins(4, 4, 4, 4)
        self._summary_label = QLabel("")
        summary_layout.addWidget(self._summary_label)
        self._summary_frame.setVisible(False)
        layout.addWidget(self._summary_frame)

    # --- Step 1: Predict ---

    def _on_predict(self):
        target = self._folder_selector.folder_path
        tosort = self._tosort_selector.folder_path

        if not target:
            self._status_label.setText("Please select a training folder.")
            return
        if not tosort:
            self._status_label.setText("Please select a folder with tracks to sort.")
            return

        # Validate to-sort folder has WAV files
        from genre_sorter.core.scanner import scan_flat_folder as _scan_flat
        tosort_files = _scan_flat(tosort)
        if not tosort_files:
            self._status_label.setText(f"No WAV files found in: {tosort}")
            return

        self._status_label.setText(
            f"Found {len(tosort_files)} WAV files to sort. Starting prediction..."
        )

        # Save settings
        self._settings.setValue("sort/target_folder", target)
        self._settings.setValue("sort/tosort_folder", tosort)
        self._settings.setValue("file_mode", "move" if self._move_radio.isChecked() else "copy")
        self._settings.setValue("skip_below_threshold", "true" if self._skip_check.isChecked() else "false")

        # Scan target
        excluded = self._folder_selector.excluded_folders
        genre_tree = scan_genre_tree(target, exclude_folders=excluded)

        if genre_tree.total_tracks == 0:
            self._status_label.setText("No training tracks found in target folder.")
            return

        # Clear previous
        self._model.clear()
        self._prob_chart.clear()
        self._summary_frame.setVisible(False)
        self._generate_btn.setEnabled(False)
        self._predictions = []

        # Disable buttons
        self._predict_btn.setEnabled(False)
        self._cancel_btn.setVisible(True)
        self._progress_bar.setVisible(True)
        self._progress_bar.setValue(0)

        cache_path = self._settings.value("cache_path", None)
        feature_mode = self._feature_mode.currentText()

        # Always run as preview — no file operations yet
        self._worker = SortWorker(
            genre_tree=genre_tree,
            to_sort_folder=tosort,
            output_folder="/tmp/genre_sorter_preview",
            min_samples=self._min_samples.value(),
            threshold=self._threshold.value(),
            use_move=False,
            skip_below_threshold=self._skip_check.isChecked(),
            preview_only=True,
            feature_mode=feature_mode,
            parallel=self._parallel_check.isChecked(),
            n_workers=self._workers_spin.value(),
            cache_path=cache_path,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.file_sorted.connect(self._on_file_predicted)
        self._worker.finished_result.connect(self._on_predict_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_cancel(self):
        if self._worker:
            self._worker.cancel()
            self._worker.wait()
        self._finish_ui()
        self._status_label.setText("Cancelled.")

    def _on_progress(self, current: int, total: int, label: str):
        self._progress_bar.setMaximum(total)
        self._progress_bar.setValue(current)
        self._status_label.setText(f"{label}  ({current}/{total})")

    def _on_file_predicted(self, result: SortTrackResult):
        """Add row incrementally during prediction."""
        green = QColor("#a6e3a1")
        yellow = QColor("#f9e2af")
        gray = QColor("#6c7086")

        if self._skip_check.isChecked() and not result.above_threshold:
            status_color = gray
        else:
            status_color = yellow  # preview

        row = [
            result.filename,
            result.predicted_genre,
            round(result.confidence, 4),
            result.status,
        ]
        row_colors = [None, None, None, status_color]

        current_data = []
        current_colors = []
        for i in range(self._model.rowCount()):
            current_data.append(self._model.get_row_data(i))
            current_colors.append([None, None, None, None])

        current_data.append(row)
        current_colors.append(row_colors)
        self._model.set_data(current_data, current_colors)

    def _on_predict_finished(self, result):
        """Prediction complete — show results and enable Generate button."""
        self._finish_ui()
        self._predictions = result.track_results

        # Repopulate table with final colors
        self._populate_preview_table(result)

        n_predicted = sum(1 for r in result.track_results if r.status == "preview")
        n_skipped = result.n_skipped
        self._summary_label.setText(
            f"Predicted: {n_predicted}  |  Skipped: {n_skipped}"
        )
        self._summary_frame.setVisible(True)

        self._status_label.setText(
            "Prediction complete. Review results, then click 'Generate folder structure' to copy/move files."
        )

        # Enable the generate button if there are actionable predictions
        if n_predicted > 0:
            self._generate_btn.setEnabled(True)

    def _on_error(self, msg: str):
        self._finish_ui()
        self._status_label.setText(f"Error: {msg}")

    def _finish_ui(self):
        self._predict_btn.setEnabled(True)
        self._cancel_btn.setVisible(False)
        self._progress_bar.setVisible(False)
        self._worker = None

    # --- Step 2: Generate folder structure ---

    def _on_generate(self):
        output = self._output_selector.folder_path
        if not output:
            self._status_label.setText("Please select an output folder.")
            return

        if not self._predictions:
            self._status_label.setText("No predictions to process. Run Predict first.")
            return

        self._settings.setValue("sort/output_folder", output)

        use_move = self._move_radio.isChecked()
        output = os.path.abspath(output)

        self._generate_btn.setEnabled(False)
        self._predict_btn.setEnabled(False)

        n_sorted = 0
        n_skipped = 0
        n_errors = 0
        updated_results = []

        for pred in self._predictions:
            if pred.status == "skipped":
                updated_results.append(pred)
                n_skipped += 1
                continue

            dest_dir = os.path.join(output, pred.predicted_genre)
            try:
                if use_move:
                    dest = safe_move(pred.filepath, dest_dir)
                    status = "moved"
                else:
                    dest = safe_copy(pred.filepath, dest_dir)
                    status = "copied"
                updated_results.append(SortTrackResult(
                    filepath=pred.filepath,
                    filename=pred.filename,
                    predicted_genre=pred.predicted_genre,
                    confidence=pred.confidence,
                    probabilities=pred.probabilities,
                    above_threshold=pred.above_threshold,
                    status=status,
                    dest_path=dest,
                ))
                n_sorted += 1
            except Exception as e:
                updated_results.append(SortTrackResult(
                    filepath=pred.filepath,
                    filename=pred.filename,
                    predicted_genre=pred.predicted_genre,
                    confidence=pred.confidence,
                    probabilities=pred.probabilities,
                    above_threshold=pred.above_threshold,
                    status="error",
                    error=str(e),
                ))
                n_errors += 1

        self._predictions = updated_results
        self._populate_final_table(updated_results)

        self._summary_label.setText(
            f"Sorted: {n_sorted}  |  Skipped: {n_skipped}  |  Errors: {n_errors}"
        )
        self._summary_frame.setVisible(True)

        if n_sorted > 0:
            self._status_label.setText(
                f"Done — {n_sorted} files written to: {output}"
            )
        elif n_errors > 0:
            self._status_label.setText(
                f"Finished with {n_errors} errors. Check Status column for details."
            )
        else:
            self._status_label.setText("No files were sorted.")

        self._predict_btn.setEnabled(True)
        self._generate_btn.setEnabled(False)

    # --- Table population ---

    def _populate_preview_table(self, result):
        yellow = QColor("#f9e2af")
        gray = QColor("#6c7086")

        rows = []
        colors = []
        for r in result.track_results:
            rows.append([
                r.filename,
                r.predicted_genre,
                round(r.confidence, 4),
                r.status,
            ])
            status_color = gray if r.status == "skipped" else yellow
            colors.append([None, None, None, status_color])

        self._model.set_data(rows, colors)
        self._table.resizeColumnsToContents()

    def _populate_final_table(self, results: list[SortTrackResult]):
        green = QColor("#a6e3a1")
        yellow = QColor("#f9e2af")
        red = QColor("#f38ba8")
        gray = QColor("#6c7086")

        rows = []
        colors = []
        for r in results:
            rows.append([
                r.filename,
                r.predicted_genre,
                round(r.confidence, 4),
                r.status,
            ])
            status_color = {
                "copied": green, "moved": green, "preview": yellow,
                "skipped": gray, "error": red,
            }.get(r.status, None)
            colors.append([None, None, None, status_color])

        self._model.set_data(rows, colors)
        self._table.resizeColumnsToContents()

    # --- Probability detail panel ---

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

        filename = row_data[COL_TRACK]
        track = None
        for tr in self._predictions:
            if tr.filename == filename:
                track = tr
                break

        if track:
            self._detail_label.setText(
                f"{track.filename}  —  Predicted: {track.predicted_genre}  |  "
                f"Confidence: {track.confidence:.2%}"
            )
            self._prob_chart.set_probabilities(
                track.probabilities, track.predicted_genre
            )
