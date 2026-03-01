"""QThread workers for long-running operations."""

from typing import Union

from PyQt6.QtCore import QThread, pyqtSignal

from genre_sorter.cache.db import FeatureCache
from genre_sorter.core.scanner import GenreTree
from genre_sorter.core.analyze import run_analysis, AnalyzeResult
from genre_sorter.core.sort import run_sort, SortResult, SortTrackResult


class AnalyzeWorker(QThread):
    """Worker that runs the full analyze pipeline."""

    progress = pyqtSignal(int, int, str)  # current, total, filename
    finished_result = pyqtSignal(object)  # AnalyzeResult
    error = pyqtSignal(str)

    def __init__(
        self,
        genre_tree: GenreTree,
        min_samples: int = 3,
        feature_mode: str = "combined",
        parallel: bool = False,
        n_workers: int = 4,
        cache_path: Union[str, None] = None,
    ):
        super().__init__()
        self._genre_tree = genre_tree
        self._min_samples = min_samples
        self._feature_mode = feature_mode
        self._parallel = parallel
        self._n_workers = n_workers
        self._cache_path = cache_path
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            cache = FeatureCache(self._cache_path) if self._cache_path else FeatureCache()

            def on_progress(current, total, filename):
                if self._cancelled:
                    raise InterruptedError("Cancelled")
                self.progress.emit(current, total, filename)

            result = run_analysis(
                self._genre_tree,
                min_samples=self._min_samples,
                feature_mode=self._feature_mode,
                parallel=self._parallel,
                n_workers=self._n_workers,
                cache=cache,
                progress_callback=on_progress,
            )
            cache.close()

            if not self._cancelled:
                self.finished_result.emit(result)
        except InterruptedError:
            pass
        except Exception as e:
            self.error.emit(str(e))


class SortWorker(QThread):
    """Worker that runs the full sort pipeline."""

    progress = pyqtSignal(int, int, str)  # current, total, label
    file_sorted = pyqtSignal(object)  # SortTrackResult
    finished_result = pyqtSignal(object)  # SortResult
    error = pyqtSignal(str)

    def __init__(
        self,
        genre_tree: GenreTree,
        to_sort_folder: str,
        output_folder: str,
        min_samples: int = 3,
        threshold: float = 0.0,
        use_move: bool = False,
        skip_below_threshold: bool = False,
        preview_only: bool = False,
        feature_mode: str = "combined",
        parallel: bool = False,
        n_workers: int = 4,
        cache_path: Union[str, None] = None,
    ):
        super().__init__()
        self._genre_tree = genre_tree
        self._to_sort_folder = to_sort_folder
        self._output_folder = output_folder
        self._min_samples = min_samples
        self._threshold = threshold
        self._use_move = use_move
        self._skip_below_threshold = skip_below_threshold
        self._preview_only = preview_only
        self._feature_mode = feature_mode
        self._parallel = parallel
        self._n_workers = n_workers
        self._cache_path = cache_path
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            cache = FeatureCache(self._cache_path) if self._cache_path else FeatureCache()

            def on_progress(current, total, label):
                if self._cancelled:
                    raise InterruptedError("Cancelled")
                self.progress.emit(current, total, label)

            def on_file(result: SortTrackResult):
                self.file_sorted.emit(result)

            result = run_sort(
                self._genre_tree,
                self._to_sort_folder,
                self._output_folder,
                min_samples=self._min_samples,
                threshold=self._threshold,
                use_move=self._use_move,
                skip_below_threshold=self._skip_below_threshold,
                preview_only=self._preview_only,
                feature_mode=self._feature_mode,
                parallel=self._parallel,
                n_workers=self._n_workers,
                cache=cache,
                progress_callback=on_progress,
                file_callback=on_file,
            )
            cache.close()

            if not self._cancelled:
                self.finished_result.emit(result)
        except InterruptedError:
            pass
        except Exception as e:
            self.error.emit(str(e))
