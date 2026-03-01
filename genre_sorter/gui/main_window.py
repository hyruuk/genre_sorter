"""Main application window with tab widget."""

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import (
    QMainWindow, QTabWidget, QStatusBar, QVBoxLayout, QWidget,
)
from PyQt6.QtGui import QAction

from .analyze_tab import RecommendTab
from .sort_tab import SortTab
from .folder_selector import FolderSelector
from .settings_dialog import SettingsDialog


class MainWindow(QMainWindow):
    """Main window with shared target folder, Recommend and Sort tabs."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Genre Sorter")
        self.setMinimumSize(1000, 700)
        self.resize(1200, 800)

        self._settings = QSettings("GenreSorter", "GenreSorter")

        # Menu bar
        self._create_menu_bar()

        # Central widget with shared folder selector + tabs
        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(6, 6, 6, 6)

        # Shared target folder selector
        self._folder_selector = FolderSelector("Training folder:", show_tree=True)
        self._folder_selector.folder_path = self._settings.value(
            "sort/target_folder", "/media/hyruuk/YH_storage/1Music/Playlists_wav"
        )
        self._folder_selector.folder_changed.connect(self._on_folder_changed)
        central_layout.addWidget(self._folder_selector)

        # Tab widget
        self._tabs = QTabWidget()
        self._recommend_tab = RecommendTab(self._settings, self._folder_selector)
        self._sort_tab = SortTab(self._settings, self._folder_selector)

        self._tabs.addTab(self._recommend_tab, "Recommend")
        self._tabs.addTab(self._sort_tab, "Sort")

        central_layout.addWidget(self._tabs, stretch=1)
        self.setCentralWidget(central)

        # Status bar
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("Ready")

    def _on_folder_changed(self, path: str):
        self._settings.setValue("sort/target_folder", path)

    def _create_menu_bar(self):
        menu_bar = self.menuBar()

        # File menu
        file_menu = menu_bar.addMenu("File")

        settings_action = QAction("Settings...", self)
        settings_action.triggered.connect(self._open_settings)
        file_menu.addAction(settings_action)

        file_menu.addSeparator()

        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # Help menu
        help_menu = menu_bar.addMenu("Help")

        about_action = QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _open_settings(self):
        dialog = SettingsDialog(self._settings, self)
        dialog.exec()

    def _show_about(self):
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.about(
            self,
            "About Genre Sorter",
            "Genre Sorter v1.0\n\n"
            "Sorts music by genre using audio feature analysis\n"
            "and machine learning (LightGBM + PANNs).\n\n"
            "Features: librosa + PANNs audio analysis,\n"
            "SQLite caching, cross-validated predictions.",
        )
