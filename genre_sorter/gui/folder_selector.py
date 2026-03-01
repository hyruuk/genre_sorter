"""Folder selector widget with subfolder include/exclude checkboxes."""

import os
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLineEdit,
    QTreeWidget, QTreeWidgetItem, QFileDialog, QLabel,
)


class FolderSelector(QWidget):
    """Folder browser with subfolder tree and checkboxes for include/exclude."""

    folder_changed = pyqtSignal(str)

    def __init__(self, label: str = "Folder:", show_tree: bool = True, parent=None):
        super().__init__(parent)
        self._show_tree = show_tree
        self._folder_path = ""
        self._excluded: set[str] = set()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Browse row
        browse_layout = QHBoxLayout()
        browse_layout.addWidget(QLabel(label))
        self._path_edit = QLineEdit()
        self._path_edit.setReadOnly(True)
        self._path_edit.setPlaceholderText("Select a folder...")
        browse_layout.addWidget(self._path_edit, stretch=1)

        self._browse_btn = QPushButton("Browse")
        self._browse_btn.setProperty("secondary", True)
        self._browse_btn.clicked.connect(self._on_browse)
        browse_layout.addWidget(self._browse_btn)

        layout.addLayout(browse_layout)

        # Tree with checkboxes
        if show_tree:
            self._tree = QTreeWidget()
            self._tree.setHeaderLabels(["Subfolder", "Tracks"])
            self._tree.setAlternatingRowColors(True)
            self._tree.setMaximumHeight(200)
            self._tree.itemChanged.connect(self._on_item_changed)
            layout.addWidget(self._tree)
        else:
            self._tree = None

    @property
    def folder_path(self) -> str:
        return self._folder_path

    @folder_path.setter
    def folder_path(self, path: str):
        self._folder_path = path
        self._path_edit.setText(path)
        if self._show_tree and path:
            self._populate_tree(path)
        self.folder_changed.emit(path)

    @property
    def excluded_folders(self) -> set[str]:
        return self._excluded.copy()

    def _on_browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            self.folder_path = folder

    def _populate_tree(self, root: str):
        self._tree.blockSignals(True)
        self._tree.clear()

        root_path = Path(root)
        if not root_path.is_dir():
            self._tree.blockSignals(False)
            return

        for entry in sorted(root_path.iterdir()):
            if not entry.is_dir():
                continue

            # Count WAV files
            wav_count = sum(
                1 for f in entry.rglob("*.wav")
                if f.is_file()
            )

            item = QTreeWidgetItem([entry.name, str(wav_count)])
            item.setCheckState(0, Qt.CheckState.Checked)
            item.setData(0, Qt.ItemDataRole.UserRole, entry.name)
            self._tree.addTopLevelItem(item)

        self._tree.resizeColumnToContents(0)
        self._tree.blockSignals(False)
        self._excluded.clear()

    def _on_item_changed(self, item: QTreeWidgetItem, column: int):
        if column != 0:
            return
        folder_name = item.data(0, Qt.ItemDataRole.UserRole)
        if item.checkState(0) == Qt.CheckState.Unchecked:
            self._excluded.add(folder_name)
        else:
            self._excluded.discard(folder_name)

    def select_all(self):
        """Check all subfolders."""
        if not self._tree:
            return
        self._tree.blockSignals(True)
        for i in range(self._tree.topLevelItemCount()):
            self._tree.topLevelItem(i).setCheckState(0, Qt.CheckState.Checked)
        self._tree.blockSignals(False)
        self._excluded.clear()

    def deselect_all(self):
        """Uncheck all subfolders."""
        if not self._tree:
            return
        self._tree.blockSignals(True)
        for i in range(self._tree.topLevelItemCount()):
            item = self._tree.topLevelItem(i)
            item.setCheckState(0, Qt.CheckState.Unchecked)
            self._excluded.add(item.data(0, Qt.ItemDataRole.UserRole))
        self._tree.blockSignals(False)


class SimpleFolderSelector(QWidget):
    """Simple folder selector — editable path field + browse button."""

    folder_changed = pyqtSignal(str)

    def __init__(self, label: str = "Folder:", parent=None):
        super().__init__(parent)
        self._folder_path = ""

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel(label))
        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("Type or browse for a folder...")
        self._path_edit.editingFinished.connect(self._on_text_edited)
        layout.addWidget(self._path_edit, stretch=1)

        self._browse_btn = QPushButton("Browse")
        self._browse_btn.setProperty("secondary", True)
        self._browse_btn.clicked.connect(self._on_browse)
        layout.addWidget(self._browse_btn)

    @property
    def folder_path(self) -> str:
        return self._folder_path

    @folder_path.setter
    def folder_path(self, path: str):
        self._folder_path = path
        self._path_edit.setText(path)
        self.folder_changed.emit(path)

    def _on_browse(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            self.folder_path = folder

    def _on_text_edited(self):
        path = self._path_edit.text().strip()
        if path != self._folder_path:
            self._folder_path = path
            self.folder_changed.emit(path)
