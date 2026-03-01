"""Reusable results table with sortable/filterable model."""

from PyQt6.QtCore import Qt, QAbstractTableModel, QModelIndex, QSortFilterProxyModel
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QTableView, QHeaderView


class ResultsTableModel(QAbstractTableModel):
    """Generic table model for result data."""

    def __init__(self, headers: list[str], parent=None):
        super().__init__(parent)
        self._headers = headers
        self._data: list[list] = []
        self._colors: list[list[QColor | None]] = []

    def set_data(self, data: list[list], colors: list[list[QColor | None]] | None = None):
        """Replace all data. Each inner list is a row."""
        self.beginResetModel()
        self._data = data
        self._colors = colors or [
            [None] * len(self._headers) for _ in data
        ]
        self.endResetModel()

    def clear(self):
        self.beginResetModel()
        self._data = []
        self._colors = []
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return len(self._data)

    def columnCount(self, parent=QModelIndex()):
        return len(self._headers)

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return self._data[index.row()][index.column()]
        if role == Qt.ItemDataRole.ForegroundRole:
            color = self._colors[index.row()][index.column()]
            if color:
                return color
        if role == Qt.ItemDataRole.TextAlignmentRole:
            # Right-align numeric columns (confidence)
            val = self._data[index.row()][index.column()]
            if isinstance(val, (int, float)):
                return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        # Store the raw value for sorting
        if role == Qt.ItemDataRole.UserRole:
            return self._data[index.row()][index.column()]
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self._headers[section]
        return None

    def get_row_data(self, row: int) -> list | None:
        if 0 <= row < len(self._data):
            return self._data[row]
        return None


class ResultsFilterProxy(QSortFilterProxyModel):
    """Proxy model for filtering and sorting results."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._filter_column = -1
        self._filter_value = None
        self._min_confidence_col = -1
        self._min_confidence = 0.0

    def set_match_filter(self, column: int, value=None):
        """Filter rows where column matches value. Pass None to clear."""
        self._filter_column = column
        self._filter_value = value
        self.invalidateFilter()

    def set_confidence_filter(self, column: int, min_val: float):
        """Filter rows where confidence column >= min_val."""
        self._min_confidence_col = column
        self._min_confidence = min_val
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row, source_parent):
        model = self.sourceModel()

        # Match filter
        if self._filter_column >= 0 and self._filter_value is not None:
            idx = model.index(source_row, self._filter_column)
            val = model.data(idx, Qt.ItemDataRole.UserRole)
            if val != self._filter_value:
                return False

        # Confidence filter
        if self._min_confidence_col >= 0 and self._min_confidence > 0:
            idx = model.index(source_row, self._min_confidence_col)
            val = model.data(idx, Qt.ItemDataRole.UserRole)
            if isinstance(val, (int, float)) and val < self._min_confidence:
                return False

        return True

    def lessThan(self, left: QModelIndex, right: QModelIndex) -> bool:
        """Sort by raw UserRole data for correct numeric sorting."""
        left_data = self.sourceModel().data(left, Qt.ItemDataRole.UserRole)
        right_data = self.sourceModel().data(right, Qt.ItemDataRole.UserRole)
        if isinstance(left_data, (int, float)) and isinstance(right_data, (int, float)):
            return left_data < right_data
        return str(left_data or "") < str(right_data or "")


def create_results_table(headers: list[str], parent=None) -> tuple[QTableView, ResultsTableModel, ResultsFilterProxy]:
    """Create a configured results table with model and proxy.

    Returns:
        (table_view, model, proxy)
    """
    model = ResultsTableModel(headers, parent)
    proxy = ResultsFilterProxy(parent)
    proxy.setSourceModel(model)

    table = QTableView(parent)
    table.setModel(proxy)
    table.setAlternatingRowColors(True)
    table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QTableView.SelectionMode.SingleSelection)
    table.setSortingEnabled(True)
    table.horizontalHeader().setStretchLastSection(True)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    table.verticalHeader().setVisible(False)

    return table, model, proxy
