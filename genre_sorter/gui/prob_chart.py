"""Horizontal bar chart showing genre probability distribution."""

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QColor, QPainter, QPen, QBrush
from PyQt6.QtWidgets import QWidget


class ProbabilityBarWidget(QWidget):
    """Horizontal bar chart showing genre probability distribution."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._probabilities: list[tuple[str, float]] = []
        self._current_genre = ""
        self.setMinimumHeight(120)

    def set_probabilities(self, probs: dict[str, float], current_genre: str = ""):
        """Set probability distribution to display."""
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:10]
        self._probabilities = sorted_probs
        self._current_genre = current_genre
        self.update()

    def clear(self):
        self._probabilities = []
        self.update()

    def paintEvent(self, event):
        if not self._probabilities:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        n = len(self._probabilities)
        if n == 0:
            painter.end()
            return

        bar_height = max(12, min(20, (h - 10) // n - 4))
        max_prob = max(p for _, p in self._probabilities)
        if max_prob <= 0:
            painter.end()
            return

        label_width = 140
        bar_area = w - label_width - 60

        y = 5
        for genre, prob in self._probabilities:
            # Label
            painter.setPen(QPen(QColor("#cdd6f4")))
            painter.drawText(0, y, label_width, bar_height,
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                           genre)

            # Bar
            bar_w = int(bar_area * prob / max_prob) if max_prob > 0 else 0
            if genre == self._current_genre:
                color = QColor("#a6e3a1")  # green for current/predicted
            else:
                color = QColor("#89b4fa")  # blue
            painter.setBrush(QBrush(color))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(label_width + 8, y, bar_w, bar_height, 3, 3)

            # Value
            painter.setPen(QPen(QColor("#a6adc8")))
            painter.drawText(label_width + bar_w + 14, y, 50, bar_height,
                           Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                           f"{prob:.2%}")

            y += bar_height + 4

        painter.end()

    def sizeHint(self):
        n = max(len(self._probabilities), 5)
        return QSize(400, n * 24 + 10)
