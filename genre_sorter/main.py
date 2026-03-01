"""Genre Sorter — entry point."""

import sys

from PyQt6.QtWidgets import QApplication

from genre_sorter.gui.main_window import MainWindow
from genre_sorter.gui.styles import DARK_STYLESHEET


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Genre Sorter")
    app.setOrganizationName("GenreSorter")
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
