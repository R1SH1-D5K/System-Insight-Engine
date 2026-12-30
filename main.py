"""Entry point for System Insight Engine."""

import sys

from PySide6.QtCore import QLockFile
from PySide6.QtWidgets import QApplication, QMessageBox

import config
from database.db_manager import DatabaseManager
from engine import Engine
from ui.main_window import MainWindow

logger = config.setup_logging()


def main() -> int:
    if sys.platform == "win32":
        # Without its own id, the taskbar groups the window under python.exe.
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SystemInsightEngine")

    app = QApplication(sys.argv)
    app.setApplicationName("System Insight Engine")

    # Two copies would record every sample twice.
    lock = QLockFile(str(config.DATA_DIR / ".running.lock"))
    if not lock.tryLock(100):
        QMessageBox.information(
            None, "System Insight Engine", "System Insight Engine is already running.")
        return 0

    db = DatabaseManager(config.DB_PATH)
    config.load_settings(db)
    engine = Engine(db)
    window = MainWindow(engine)
    engine.start()
    window.show()
    try:
        return app.exec()
    finally:
        engine.stop()
        db.close()
        logger.info("Stopped.")


if __name__ == "__main__":
    sys.exit(main())
