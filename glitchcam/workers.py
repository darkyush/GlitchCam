from PySide6.QtCore import QThread, Signal


class FuncWorker(QThread):
    """Run a blocking function (ffmpeg etc.) off the UI thread."""
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.args = args

    def run(self):
        try:
            self.succeeded.emit(self.fn(*self.args))
        except Exception as e:
            self.failed.emit(str(e) or e.__class__.__name__)
