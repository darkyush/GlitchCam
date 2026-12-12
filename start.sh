import sys
from PySide6.QtWidgets import QApplication
from glitchcam.window import MainWindow

app = QApplication(sys.argv)
app.setApplicationName("GlitchCam")
app.setStyleSheet("""
QWidget { background: #101018; color: #eeeaf7; font-family: sans-serif; font-size: 13px; }
QMainWindow { background: #101018; }
QPushButton { background: #28213b; border: 1px solid #6d4bb8; border-radius: 8px; padding: 9px 14px; }
QPushButton:hover { background: #3a2a59; }
QPushButton:disabled { color: #777; background: #191722; border-color: #333; }
QLineEdit, QSpinBox, QComboBox { background: #191722; border: 1px solid #49405e; border-radius: 6px; padding: 7px; }
QSlider::groove:horizontal { height: 6px; background: #393044; border-radius: 3px; }
QSlider::handle:horizontal { background: #b68cff; width: 15px; margin: -5px 0; border-radius: 7px; }
QTabWidget::pane { border: 1px solid #342b48; border-radius: 8px; }
QTabBar::tab { background: #191722; padding: 10px 18px; border-top-left-radius: 7px; border-top-right-radius: 7px; }
QTabBar::tab:selected { background: #34234f; }
QLabel#heading { color: #c9a7ff; font-size: 20px; font-weight: bold; }
""")
window = MainWindow()
window.show()
sys.exit(app.exec())
