import sys
import os

# Append current directory and parent directory to path to ensure absolute imports resolve nicely
main_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(main_dir)
sys.path.append(os.path.dirname(main_dir))

from PySide6.QtWidgets import QApplication
from ui.main_window import MainWindow
from core.app_controller import AppController

def main():
    # 1. Initialize PySide6 Application
    app = QApplication(sys.argv)
    
    # 2. Instantiate main UI Window
    window = MainWindow()

    # 3. Instantiate App Controller (binds UI logic and triggers managers)
    controller = AppController(window)

    # Register controller cleanup to run when window is closed
    window.register_close_callback(controller.cleanup)

    # 4. Display Window and enter Event Loop
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
