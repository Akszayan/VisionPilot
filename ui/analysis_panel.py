from PySide6.QtWidgets import QWidget, QVBoxLayout, QGroupBox, QTextEdit, QPushButton, QLabel
from PySide6.QtCore import Slot

class AnalysisPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()

    def init_ui(self):
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(10, 10, 10, 10)
        self.layout.setSpacing(10)
        
        # Warning Banner
        self.lbl_warning_banner = QLabel("⚠️ WARNING: Qwen reasoning failed to parse. Preserving last valid state.", self)
        self.lbl_warning_banner.setStyleSheet("""
            QLabel {
                background-color: #ffd54f;
                color: #000000;
                font-weight: bold;
                padding: 8px;
                border-radius: 4px;
                font-size: 11px;
                border: 1px solid #ffb300;
            }
        """)
        self.lbl_warning_banner.setWordWrap(True)
        self.lbl_warning_banner.setVisible(False)
        self.layout.addWidget(self.lbl_warning_banner)
        
        # 1. Analysis Output Group
        grp_analysis = QGroupBox("Analysis Output", self)
        analysis_layout = QVBoxLayout(grp_analysis)
        self.txt_analysis = QTextEdit(self)
        self.txt_analysis.setReadOnly(True)
        self.txt_analysis.setPlaceholderText("Analysis results will be displayed here...")
        self.txt_analysis.setStyleSheet("""
            QTextEdit {
                background-color: #1a1a1a;
                color: #e0e0e0;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 13px;
                border: 1px solid #333333;
                border-radius: 4px;
            }
        """)
        analysis_layout.addWidget(self.txt_analysis)
        
        # 2. System Logs Group
        grp_logs = QGroupBox("System Logs", self)
        logs_layout = QVBoxLayout(grp_logs)
        self.txt_logs = QTextEdit(self)
        self.txt_logs.setReadOnly(True)
        self.txt_logs.setStyleSheet("""
            QTextEdit {
                background-color: #1a1a1a;
                color: #00ff00;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 11px;
                border: 1px solid #333333;
                border-radius: 4px;
            }
        """)
        logs_layout.addWidget(self.txt_logs)
        
        # Add to main panel layout
        self.layout.addWidget(grp_analysis, stretch=3)
        self.layout.addWidget(grp_logs, stretch=1)
        
        # 3. Clear History Button
        self.btn_clear_history = QPushButton("Clear History", self)
        self.btn_clear_history.setStyleSheet("""
            QPushButton {
                background-color: #333333;
                color: #ffffff;
                font-weight: bold;
                padding: 6px;
                border-radius: 4px;
                font-size: 11px;
                border: 1px solid #444444;
            }
            QPushButton:hover {
                background-color: #444444;
            }
            QPushButton:pressed {
                background-color: #222222;
            }
        """)
        self.btn_clear_history.clicked.connect(self.clear_history)
        self.layout.addWidget(self.btn_clear_history)
        
        # Set fixed panel width
        self.setFixedWidth(320)

    @Slot(str)
    def append_log(self, message: str):
        """Append log message to the log browser."""
        self.txt_logs.append(message)
        # Auto scroll to bottom
        scrollbar = self.txt_logs.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    @Slot(str, str)
    def append_entry(self, source: str, text: str):
        """Appends a new formatted analysis entry to the scrollable history with limit check."""
        content = self.txt_analysis.toPlainText().strip()
        
        # Enforce history limit of 500 entries
        if content:
            entries = content.split("\n\n---\n\n")
            if len(entries) >= 500:
                entries = entries[1:]
                self.txt_analysis.setPlainText("\n\n---\n\n".join(entries))
                
        timestamp = time.strftime("%H:%M:%S")
        entry_header = f"[{timestamp}] [{source}]"
        
        new_entry = f"{entry_header}\n{text}"
        
        if self.txt_analysis.toPlainText().strip():
            self.txt_analysis.append("\n\n---\n\n" + new_entry)
        else:
            self.txt_analysis.setText(new_entry)
            
        # Auto-scroll to bottom
        scrollbar = self.txt_analysis.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    @Slot(str)
    def set_response(self, text: str):
        """Sets the direct analysis response."""
        self.txt_analysis.setPlainText(text)

    @Slot()
    def clear_history(self):
        """Clears the analysis output panel."""
        self.txt_analysis.clear()
        self.append_log("Analysis history cleared.")
