"""Dark theme constants and global stylesheet for the SENTINEL dashboard."""

from __future__ import annotations

# Colour palette
BG_PRIMARY = "#0d1117"
BG_SECONDARY = "#161b22"
BG_TERTIARY = "#1c2128"
BG_CARD = "#21262d"
BORDER = "#30363d"
TEXT_PRIMARY = "#e6edf3"
TEXT_SECONDARY = "#8b949e"
TEXT_MUTED = "#6e7681"

ACCENT_RED = "#f85149"
ACCENT_AMBER = "#d29922"
ACCENT_GREEN = "#3fb950"
ACCENT_PURPLE = "#a371f7"
ACCENT_YELLOW = "#e3b341"

FONT_FAMILY = "Segoe UI, Roboto, Inter, Arial, sans-serif"

GLOBAL_STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {BG_PRIMARY};
    color: {TEXT_PRIMARY};
    font-family: {FONT_FAMILY};
    font-size: 13px;
}}
QSplitter::handle {{
    background-color: {BORDER};
    width: 2px;
}}
QScrollArea {{
    border: none;
    background-color: {BG_SECONDARY};
}}
QScrollBar:vertical {{
    background: {BG_TERTIARY};
    width: 8px;
    border: none;
}}
QScrollBar::handle:vertical {{
    background: {BORDER};
    border-radius: 4px;
    min-height: 24px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QPushButton {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 14px;
}}
QPushButton:hover {{
    background-color: {BG_TERTIARY};
    border-color: {TEXT_MUTED};
}}
QPushButton:pressed {{
    background-color: {BG_SECONDARY};
}}
QPushButton#primaryBtn {{
    background-color: {ACCENT_GREEN};
    color: #0d1117;
    border: none;
    font-weight: 600;
}}
QPushButton#dangerBtn {{
    background-color: {ACCENT_RED};
    color: white;
    border: none;
    font-weight: 600;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {BG_TERTIARY};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 10px;
}}
QComboBox::drop-down {{
    border: none;
}}
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 8px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: {TEXT_SECONDARY};
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {BORDER};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: {ACCENT_PURPLE};
}}
QStatusBar {{
    background-color: {BG_SECONDARY};
    color: {TEXT_SECONDARY};
    border-top: 1px solid {BORDER};
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    background: {BG_SECONDARY};
}}
QTabBar::tab {{
    background: {BG_TERTIARY};
    color: {TEXT_SECONDARY};
    padding: 8px 16px;
    border: 1px solid {BORDER};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}}
QTabBar::tab:selected {{
    background: {BG_SECONDARY};
    color: {TEXT_PRIMARY};
}}
QTableWidget {{
    background-color: {BG_SECONDARY};
    gridline-color: {BORDER};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}
QHeaderView::section {{
    background-color: {BG_TERTIARY};
    color: {TEXT_SECONDARY};
    border: none;
    padding: 6px;
}}
"""
