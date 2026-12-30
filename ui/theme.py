"""
Theme System — dark and light palettes and the stylesheet built from them.

Usage::

    from ui.theme import apply_theme, Theme

    apply_theme(app, Theme.DARK)
    colors()["accent"]                 # palette of the theme in use
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Dict

from PySide6.QtGui import QFont, QFontDatabase


class Theme(Enum):
    DARK = "dark"
    LIGHT = "light"
    SYSTEM = "system"


def _resolve_system_theme() -> Theme:
    """Detect OS preference and return DARK or LIGHT."""
    try:
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is not None:
            hints = app.styleHints()
            if hasattr(hints, "colorScheme"):
                scheme = hints.colorScheme()
                # Qt6.5+: Qt.ColorScheme.Dark / Light
                from PySide6.QtCore import Qt as _Qt
                if hasattr(_Qt, "ColorScheme"):
                    if scheme == _Qt.ColorScheme.Dark:
                        return Theme.DARK
                    return Theme.LIGHT
    except Exception:
        pass
    # Fallback: check Windows registry
    try:
        import winreg
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        )
        val, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        winreg.CloseKey(key)
        return Theme.LIGHT if val == 1 else Theme.DARK
    except Exception:
        pass
    return Theme.DARK  # safe default


def resolve_theme(theme: Theme) -> Theme:
    """If *theme* is SYSTEM, resolve to DARK or LIGHT; otherwise pass through."""
    if theme is Theme.SYSTEM:
        return _resolve_system_theme()
    return theme


# ---- Color palette --------------------------------------------------------

PALETTE: Dict[Theme, Dict[str, str]] = {
    Theme.DARK: {
        "chevron":       (Path(__file__).parent / "assets" / "chevron-dark.svg").as_posix(),
        "check":         (Path(__file__).parent / "assets" / "check.svg").as_posix(),
        # Backgrounds
        "bg_base":       "#0f172a",    # main window
        "bg_surface":    "#17213a",    # cards, panels
        "bg_surface_2":  "#1f2b4a",    # elevated surfaces (tabs, inputs)
        "bg_overlay":    "#27365c",    # hover / overlay
        "bg_input":      "#1b2743",    # combo box, scroll area
        # Borders
        "border":        "#31456f",
        "border_light":  "#446096",
        # Text
        "text":          "#e2e8f0",
        "text_dim":      "#b7c3de",
        "text_muted":    "#8ea2c7",
        # Accent
        "accent":        "#7c5cff",    # vivid violet accent
        "accent_hover":  "#9277ff",
        "accent_pressed":"#6949f2",
        # Status colors
        "green":         "#34d399",
        "yellow":        "#fbbf24",
        "red":           "#fb7185",
        "orange":        "#fb923c",
        "purple":        "#a78bfa",
        # Tab
        "tab_active":    "#7c5cff",
        "tab_inactive":  "#24365d",
        # Card accents (left border)
        "card_cpu":      "#60a5fa",
        "card_ram":      "#34d399",
        "card_disk":     "#a78bfa",
        "card_gpu":      "#fb923c",
        # Charts
        "chart_bg":      "#0f172a",
        "chart_grid":    "#31456f",
        # Scrollbar
        "scrollbar":     "#31456f",
        "scrollbar_hover": "#446096",
        # Incident banner
        "incident_bg":   "#2f2a1b",
        "incident_text": "#fde68a",
        # Selection
        "selection_bg":  "#334a78",
        "selection_text": "#ecf1ff",
    },
    Theme.LIGHT: {
        "chevron":       (Path(__file__).parent / "assets" / "chevron-light.svg").as_posix(),
        "check":         (Path(__file__).parent / "assets" / "check.svg").as_posix(),
        # Backgrounds
        "bg_base":       "#f8fafc",
        "bg_surface":    "#ffffff",
        "bg_surface_2":  "#f1f5f9",
        "bg_overlay":    "#e2e8f0",
        "bg_input":      "#f1f5f9",
        # Borders
        "border":        "#cbd5e1",
        "border_light":  "#94a3b8",
        # Text
        "text":          "#1e293b",
        "text_dim":      "#475569",
        "text_muted":    "#64748b",
        # Accent
        "accent":        "#6d4cdc",
        "accent_hover":  "#7c5cff",
        "accent_pressed":"#5a3bc7",
        # Status colors
        "green":         "#059669",
        "yellow":        "#d97706",
        "red":           "#e11d48",
        "orange":        "#ea580c",
        "purple":        "#7c3aed",
        # Tab
        "tab_active":    "#6d4cdc",
        "tab_inactive":  "#e2e8f0",
        # Card accents (left border)
        "card_cpu":      "#3b82f6",
        "card_ram":      "#059669",
        "card_disk":     "#7c3aed",
        "card_gpu":      "#ea580c",
        # Charts
        "chart_bg":      "#ffffff",
        "chart_grid":    "#e2e8f0",
        # Scrollbar
        "scrollbar":     "#cbd5e1",
        "scrollbar_hover": "#94a3b8",
        # Incident banner
        "incident_bg":   "#fef3c7",
        "incident_text": "#92400e",
        # Selection
        "selection_bg":  "#ddd6fe",
        "selection_text": "#1e293b",
    },
}


def _build_qss(p: Dict[str, str]) -> str:
    """Build a complete QSS stylesheet from a palette dict."""
    return f"""
/* ================================================================
   Global
   ================================================================ */
QMainWindow {{
    background-color: {p['bg_base']};
    color: {p['text']};
}}

QWidget {{
    color: {p['text']};
    font-family: "Inter", "Segoe UI Variable Text", "Segoe UI", sans-serif;
    font-size: 11pt;
}}

QToolTip {{
    background-color: {p['bg_surface_2']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 10pt;
}}

/* ================================================================
   Tab Widget
   ================================================================ */
QTabWidget::pane {{
    border: none;
    background-color: {p['bg_base']};
}}

QTabBar {{
    background: transparent;
}}

QTabBar::tab {{
    background: {p['tab_inactive']};
    color: {p['text_dim']};
    border: none;
    padding: 10px 22px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-weight: 500;
    font-size: 11pt;
    min-width: 100px;
}}

QTabBar::tab:selected {{
    background: {p['bg_surface']};
    color: {p['accent']};
    font-weight: 600;
    border-bottom: 2px solid {p['accent']};
}}

QTabBar::tab:hover:!selected {{
    background: {p['bg_overlay']};
    color: {p['text']};
}}

/* ================================================================
   Buttons
   ================================================================ */
QPushButton {{
    background-color: {p['accent']};
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 9px 18px;
    font-weight: 600;
    font-size: 10pt;
}}

QPushButton:hover {{
    background-color: {p['accent_hover']};
}}

QPushButton:pressed {{
    background-color: {p['accent_pressed']};
}}

QPushButton:disabled {{
    background-color: {p['bg_overlay']};
    color: {p['text_muted']};
}}

QPushButton[class="secondary"] {{
    background-color: {p['bg_surface_2']};
    color: {p['text']};
    border: 1px solid {p['border']};
}}

QPushButton[class="secondary"]:hover {{
    background-color: {p['bg_overlay']};
}}

/* ================================================================
   Frames / Cards
   ================================================================ */
QFrame[class="card"] {{
    background-color: {p['bg_surface']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    padding: 8px;
}}

QFrame[class="summary-card"] {{
    background-color: {p['bg_surface']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    padding: 12px;
}}

/* ================================================================
   Labels  
   ================================================================ */
QLabel {{
    color: {p['text']};
    background: transparent;
    border: none;
}}

QLabel[class="title"] {{
    color: {p['text_muted']};
    font-size: 10pt;
}}

QLabel[class="value"] {{
    font-size: 22pt;
    font-weight: bold;
}}

QLabel[class="subtitle"] {{
    color: {p['text_muted']};
    font-size: 9pt;
}}

QLabel[class="section-header"] {{
    font-weight: bold;
    font-size: 11pt;
    color: {p['text']};
}}

QLabel[class="description"] {{
    color: {p['text']};
    padding: 6px;
    background: {p['bg_surface_2']};
    border-radius: 4px;
}}

QLabel[class="incident-banner"] {{
    padding: 8px 12px;
    background: {p['incident_bg']};
    color: {p['incident_text']};
    border-radius: 6px;
    font-size: 10pt;
}}

QLabel[class="status-reason"] {{
    color: {p['text_dim']};
}}

/* ================================================================
   List Widget 
   ================================================================ */
QListWidget {{
    background-color: {p['bg_surface']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 4px;
    outline: none;
}}

QListWidget::item {{
    padding: 8px 10px;
    border-radius: 4px;
    margin: 1px 2px;
}}

QListWidget::item:selected {{
    background-color: {p['selection_bg']};
    color: {p['selection_text']};
}}

QListWidget::item:hover:!selected {{
    background-color: {p['bg_overlay']};
}}

/* ================================================================
   Combo Box
   ================================================================ */
QComboBox {{
    background-color: {p['bg_input']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 5px 12px;
    min-width: 100px;
    font-size: 10pt;
}}

QComboBox::drop-down {{
    border: none;
    width: 24px;
}}

QComboBox::down-arrow {{
    image: url("{p['chevron']}");
    width: 12px;
    height: 12px;
    margin-right: 8px;
}}

QComboBox QAbstractItemView {{
    background-color: {p['bg_surface']};
    color: {p['text']};
    border: 1px solid {p['border']};
    selection-background-color: {p['selection_bg']};
    selection-color: {p['selection_text']};
    border-radius: 4px;
    padding: 4px;
}}

/* ================================================================
   Scroll Area / Scrollbars
   ================================================================ */
QScrollArea, QScrollArea > QWidget, QWidget[class="page"] {{
    background-color: {p['bg_base']};
    border: none;
}}

QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: {p['scrollbar']};
    min-height: 30px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical:hover {{
    background: {p['scrollbar_hover']};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0;
}}

QScrollBar::handle:horizontal {{
    background: {p['scrollbar']};
    min-width: 30px;
    border-radius: 5px;
}}

QScrollBar::handle:horizontal:hover {{
    background: {p['scrollbar_hover']};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

/* ================================================================
   Splitter
   ================================================================ */
QSplitter::handle {{
    background-color: {p['border']};
    width: 2px;
    margin: 4px 2px;
    border-radius: 1px;
}}

QSplitter::handle:hover {{
    background-color: {p['accent']};
}}

/* ================================================================
   Status Bar
   ================================================================ */
QStatusBar {{
    background-color: {p['bg_surface']};
    color: {p['text_dim']};
    border-top: 1px solid {p['border']};
    font-size: 9pt;
    padding: 2px 8px;
}}

QStatusBar QLabel {{
    color: {p['text_dim']};
    font-size: 9pt;
}}

/* ================================================================
   Message Box
   ================================================================ */
QMessageBox, QDialog {{
    background-color: {p['bg_surface']};
    color: {p['text']};
}}

QMessageBox QLabel {{
    color: {p['text']};
}}

QMessageBox QPushButton {{
    min-width: 80px;
}}

/* ================================================================
   Menu (system tray)
   ================================================================ */
QMenu {{
    background-color: {p['bg_surface']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 24px;
    border-radius: 4px;
}}

QMenu::item:selected {{
    background-color: {p['selection_bg']};
}}

QMenu::separator {{
    height: 1px;
    background: {p['border']};
    margin: 4px 8px;
}}

/* ================================================================
   Tool Button (gear menu)
   ================================================================ */
QToolButton {{
    background-color: {p['bg_surface_2']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 4px;
    font-size: 14pt;
}}

QToolButton:hover {{
    background-color: {p['bg_overlay']};
    border-color: {p['accent']};
}}

QToolButton::menu-indicator {{
    image: none;
    width: 0;
}}

/* ================================================================
   Tables
   ================================================================ */
QTableWidget {{
    background: transparent;
    border: none;
    font-size: 10pt;
    selection-background-color: {p['selection_bg']};
    selection-color: {p['selection_text']};
}}

QHeaderView, QHeaderView::section {{
    background: transparent;
    color: {p['text_muted']};
    border: none;
    font-size: 9pt;
    padding: 4px 6px;
}}

QHeaderView::section {{
    border-bottom: 1px solid {p['border']};
}}

QStatusBar::item {{
    border: none;
}}

QCheckBox {{
    background: transparent;
    font-size: 10pt;
    spacing: 6px;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {p['border_light']};
    border-radius: 4px;
    background: {p['bg_input']};
}}

QCheckBox::indicator:checked {{
    background: {p['accent']};
    border-color: {p['accent']};
    image: url("{p['check']}");
}}

/* ================================================================
   Progress Bar (used in delegate)
   ================================================================ */
QProgressBar {{
    background-color: {p['bg_surface_2']};
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
    font-size: 0px;
}}

QProgressBar::chunk {{
    background-color: {p['accent']};
    border-radius: 3px;
}}

/* ================================================================
   Recommendations / Action Cards
   ================================================================ */
QFrame[class="rec-card"] {{
    background-color: {p['bg_surface']};
    border: 1px solid {p['border']};
    border-left: 3px solid {p['accent']};
    border-radius: 10px;
    padding: 10px 14px;
}}

QFrame[class="legend-frame"] {{
    background-color: {p['bg_surface']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 6px 12px;
}}

QPushButton[class="action-sm"] {{
    background-color: {p['bg_surface_2']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 9.5pt;
    font-weight: 500;
}}

QPushButton[class="action-sm"]:hover {{
    background-color: {p['bg_overlay']};
    border-color: {p['accent']};
}}

QPushButton[class="action-sm-accent"] {{
    background-color: {p['accent']};
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 9.5pt;
    font-weight: 600;
}}

QPushButton[class="action-sm-accent"]:hover {{
    background-color: {p['accent_hover']};
}}

QPushButton[class="action-destructive"] {{
    background-color: transparent;
    color: {p['red']};
    border: 1px solid {p['red']};
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 9.5pt;
    font-weight: 500;
}}

QPushButton[class="action-destructive"]:hover {{
    background-color: {p['red']};
    color: #ffffff;
}}
"""


# Pre-built stylesheets
_STYLESHEETS: Dict[Theme, str] = {
    theme: _build_qss(palette) for theme, palette in PALETTE.items()
}

_current: Theme = Theme.DARK


def current_theme() -> Theme:
    """The theme chosen by the user (may be ``SYSTEM``)."""
    return _current


def colors() -> Dict[str, str]:
    """Palette of the theme in use."""
    return PALETTE[resolve_theme(_current)]


def severity_color(severity: str) -> str:
    """Colour for an anomaly severity label."""
    key = {"High": "red", "Medium": "orange", "Low": "yellow"}.get(severity, "text_muted")
    return colors()[key]


def apply_theme(app, theme: Theme) -> None:
    """Make *theme* current and apply it to the QApplication."""
    global _current
    _current = theme
    available = set(QFontDatabase.families())
    family = next((name for name in ("Inter", "Segoe UI Variable Text", "Segoe UI",
                                     "Roboto", "Noto Sans") if name in available), None)
    if family:
        app.setFont(QFont(family, 10))
    app.setStyleSheet(_STYLESHEETS[resolve_theme(theme)])
