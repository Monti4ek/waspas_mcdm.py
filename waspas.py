import os
import sys

os.environ["QT_API"] = "pyqt6"

import numpy as np
import matplotlib

matplotlib.use("QtAgg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QPushButton, QLineEdit, QDoubleSpinBox,
    QComboBox, QTableWidget, QTableWidgetItem, QTabWidget,
    QSplitter, QScrollArea, QFrame, QHeaderView, QMessageBox,
    QGroupBox, QSlider,
)
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QColor

DARK = {
    "bg": "#0d1117",
    "surface": "#161b27",
    "s2": "#1e2436",
    "border": "#252d42",
    "accent": "#4f8ef7",
    "violet": "#7c6af7",
    "green": "#34c98a",
    "yellow": "#f7c34f",
    "red": "#f75f5f",
    "muted": "#6b7592",
    "text": "#e2e8f5",
}

SERIES_COLORS = ["#4f8ef7", "#7c6af7", "#34c98a", "#f7c34f",
                 "#f75f5f", "#f7934f", "#4fc4f7"]

STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {DARK['bg']};
    color: {DARK['text']};
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}}
QGroupBox {{
    background-color: {DARK['surface']};
    border: 1px solid {DARK['border']};
    border-radius: 8px;
    margin-top: 8px;
    padding: 12px 10px 10px 10px;
    font-size: 11px;
    font-weight: 600;
    color: {DARK['muted']};
    text-transform: uppercase;
    letter-spacing: 1px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}
QLineEdit, QDoubleSpinBox, QComboBox {{
    background-color: {DARK['bg']};
    border: 1px solid {DARK['border']};
    border-radius: 5px;
    color: {DARK['text']};
    padding: 5px 8px;
    font-size: 13px;
}}
QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {DARK['accent']};
}}
QComboBox QAbstractItemView {{
    background-color: {DARK['surface']};
    border: 1px solid {DARK['border']};
    color: {DARK['text']};
    selection-background-color: {DARK['accent']};
}}
QComboBox::drop-down {{ border: none; }}
QComboBox::down-arrow {{ width: 12px; }}
QPushButton {{
    background-color: {DARK['s2']};
    border: 1px solid {DARK['border']};
    border-radius: 6px;
    color: {DARK['text']};
    padding: 7px 16px;
    font-size: 13px;
    font-weight: 500;
}}
QPushButton:hover {{ background-color: {DARK['border']}; }}
QPushButton:pressed {{ background-color: {DARK['accent']}22; }}
QPushButton#btn_primary {{
    background-color: {DARK['accent']};
    border: none;
    color: white;
    font-size: 14px;
    padding: 10px;
    font-weight: 600;
}}
QPushButton#btn_primary:hover {{ background-color: #3a7de0; }}
QPushButton#btn_danger {{
    background-color: transparent;
    border: 1px solid {DARK['red']};
    color: {DARK['red']};
    padding: 4px 10px;
    font-size: 12px;
}}
QPushButton#btn_danger:hover {{ background-color: {DARK['red']}22; }}
QPushButton#btn_add {{
    background-color: transparent;
    border: 1px dashed {DARK['accent']};
    color: {DARK['accent']};
    font-size: 12px;
    padding: 6px;
}}
QPushButton#btn_add:hover {{ background-color: {DARK['accent']}15; }}
QTabWidget::pane {{
    border: 1px solid {DARK['border']};
    background-color: {DARK['surface']};
    border-radius: 8px;
}}
QTabBar::tab {{
    background-color: transparent;
    color: {DARK['muted']};
    padding: 8px 20px;
    border: none;
    font-size: 13px;
}}
QTabBar::tab:selected {{
    color: {DARK['text']};
    background-color: {DARK['s2']};
    border-radius: 6px;
}}
QTableWidget {{
    background-color: {DARK['surface']};
    border: none;
    gridline-color: {DARK['border']};
    color: {DARK['text']};
    font-size: 13px;
}}
QTableWidget::item {{ padding: 6px 10px; }}
QTableWidget::item:selected {{
    background-color: {DARK['accent']}33;
    color: {DARK['text']};
}}
QHeaderView::section {{
    background-color: {DARK['s2']};
    color: {DARK['muted']};
    border: none;
    border-bottom: 1px solid {DARK['border']};
    padding: 7px 10px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {DARK['border']};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {DARK['accent']};
    width: 14px; height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::sub-page:horizontal {{ background: {DARK['accent']}; border-radius: 2px; }}
QScrollBar:vertical {{
    background: transparent; width: 6px;
}}
QScrollBar::handle:vertical {{
    background: {DARK['border']}; border-radius: 3px; min-height: 20px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollArea {{ border: none; }}
QSplitter::handle {{ background: {DARK['border']}; width: 1px; }}
QLabel#section_label {{
    color: {DARK['muted']};
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}}
QLabel#lam_value {{
    color: {DARK['accent']};
    font-size: 20px;
    font-weight: 700;
    font-family: "Consolas", "JetBrains Mono", monospace;
}}
QFrame#card {{
    background-color: {DARK['surface']};
    border: 1px solid {DARK['border']};
    border-radius: 8px;
}}
"""

PRESETS = {
    "🛴 Самокати": {
        "alts": ["Самокат A", "Самокат B", "Самокат C", "Самокат D", "Самокат E"],
        "crits": [
            ("Ціна (грн)", False, 0.25),
            ("Запас ходу (км)", True, 0.20),
            ("Швидкість км/год", True, 0.10),
            ("Вага (кг)", False, 0.10),
            ("Батарея (Вт·год)", True, 0.15),
            ("Гарантія (міс)", True, 0.10),
            ("Вантаж (кг)", True, 0.10),
        ],
        "matrix": [
            [15000, 35, 25, 17, 374, 12, 100],
            [18000, 45, 30, 19, 470, 24, 120],
            [12000, 25, 20, 14, 280, 6, 90],
            [21000, 55, 35, 22, 522, 36, 130],
            [16500, 40, 28, 16, 400, 12, 110],
        ],
    },
    "📱 Смартфони": {
        "alts": ["iPhone 15", "Samsung S24", "Pixel 8", "Xiaomi 14", "OnePlus 12"],
        "crits": [
            ("Ціна (USD)", False, 0.30),
            ("Камера (бали)", True, 0.25),
            ("Батарея (мАг)", True, 0.20),
            ("Дисплей (бали)", True, 0.15),
            ("Вага (г)", False, 0.10),
        ],
        "matrix": [
            [999, 88, 3279, 90, 171],
            [899, 90, 4000, 88, 167],
            [699, 87, 4575, 85, 187],
            [749, 84, 4610, 82, 193],
            [799, 85, 5400, 83, 218],
        ],
    },
    "🚗 Автомобілі": {
        "alts": ["BMW E39", "Audi A6 C5", "Mercedes W210", "Volvo V70", "Toyota Avensis"],
        "crits": [
            ("Ціна (USD)", False, 0.25),
            ("Надійність (бали)", True, 0.30),
            ("Витрати л/100км", False, 0.20),
            ("Комфорт (бали)", True, 0.15),
            ("Запчастини (бали)", False, 0.10),
        ],
        "matrix": [
            [5500, 7, 9.5, 9, 6],
            [5000, 7, 9.0, 8, 7],
            [4800, 6, 9.8, 9, 6],
            [5200, 9, 8.5, 7, 5],
            [4500, 9, 7.8, 7, 4],
        ],
    },
}


class WASPAS:
    def __init__(self, alts, crits, benefit, weights, matrix, lam=0.5):
        self.alts = list(alts)
        self.crits = list(crits)
        self.benefit = list(benefit)
        self.matrix = np.array(matrix, dtype=float)
        self.lam = float(lam)

        w = np.array(weights, dtype=float)
        self.weights = w / w.sum()

        self.norm = self._normalize()
        self.q1, self.q2, self.q = self._compute(self.lam)

    def _normalize(self):
        norm = np.zeros_like(self.matrix)
        for j in range(self.matrix.shape[1]):
            col = self.matrix[:, j]
            norm[:, j] = col / col.max() if self.benefit[j] else col.min() / col
        return norm

    def _compute(self, lam):
        q1 = (self.norm * self.weights).sum(axis=1)
        q2 = np.prod(self.norm ** self.weights, axis=1)
        return q1, q2, lam * q1 + (1 - lam) * q2

    def sensitivity(self, lam_values):
        q1 = (self.norm * self.weights).sum(axis=1)
        q2 = np.prod(self.norm ** self.weights, axis=1)
        return np.array([lam * q1 + (1 - lam) * q2 for lam in lam_values])

    def ranking(self):
        return np.argsort(-self.q)


class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4):
        fig = Figure(figsize=(width, height), facecolor=DARK["surface"])
        self.ax = fig.add_subplot(111)
        self._style_ax(self.ax)
        super().__init__(fig)
        self.setParent(parent)
        self.figure = fig

    @staticmethod
    def _style_ax(ax):
        ax.set_facecolor(DARK["surface"])
        ax.tick_params(colors=DARK["muted"], labelsize=10)
        ax.xaxis.label.set_color(DARK["muted"])
        ax.yaxis.label.set_color(DARK["muted"])
        ax.title.set_color(DARK["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(DARK["border"])
        ax.grid(color=DARK["border"], linestyle="--", alpha=0.5)


class InputPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock_updates = True
        self._build_ui()
        self._lock_updates = False

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(14)

        preset_box = QGroupBox("Пресети")
        pb_layout = QHBoxLayout(preset_box)
        pb_layout.setSpacing(6)
        for name in PRESETS:
            btn = QPushButton(name)
            btn.clicked.connect(lambda _, n=name: self.load_preset(n))
            pb_layout.addWidget(btn)
        layout.addWidget(preset_box)

        alt_box = QGroupBox("Альтернативи")
        self._alt_layout = QVBoxLayout(alt_box)
        self._alt_layout.setSpacing(5)
        self._alt_rows = []

        add_alt_btn = QPushButton("+ Додати альтернативу")
        add_alt_btn.setObjectName("btn_add")
        add_alt_btn.clicked.connect(self.add_alt)
        self._alt_layout.addWidget(add_alt_btn)
        layout.addWidget(alt_box)

        crit_box = QGroupBox("Критерії  ·  тип  ·  вага")
        self._crit_layout = QVBoxLayout(crit_box)
        self._crit_layout.setSpacing(5)
        self._crit_rows = []

        add_crit_btn = QPushButton("+ Додати критерій")
        add_crit_btn.setObjectName("btn_add")
        add_crit_btn.clicked.connect(self.add_crit)
        self._crit_layout.addWidget(add_crit_btn)
        layout.addWidget(crit_box)

        lam_box = QGroupBox("Параметр λ")
        lam_v = QVBoxLayout(lam_box)
        lam_h = QHBoxLayout()
        lam_l = QLabel("WSM");
        lam_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lam_l.setStyleSheet(f"color:{DARK['muted']};font-size:11px;")
        lam_r = QLabel("WPM");
        lam_r.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lam_r.setStyleSheet(f"color:{DARK['muted']};font-size:11px;")
        self._lam_slider = QSlider(Qt.Orientation.Horizontal)
        self._lam_slider.setRange(0, 100);
        self._lam_slider.setValue(50)
        self._lam_slider.valueChanged.connect(self._on_lam)
        lam_h.addWidget(lam_l);
        lam_h.addWidget(self._lam_slider);
        lam_h.addWidget(lam_r)
        self._lam_label = QLabel("0.50");
        self._lam_label.setObjectName("lam_value")
        self._lam_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint = QLabel("λ=0 → чистий WPM   ·   λ=1 → чистий WSM")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet(f"color:{DARK['muted']};font-size:11px;")
        lam_v.addLayout(lam_h);
        lam_v.addWidget(self._lam_label);
        lam_v.addWidget(hint)
        layout.addWidget(lam_box)

        self._calc_btn = QPushButton("▶  Розрахувати")
        self._calc_btn.setObjectName("btn_primary")
        layout.addWidget(self._calc_btn)
        layout.addStretch()

        self.load_preset("🛴 Самокати")

    def _on_lam(self, v):
        self._lam_label.setText(f"{v / 100:.2f}")

    @property
    def lam(self):
        return self._lam_slider.value() / 100

    def _clear_alts(self):
        for row_w in self._alt_rows:
            row_w.setParent(None)
        self._alt_rows.clear()

    def add_alt(self, name=""):
        row_w = QWidget()
        row_h = QHBoxLayout(row_w);
        row_h.setContentsMargins(0, 0, 0, 0);
        row_h.setSpacing(5)
        edit = QLineEdit(name or f"Альтернатива {len(self._alt_rows) + 1}")
        edit.textChanged.connect(self._on_structure_changed)
        rm_btn = QPushButton("✕");
        rm_btn.setObjectName("btn_danger");
        rm_btn.setFixedWidth(32)
        rm_btn.clicked.connect(lambda: self._remove_alt(row_w))
        row_h.addWidget(edit);
        row_h.addWidget(rm_btn)
        self._alt_layout.insertWidget(self._alt_layout.count() - 1, row_w)
        self._alt_rows.append(row_w)
        self._on_structure_changed()

    def _remove_alt(self, row_w):
        if len(self._alt_rows) <= 2:
            return
        self._alt_rows.remove(row_w)
        row_w.setParent(None)
        self._on_structure_changed()

    def get_alts(self):
        return [r.findChild(QLineEdit).text() for r in self._alt_rows]

    def _clear_crits(self):
        for row_w in self._crit_rows:
            row_w.setParent(None)
        self._crit_rows.clear()

    def add_crit(self, name="", benefit=True, weight=0.10):
        row_w = QWidget()
        row_h = QHBoxLayout(row_w);
        row_h.setContentsMargins(0, 0, 0, 0);
        row_h.setSpacing(5)
        edit = QLineEdit(name or f"Критерій {len(self._crit_rows) + 1}")
        edit.setMinimumWidth(120)
        edit.textChanged.connect(self._on_structure_changed)
        cmb = QComboBox();
        cmb.addItems(["▲ вигода", "▼ витрати"])
        if not benefit:
            cmb.setCurrentIndex(1)
        cmb.setFixedWidth(100)
        spin = QDoubleSpinBox();
        spin.setRange(0, 1);
        spin.setSingleStep(0.05)
        spin.setDecimals(2);
        spin.setValue(weight);
        spin.setFixedWidth(68)
        rm_btn = QPushButton("✕");
        rm_btn.setObjectName("btn_danger");
        rm_btn.setFixedWidth(32)
        rm_btn.clicked.connect(lambda: self._remove_crit(row_w))
        row_h.addWidget(edit);
        row_h.addWidget(cmb)
        row_h.addWidget(spin);
        row_h.addWidget(rm_btn)
        self._crit_layout.insertWidget(self._crit_layout.count() - 1, row_w)
        self._crit_rows.append(row_w)
        self._on_structure_changed()

    def _remove_crit(self, row_w):
        if len(self._crit_rows) <= 1:
            return
        self._crit_rows.remove(row_w)
        row_w.setParent(None)
        self._on_structure_changed()

    def get_crits(self):
        result = []
        for r in self._crit_rows:
            ed = r.findChild(QLineEdit)
            cmb = r.findChild(QComboBox)
            sp = r.findChild(QDoubleSpinBox)
            result.append((ed.text(), cmb.currentIndex() == 0, sp.value()))
        return result

    def _on_structure_changed(self):
        if self._lock_updates:
            return
        mw = self.window()
        if isinstance(mw, MainWindow) and hasattr(mw, 'refresh_matrix'):
            mw.refresh_matrix()

    def load_preset(self, name):
        was_locked = self._lock_updates
        self._lock_updates = True

        p = PRESETS[name]
        self._clear_alts()
        for a in p["alts"]:
            self.add_alt(a)
        self._clear_crits()
        for n, b, w in p["crits"]:
            self.add_crit(n, b, w)

        self._preset_matrix = [row[:] for row in p["matrix"]]

        self._lock_updates = was_locked
        if not self._lock_updates:
            mw = self.window()
            if isinstance(mw, MainWindow):
                mw.refresh_matrix_from_preset(self._preset_matrix)

    def get_preset_matrix(self):
        return getattr(self, "_preset_matrix", None)


class MatrixInputWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel("Матриця рішень");
        lbl.setObjectName("section_label")
        layout.addWidget(lbl)
        self.table = QTableWidget()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)

    def rebuild(self, alts, crits_data):
        n, m = len(alts), len(crits_data)
        prev = self._dump()
        self.table.setRowCount(n)
        self.table.setColumnCount(m)
        self.table.setVerticalHeaderLabels(alts)
        self.table.setHorizontalHeaderLabels([c[0] for c in crits_data])
        for i in range(n):
            for j in range(m):
                val = prev.get((i, j), 0.0)
                item = QTableWidgetItem(f"{val:g}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, item)

    def load_values(self, matrix):
        for i, row in enumerate(matrix):
            for j, v in enumerate(row):
                if i < self.table.rowCount() and j < self.table.columnCount():
                    item = self.table.item(i, j)
                    if item:
                        item.setText(f"{v:g}")

    def _dump(self):
        d = {}
        for i in range(self.table.rowCount()):
            for j in range(self.table.columnCount()):
                it = self.table.item(i, j)
                try:
                    d[(i, j)] = float(it.text()) if it and it.text() else 0.0
                except ValueError:
                    d[(i, j)] = 0.0
        return d

    def get_matrix(self):
        rows = []
        for i in range(self.table.rowCount()):
            row = []
            for j in range(self.table.columnCount()):
                it = self.table.item(i, j)
                try:
                    row.append(float(it.text()) if it and it.text() else 0.0)
                except ValueError:
                    row.append(0.0)
            rows.append(row)
        return rows


class RankingTab(QWidget):
    def __init__(self):
        super().__init__()
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(16, 16, 16, 16)
        self._layout.setSpacing(8)

    def update_results(self, model: WASPAS):
        while self._layout.count():
            item = self._layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        order = model.ranking()
        max_q = model.q.max() if model.q.max() > 0 else 1.0
        medals = ["🥇", "🥈", "🥉"]

        for place, idx in enumerate(order):
            card = QFrame();
            card.setObjectName("card")
            card_l = QVBoxLayout(card)
            top_h = QHBoxLayout()

            medal_l = QLabel(medals[place] if place < 3 else str(place + 1) + ".")
            medal_l.setStyleSheet("font-size:22px;")
            medal_l.setFixedWidth(36)

            name_l = QLabel(model.alts[idx])
            name_l.setStyleSheet(f"font-size:15px;font-weight:600;color:{DARK['text']};")

            scores_h = QHBoxLayout()
            for label, val, color in [
                ("Q1", model.q1[idx], DARK["muted"]),
                ("Q2", model.q2[idx], DARK["muted"]),
                ("Q", model.q[idx], DARK["accent"]),
            ]:
                chip = QLabel(f"<span style='color:{DARK['muted']};font-size:10px'>{label} </span>"
                              f"<b style='font-family:Consolas;font-size:12px;color:{color}'>"
                              f"{val:.4f}</b>")
                chip.setStyleSheet(f"background:{DARK['s2']};border-radius:4px;padding:3px 8px;")
                chip.setTextFormat(Qt.TextFormat.RichText)
                scores_h.addWidget(chip)

            top_h.addWidget(medal_l)
            top_h.addWidget(name_l, 1)
            top_h.addLayout(scores_h)
            card_l.addLayout(top_h)

            bar_bg = QFrame();
            bar_bg.setFixedHeight(5)
            bar_bg.setStyleSheet(f"background:{DARK['border']};border-radius:2px;")
            bar_fill = QFrame(bar_bg);
            bar_fill.setFixedHeight(5)
            pct = int(model.q[idx] / max_q * 100)
            bar_fill.setFixedWidth(0)
            bar_fill.setStyleSheet(
                f"background:qlineargradient(x1:0,y1:0,x2:1,y2:0,"
                f"stop:0 {DARK['accent']},stop:1 {DARK['violet']});"
                f"border-radius:2px;")
            card_l.addWidget(bar_bg)
            self._layout.addWidget(card)

            bar_fill._pct = pct
            bar_fill._bg = bar_bg
            bar_bg._fill = bar_fill
            bar_bg.resizeEvent = lambda e, bg=bar_bg: setattr(
                bg._fill, "minimumWidth",
                int(bg.width() * bg._fill._pct / 100)
            ) or type(bg).resizeEvent(bg, e)

        self._layout.addStretch()


class ChartsTab(QWidget):
    def __init__(self):
        super().__init__()
        g = QGridLayout(self);
        g.setContentsMargins(8, 8, 8, 8);
        g.setSpacing(12)
        self.canvas_bar = MplCanvas(self, 5, 3.5)
        self.canvas_radar = MplCanvas(self, 5, 3.5)
        g.addWidget(self.canvas_bar, 0, 0)
        g.addWidget(self.canvas_radar, 0, 1)

    def update_results(self, model: WASPAS):
        self._draw_bar(model)
        self._draw_radar(model)

    def _draw_bar(self, m: WASPAS):
        ax = self.canvas_bar.ax;
        ax.cla();
        MplCanvas._style_ax(ax)
        x = np.arange(len(m.alts));
        w = 0.25
        ax.bar(x - w, m.q1, w, label="Q1 (WSM)", color=DARK["accent"] + "88")
        ax.bar(x, m.q2, w, label="Q2 (WPM)", color=DARK["violet"] + "88")
        ax.bar(x + w, m.q, w, label="Q (WASPAS)", color=DARK["green"])
        ax.set_xticks(x);
        ax.set_xticklabels(m.alts, rotation=15, ha="right", fontsize=9)
        ax.set_title(f"Порівняння Q1 / Q2 / Q  (λ={m.lam:.2f})", fontsize=11)
        ax.legend(fontsize=9, facecolor=DARK["s2"], edgecolor=DARK["border"],
                  labelcolor=DARK["muted"])
        self.canvas_bar.figure.tight_layout()
        self.canvas_bar.draw()

    def _draw_radar(self, m: WASPAS):
        self.canvas_radar.figure.clf()
        ax = self.canvas_radar.figure.add_subplot(111, polar=True)
        ax.set_facecolor(DARK["surface"])
        ax.tick_params(colors=DARK["muted"], labelsize=8)
        ax.grid(color=DARK["border"], linestyle="--", alpha=0.5)
        ax.spines["polar"].set_edgecolor(DARK["border"])

        angles = np.linspace(0, 2 * np.pi, len(m.crits), endpoint=False).tolist()
        angles += angles[:1]

        labels = [c[:12] for c in m.crits]
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, color=DARK["muted"], fontsize=8)
        ax.set_ylim(0, 1)

        for i, alt in enumerate(m.alts):
            vals = m.norm[i].tolist() + [m.norm[i][0]]
            color = SERIES_COLORS[i % len(SERIES_COLORS)]
            ax.plot(angles, vals, color=color, linewidth=1.5, label=alt)
            ax.fill(angles, vals, color=color, alpha=0.08)

        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1),
                  fontsize=8, facecolor=DARK["s2"], edgecolor=DARK["border"],
                  labelcolor=DARK["muted"])
        ax.set_title("Нормалізовані значення (радар)", color=DARK["text"],
                     fontsize=11, pad=15)
        self.canvas_radar.figure.tight_layout()
        self.canvas_radar.draw()


class NormTab(QWidget):
    def __init__(self):
        super().__init__()
        l = QVBoxLayout(self);
        l.setContentsMargins(8, 8, 8, 8)
        self.table = QTableWidget()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        l.addWidget(self.table)

    def update_results(self, model: WASPAS):
        n, m_count = len(model.alts), len(model.crits)
        self.table.setRowCount(n)
        self.table.setColumnCount(m_count + 3)
        headers = list(model.crits) + ["Q1", "Q2", "Q"]
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setVerticalHeaderLabels(model.alts)
        order = model.ranking()
        best = order[0] if len(order) > 0 else 0

        for i in range(n):
            for j in range(m_count):
                v = model.norm[i, j]
                item = QTableWidgetItem(f"{v:.3f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if v >= 0.999:
                    item.setForeground(QColor(DARK["accent"]))
                    font = item.font();
                    font.setBold(True);
                    item.setFont(font)
                elif v >= 0.8:
                    item.setForeground(QColor(DARK["green"]))
                self.table.setItem(i, j, item)

            for k, (val, col) in enumerate([(model.q1[i], None),
                                            (model.q2[i], None),
                                            (model.q[i], DARK["accent"] if i == best else None)]):
                item = QTableWidgetItem(f"{val:.4f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col:
                    item.setForeground(QColor(col))
                    font = item.font();
                    font.setBold(True);
                    item.setFont(font)
                self.table.setItem(i, m_count + k, item)


class SensTab(QWidget):
    def __init__(self):
        super().__init__()
        g = QGridLayout(self);
        g.setContentsMargins(8, 8, 8, 8);
        g.setSpacing(12)
        self.canvas = MplCanvas(self, 7, 3.5)
        self.table = QTableWidget()
        self.table.setMaximumWidth(320)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        g.addWidget(self.canvas, 0, 0)
        g.addWidget(self.table, 0, 1)

    def update_results(self, model: WASPAS):
        lams = np.arange(0, 1.01, 0.05)
        sens = model.sensitivity(lams)

        ax = self.canvas.ax;
        ax.cla();
        MplCanvas._style_ax(ax)
        for i, alt in enumerate(model.alts):
            ax.plot(lams, sens[:, i], marker="o", markersize=3,
                    color=SERIES_COLORS[i % len(SERIES_COLORS)], label=alt, linewidth=1.8)
        ax.set_xlabel("λ", fontsize=10)
        ax.set_ylabel("Q", fontsize=10)
        ax.set_title("Аналіз чутливості: Q(λ)", fontsize=11)
        ax.legend(fontsize=9, facecolor=DARK["s2"], edgecolor=DARK["border"],
                  labelcolor=DARK["muted"])
        self.canvas.figure.tight_layout();
        self.canvas.draw()

        key_lams = lams[::2]
        key_idx = np.arange(len(lams))[::2]
        self.table.setRowCount(len(key_lams))
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["λ", "Переможець", "Q"])
        for row, (lv, ki) in enumerate(zip(key_lams, key_idx)):
            best = int(np.argmax(sens[ki]))
            for col, val in enumerate([f"{lv:.2f}", model.alts[best],
                                       f"{sens[ki, best]:.4f}"]):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 2:
                    item.setForeground(QColor(DARK["accent"]))
                self.table.setItem(row, col, item)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("WASPAS — Багатокритеріальний вибір")
        self.resize(1280, 780)
        self.setStyleSheet(STYLESHEET)
        self._build_ui()

    def _build_ui(self):
        central = QWidget();
        self.setCentralWidget(central)
        main_l = QVBoxLayout(central)
        main_l.setContentsMargins(0, 0, 0, 0)
        main_l.setSpacing(0)

        header = QWidget()
        header.setStyleSheet(f"background:{DARK['bg']};border-bottom:1px solid {DARK['border']};")
        hdr_l = QHBoxLayout(header);
        hdr_l.setContentsMargins(24, 12, 24, 12)
        title = QLabel('<span style="font-family:Consolas;font-size:20px;font-weight:700;'
                       f'color:{DARK["accent"]}">WASPAS</span>')
        title.setTextFormat(Qt.TextFormat.RichText)
        subtitle = QLabel("Weighted Aggregated Sum Product Assessment")
        subtitle.setStyleSheet(f"color:{DARK['muted']};font-size:11px;margin-left:10px;")
        hdr_l.addWidget(title);
        hdr_l.addWidget(subtitle);
        hdr_l.addStretch()
        main_l.addWidget(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)

        scroll = QScrollArea();
        scroll.setWidgetResizable(True)
        self.input_panel = InputPanel(self)
        self.input_panel._calc_btn.clicked.connect(self.compute)
        scroll.setWidget(self.input_panel)
        scroll.setMinimumWidth(320);
        scroll.setMaximumWidth(420)
        splitter.addWidget(scroll)

        right_w = QWidget()
        right_l = QVBoxLayout(right_w);
        right_l.setContentsMargins(16, 14, 16, 14)
        right_l.setSpacing(16)

        self.matrix_widget = MatrixInputWidget()
        right_l.addWidget(self.matrix_widget, 1)

        self.tabs = QTabWidget()
        self.tab_rank = RankingTab()
        self.tab_chart = ChartsTab()
        self.tab_norm = NormTab()
        self.tab_sens = SensTab()
        self.tabs.addTab(self.tab_rank, "Рейтинг")
        self.tabs.addTab(self.tab_chart, "Графіки")
        self.tabs.addTab(self.tab_norm, "Нормалізація")
        self.tabs.addTab(self.tab_sens, "Чутливість")
        self.tabs.setVisible(False)
        right_l.addWidget(self.tabs, 2)

        splitter.addWidget(right_w)
        splitter.setSizes([370, 900])
        main_l.addWidget(splitter, 1)

        pm = self.input_panel.get_preset_matrix()
        if pm:
            self.refresh_matrix_from_preset(pm)

    def refresh_matrix(self):
        alts = self.input_panel.get_alts()
        crits = self.input_panel.get_crits()
        self.matrix_widget.rebuild(alts, crits)

    def refresh_matrix_from_preset(self, matrix):
        alts = self.input_panel.get_alts()
        crits = self.input_panel.get_crits()
        self.matrix_widget.rebuild(alts, crits)
        self.matrix_widget.load_values(matrix)

    def compute(self):
        try:
            alts = self.input_panel.get_alts()
            crits_data = self.input_panel.get_crits()

            crits = [c[0] for c in crits_data]
            benefit = [c[1] for c in crits_data]
            weights = [c[2] for c in crits_data]
            matrix = self.matrix_widget.get_matrix()
            lam = self.input_panel.lam

            model = WASPAS(alts, crits, benefit, weights, matrix, lam)

            self.tab_rank.update_results(model)
            self.tab_chart.update_results(model)
            self.tab_norm.update_results(model)
            self.tab_sens.update_results(model)

            self.tabs.setVisible(True)
        except Exception as e:
            QMessageBox.critical(self, "Помилка", f"Не вдалося виконати розрахунок: {str(e)}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())