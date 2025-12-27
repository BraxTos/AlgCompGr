# -*- coding: utf-8 -*-
"""
Alternative UI layout for sphere brightness visualizer.
Same math & functionality, different visual structure:
- Split layout (Left: controls as "cards", Center: preview, Right: stats panel)
- Top header bar with theme switch + quick actions
- Collapsible light sections + compact rows
- Theme switch preserved (Dark/Light)

Run: python this_file.py
Deps: PyQt6, numpy
"""

import sys
import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QLineEdit,
    QTextEdit, QVBoxLayout, QHBoxLayout, QFormLayout, QFileDialog,
    QMessageBox, QSizePolicy, QSpinBox, QGroupBox, QFrame, QSplitter,
    QToolButton, QScrollArea
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt


# ===================== Math & Rendering (UNCHANGED) =====================

def normalize(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / (n + 1e-20)

def solve_ray_sphere(O, D, C, R):
    OC = O - C
    a = np.sum(D * D, axis=-1)
    b = 2.0 * np.sum(D * OC, axis=-1)
    c = np.sum(OC * OC, axis=-1) - R * R
    disc = b * b - 4 * a * c
    t = np.full(disc.shape, np.inf, dtype=float)
    hit = disc >= 0
    if np.any(hit):
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)
        tpos = np.where(t1 > 1e-9, t1, np.where(t2 > 1e-9, t2, np.inf))
        t = np.where(hit, tpos, np.inf)
    return np.isfinite(t), t

def render_brightness(
    screen_W_mm, screen_H_mm, Wres, observer_mm, sphere_center_mm, sphere_R_mm,
    lights_mm_I0, ambient, kd, ks, shininess, max_side_pixels=1000
):
    screen_W = float(screen_W_mm)
    screen_H = float(screen_H_mm)
    Wres = int(Wres)
    Hres = max(1, int(round(Wres * (screen_H / screen_W))))

    max_side = max(Wres, Hres)
    if max_side > max_side_pixels:
        s = max_side_pixels / max_side
        Wres = int(Wres * s)
        Hres = int(Hres * s)

    mm2m = 1e-3
    screen_W_m = screen_W * mm2m
    screen_H_m = screen_H * mm2m

    C = np.array(sphere_center_mm) * mm2m
    R = sphere_R_mm * mm2m
    screen_z = C[2]

    xs = np.linspace(C[0] - screen_W_m / 2, C[0] + screen_W_m / 2, Wres)
    ys = np.linspace(C[1] + screen_H_m / 2, C[1] - screen_H_m / 2, Hres)
    X, Y = np.meshgrid(xs, ys)
    pixel_pos = np.stack([X, Y, np.full_like(X, screen_z)], axis=-1)

    O = np.array(observer_mm) * mm2m
    D = normalize(pixel_pos - O)

    O_grid = np.broadcast_to(O, D.shape)
    hit, t = solve_ray_sphere(O_grid, D, C, R)
    P = O_grid + D * t[..., None]

    N = np.zeros_like(P)
    V = np.zeros_like(P)
    if np.any(hit):
        N[hit] = normalize(P[hit] - C)
        V[hit] = normalize(O - P[hit])

    E = np.zeros((Hres, Wres))
    for lx, ly, lz, I0 in lights_mm_I0:
        Lpos = np.array([lx, ly, lz]) * mm2m
        L = np.zeros_like(P)
        r = np.zeros((Hres, Wres))
        if np.any(hit):
            L[hit] = normalize(Lpos - P[hit])
            r[hit] = np.linalg.norm(Lpos - P[hit], axis=-1)

        src_axis = normalize((C - Lpos).reshape(1, 1, 3))[0, 0]
        emit = np.zeros_like(r)
        emit[hit] = np.maximum(0, np.sum(src_axis * normalize(P[hit] - Lpos), axis=-1))

        inc = np.zeros_like(r)
        inc[hit] = np.maximum(0, np.sum(N[hit] * L[hit], axis=-1))

        denom = np.where(r > 1e-12, r * r, np.inf)
        E_light = I0 * emit * inc / denom

        Hvec = normalize(L + V)
        spec = ks * (np.maximum(0, np.sum(N * Hvec, axis=-1)) ** shininess) * I0 * emit / denom

        E += kd * E_light + spec

    E += ambient
    E = np.where(hit, E, 0)

    vals = E[hit]
    img = np.zeros_like(E)
    if vals.size > 0:
        vmin, vmax = vals.min(), vals.max()
        if vmax > vmin:
            img[hit] = (E[hit] - vmin) / (vmax - vmin)
        else:
            img[hit] = 1.0

    return (img * 255).astype(np.uint8), E, {
        "E_max": float(vals.max()) if vals.size else 0,
        "E_min": float(vals.min()) if vals.size else 0,
        "E_mean": float(vals.mean()) if vals.size else 0,
        "Wres": Wres,
        "Hres": Hres
    }, P, hit


# ============================ UI helpers ============================

DARK_QSS = """
QMainWindow { background: #0b1220; }
QFrame#Header { background: #0f1a2e; border-bottom: 1px solid rgba(255,255,255,0.08); }
QLabel#Title { color: #eaf2ff; font-size: 18px; font-weight: 700; }
QLabel#Sub { color: rgba(234,242,255,0.70); }
QPushButton, QToolButton {
  background: rgba(255,255,255,0.08);
  border: 1px solid rgba(255,255,255,0.10);
  color: #eaf2ff;
  padding: 8px 10px;
  border-radius: 10px;
}
QPushButton:hover, QToolButton:hover { background: rgba(255,255,255,0.12); }
QPushButton:pressed, QToolButton:pressed { background: rgba(255,255,255,0.16); }
QPushButton#Primary {
  background: #2b79ff;
  border: 1px solid rgba(255,255,255,0.15);
  font-weight: 600;
}
QPushButton#Primary:hover { background: #3a86ff; }
QLineEdit, QSpinBox {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.12);
  color: #eaf2ff;
  padding: 6px 8px;
  border-radius: 10px;
}
QTextEdit {
  background: rgba(255,255,255,0.05);
  border: 1px solid rgba(255,255,255,0.12);
  color: #eaf2ff;
  border-radius: 14px;
  padding: 8px;
}
QGroupBox {
  color: rgba(234,242,255,0.90);
  font-weight: 700;
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 14px;
  margin-top: 10px;
  background: rgba(255,255,255,0.03);
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }
QScrollArea { border: none; background: transparent; }
QScrollArea QWidget { background: transparent; }
QLabel#PreviewHint { color: rgba(234,242,255,0.65); }
QFrame#Card { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.10); border-radius: 16px; }
"""

LIGHT_QSS = """
QMainWindow { background: #f6f8fc; }
QFrame#Header { background: #ffffff; border-bottom: 1px solid rgba(0,0,0,0.10); }
QLabel#Title { color: #0b1b33; font-size: 18px; font-weight: 700; }
QLabel#Sub { color: rgba(11,27,51,0.65); }
QPushButton, QToolButton {
  background: rgba(0,0,0,0.04);
  border: 1px solid rgba(0,0,0,0.10);
  color: #0b1b33;
  padding: 8px 10px;
  border-radius: 10px;
}
QPushButton:hover, QToolButton:hover { background: rgba(0,0,0,0.06); }
QPushButton:pressed, QToolButton:pressed { background: rgba(0,0,0,0.08); }
QPushButton#Primary {
  background: #2b79ff;
  border: 1px solid rgba(0,0,0,0.08);
  color: #ffffff;
  font-weight: 600;
}
QPushButton#Primary:hover { background: #3a86ff; }
QLineEdit, QSpinBox {
  background: #ffffff;
  border: 1px solid rgba(0,0,0,0.12);
  color: #0b1b33;
  padding: 6px 8px;
  border-radius: 10px;
}
QTextEdit {
  background: #ffffff;
  border: 1px solid rgba(0,0,0,0.12);
  color: #0b1b33;
  border-radius: 14px;
  padding: 8px;
}
QGroupBox {
  color: #0b1b33;
  font-weight: 700;
  border: 1px solid rgba(0,0,0,0.10);
  border-radius: 14px;
  margin-top: 10px;
  background: rgba(0,0,0,0.02);
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }
QScrollArea { border: none; background: transparent; }
QScrollArea QWidget { background: transparent; }
QLabel#PreviewHint { color: rgba(11,27,51,0.60); }
QFrame#Card { background: #ffffff; border: 1px solid rgba(0,0,0,0.10); border-radius: 16px; }
"""

def hbox(*widgets, stretch_last=False, margins=(0, 0, 0, 0), spacing=8):
    w = QWidget()
    l = QHBoxLayout(w)
    l.setContentsMargins(*margins)
    l.setSpacing(spacing)
    for i, x in enumerate(widgets):
        l.addWidget(x)
    if stretch_last:
        l.addStretch()
    return w

def vbox(*widgets, margins=(0, 0, 0, 0), spacing=10):
    w = QWidget()
    l = QVBoxLayout(w)
    l.setContentsMargins(*margins)
    l.setSpacing(spacing)
    for x in widgets:
        l.addWidget(x)
    return w

class Collapsible(QGroupBox):
    def __init__(self, title: str, content: QWidget, start_open=True):
        super().__init__(title)
        self.setCheckable(True)
        self.setChecked(start_open)
        self._content = content
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(content)
        self.toggled.connect(self._on_toggle)
        self._on_toggle(start_open)

    def _on_toggle(self, on: bool):
        self._content.setVisible(on)


# ============================ GUI ============================

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Яркость сферы — новый визуал")
        self.resize(1360, 840)

        self._dark = True

        self.last_img = None
        self.last_stats = None
        self.last_P = None
        self.last_E = None

        root = QWidget()
        root_l = QVBoxLayout(root)
        root_l.setContentsMargins(12, 12, 12, 12)
        root_l.setSpacing(12)

        # ---------- Header ----------
        header = QFrame()
        header.setObjectName("Header")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(14, 12, 14, 12)
        hl.setSpacing(10)

        title_col = QWidget()
        tcl = QVBoxLayout(title_col)
        tcl.setContentsMargins(0, 0, 0, 0)
        tcl.setSpacing(2)

        self.lbl_title = QLabel("Яркость сферы")
        self.lbl_title.setObjectName("Title")
        self.lbl_sub = QLabel("Lambert emission + Blinn–Phong • единицы: Вт/м²")
        self.lbl_sub.setObjectName("Sub")
        tcl.addWidget(self.lbl_title)
        tcl.addWidget(self.lbl_sub)

        self.btn_theme = QPushButton("Тема: тёмная")
        self.btn_theme.clicked.connect(self.toggle_theme)

        self.btn_calc = QPushButton("Рассчитать")
        self.btn_calc.setObjectName("Primary")
        self.btn_calc.clicked.connect(self.calculate)

        self.btn_save_img = QPushButton("Сохранить PNG")
        self.btn_save_img.clicked.connect(self.save_img)

        self.btn_save_info = QPushButton("Сохранить Info")
        self.btn_save_info.clicked.connect(self.save_info)

        hl.addWidget(title_col)
        hl.addStretch()
        hl.addWidget(self.btn_theme)
        hl.addWidget(self.btn_calc)
        hl.addWidget(self.btn_save_img)
        hl.addWidget(self.btn_save_info)

        # ---------- Main splitter ----------
        split = QSplitter(Qt.Orientation.Horizontal)

        # Left: scrollable controls (cards)
        left = self._build_left_panel()
        left.setMinimumWidth(420)

        # Center: preview card
        center = self._build_center_panel()

        # Right: stats card
        right = self._build_right_panel()
        right.setMinimumWidth(320)

        split.addWidget(left)
        split.addWidget(center)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)

        root_l.addWidget(header)
        root_l.addWidget(split)

        self.setCentralWidget(root)
        self.apply_theme()

    # ---------- Panels ----------

    def _build_left_panel(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        holder = QWidget()
        lay = QVBoxLayout(holder)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # Card: Geometry
        geo_card = self._card("📐 Геометрия", self._build_geometry())
        # Card: Lights (collapsible)
        lights_card = self._card("💡 Источники", self._build_lights())
        # Card: Model
        model_card = self._card("🎨 Освещение", self._build_model())

        lay.addWidget(geo_card)
        lay.addWidget(lights_card)
        lay.addWidget(model_card)
        lay.addStretch()

        scroll.setWidget(holder)
        return scroll

    def _build_center_panel(self):
        card = QFrame()
        card.setObjectName("Card")
        l = QVBoxLayout(card)
        l.setContentsMargins(14, 14, 14, 14)
        l.setSpacing(10)

        top = hbox(QLabel("Предпросмотр"), QLabel(""), stretch_last=True, margins=(0, 0, 0, 0))
        l.addWidget(top)

        self.preview = QLabel("")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.preview_hint = QLabel("Нажмите «Рассчитать», чтобы построить изображение.")
        self.preview_hint.setObjectName("PreviewHint")
        self.preview_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)

        l.addWidget(self.preview, 1)
        l.addWidget(self.preview_hint)

        return card

    def _build_right_panel(self):
        card = QFrame()
        card.setObjectName("Card")
        l = QVBoxLayout(card)
        l.setContentsMargins(14, 14, 14, 14)
        l.setSpacing(10)

        title = QLabel("📊 Статистика")
        l.addWidget(title)

        self.stats = QTextEdit()
        self.stats.setReadOnly(True)
        self.stats.setPlainText("Единицы: Вт/м²\n\nРазрешение: —\n\nE_max = —\nE_min = —\nE_mean = —")
        l.addWidget(self.stats, 1)

        return card

    # ---------- Cards + forms ----------

    def _card(self, title: str, content: QWidget):
        box = QGroupBox(title)
        bl = QVBoxLayout(box)
        bl.setContentsMargins(10, 10, 10, 10)
        bl.addWidget(content)
        return box

    def _row(self, edits):
        w = QWidget()
        l = QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(8)
        for e in edits:
            l.addWidget(e)
        return w

    def _build_geometry(self):
        w = QWidget()
        f = QFormLayout(w)
        f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        f.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        f.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        f.setHorizontalSpacing(10)
        f.setVerticalSpacing(10)

        self.eW = QLineEdit("1000")
        self.eH = QLineEdit("800")
        self.eWres = QSpinBox()
        self.eWres.setRange(200, 1600)
        self.eWres.setValue(800)

        self.obs = [QLineEdit(v) for v in ("0", "0", "-1500")]
        self.sph = [QLineEdit(v) for v in ("0", "0", "300", "250")]

        f.addRow("Экран W (мм)", self.eW)
        f.addRow("Экран H (мм)", self.eH)
        f.addRow("Разрешение W (px)", self.eWres)
        f.addRow("Наблюдатель X,Y,Z", self._row(self.obs))
        f.addRow("Сфера Cx,Cy,Cz,R", self._row(self.sph))
        return w

    def _build_lights(self):
        # Two collapsible sections inside one card content
        holder = QWidget()
        l = QVBoxLayout(holder)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(10)

        # Light 1
        self.l1 = [QLineEdit(v) for v in ("800", "100", "0", "6000")]
        w1 = QWidget()
        f1 = QFormLayout(w1)
        f1.setContentsMargins(0, 0, 0, 0)
        f1.setHorizontalSpacing(10)
        f1.setVerticalSpacing(10)
        f1.addRow("x, y, z, I", self._row(self.l1))
        l.addWidget(Collapsible("Источник 1", w1, start_open=True))

        # Light 2
        self.l2 = [QLineEdit(v) for v in ("-1000", "0", "-400", "4000")]
        w2 = QWidget()
        f2 = QFormLayout(w2)
        f2.setContentsMargins(0, 0, 0, 0)
        f2.setHorizontalSpacing(10)
        f2.setVerticalSpacing(10)
        f2.addRow("x, y, z, I", self._row(self.l2))
        l.addWidget(Collapsible("Источник 2", w2, start_open=True))

        return holder

    def _build_model(self):
        w = QWidget()
        f = QFormLayout(w)
        f.setContentsMargins(0, 0, 0, 0)
        f.setHorizontalSpacing(10)
        f.setVerticalSpacing(10)

        self.eA = QLineEdit("0.35")
        self.eKd = QLineEdit("1.0")
        self.eKs = QLineEdit("0.9")
        self.eN = QLineEdit("180")

        f.addRow("Ambient", self.eA)
        f.addRow("Kd", self.eKd)
        f.addRow("Ks", self.eKs)
        f.addRow("Shininess", self.eN)

        return w

    # ---------- Theme ----------

    def apply_theme(self):
        self.setStyleSheet(DARK_QSS if self._dark else LIGHT_QSS)
        self.btn_theme.setText("Тема: тёмная" if self._dark else "Тема: светлая")

    def toggle_theme(self):
        self._dark = not self._dark
        self.apply_theme()

    # ---------- Logic ----------

    def calculate(self):
        try:
            W = float(self.eW.text())
            H = float(self.eH.text())
            Wres = self.eWres.value()
            obs = np.array([float(e.text()) for e in self.obs])
            sph = np.array([float(e.text()) for e in self.sph])
            lights = [
                tuple(float(e.text()) for e in self.l1),
                tuple(float(e.text()) for e in self.l2),
            ]
            A = float(self.eA.text())
            Kd = float(self.eKd.text())
            Ks = float(self.eKs.text())
            n = float(self.eN.text())
        except Exception as e:
            QMessageBox.critical(self, "Ошибка ввода", str(e))
            return

        img, E, stats, P, hit = render_brightness(
            W, H, Wres, obs, sph[:3], sph[3],
            lights, A, Kd, Ks, n
        )

        self.last_img = img
        self.last_E = E
        self.last_P = P
        self.last_stats = stats

        # Show preview
        self.preview_hint.setVisible(False)
        qimg = QImage(img.data, img.shape[1], img.shape[0], img.shape[1], QImage.Format.Format_Grayscale8)
        pix = QPixmap.fromImage(qimg).scaled(
            self.preview.width(), self.preview.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.preview.setPixmap(pix)

        self.stats.setPlainText(
            "Единицы: Вт/м²\n\n"
            f"Разрешение: {stats['Wres']} x {stats['Hres']}\n\n"
            f"E_max = {stats['E_max']:.6f}\n"
            f"E_min = {stats['E_min']:.6f}\n"
            f"E_mean = {stats['E_mean']:.6f}"
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Refit pixmap on resize (if present)
        if self.last_img is not None and self.preview.pixmap() is not None:
            img = self.last_img
            qimg = QImage(img.data, img.shape[1], img.shape[0], img.shape[1], QImage.Format.Format_Grayscale8)
            pix = QPixmap.fromImage(qimg).scaled(
                self.preview.width(), self.preview.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self.preview.setPixmap(pix)

    def save_img(self):
        if self.last_img is None:
            QMessageBox.information(self, "Нет данных", "Сначала выполните расчёт.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить PNG", "", "PNG (*.png)")
        if path:
            QImage(
                self.last_img.data,
                self.last_img.shape[1],
                self.last_img.shape[0],
                self.last_img.shape[1],
                QImage.Format.Format_Grayscale8
            ).save(path)

    def save_info(self):
        if self.last_stats is None:
            QMessageBox.information(self, "Нет данных", "Сначала выполните расчёт.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить Info", "", "TXT (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.stats.toPlainText())


# ============================ run ============================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = Window()
    win.show()
    sys.exit(app.exec())

