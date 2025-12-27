import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


def format_sci(val):
    try:
        if val == 0:
            return "0"
        exp = int(math.floor(math.log10(abs(val))))
        mant = val / (10**exp)
        return f"{mant:.3f} * 10^{exp}"
    except:
        return str(val)


DEFAULTS = dict(
    W=1000.0, H=800.0,     # мм
    Wres=600, Hres=480,     # px
    xL=200.0, yL=-150.0, zL=600.0,  # источник
    I0=200.0,               # W/sr
    x0=0.0, y0=0.0, R=200.0,
)


def compute_fields(W, H, Wres, Hres, xL, yL, zL, I0, x0, y0, R):
    xs = np.linspace(-W / 2, W / 2, Wres)
    ys = np.linspace(-H / 2, H / 2, Hres)
    X, Y = np.meshgrid(xs, ys)

    RX = X - xL
    RY = Y - yL
    RZ = -zL
    d = np.sqrt(RX * RX + RY * RY + RZ * RZ) + 1e-12
    cos_theta = np.clip(zL / d, 0.0, 1.0)
    E = I0 * (cos_theta ** 2) / (d ** 2)
    E = E * 1e6

    mask = (X - x0) ** 2 + (Y - y0) ** 2 <= R * R
    circle_vals = E[mask]
    norm_max = float(np.max(circle_vals)) if circle_vals.size else float(np.max(E))
    norm = np.where(mask, E / (norm_max + 1e-12), 0.0)
    img = (np.clip(norm, 0, 1) * 255.0).astype(np.uint8)

    def E_point(px, py):
        RXp, RYp, RZp = px - xL, py - yL, -zL
        dp = math.sqrt(RXp * RXp + RYp * RYp + RZp * RZp)
        ct = max(0.0, min(1.0, zL / dp))
        return I0 * (ct ** 2) / (dp ** 2) * 1e6

    five = {
        "center": (x0, y0, E_point(x0, y0)),
        "x_plus_R": (x0 + R, y0, E_point(x0 + R, y0)),
        "x_minus_R": (x0 - R, y0, E_point(x0 - R, y0)),
        "y_plus_R": (x0, y0 + R, E_point(x0, y0 + R)),
        "y_minus_R": (x0, y0 - R, E_point(x0, y0 - R)),
    }

    stats = dict(
        E_max=float(np.max(circle_vals)) if circle_vals.size else float(np.max(E)),
        E_min=float(np.min(circle_vals)) if circle_vals.size else float(np.min(E)),
        E_mean=float(np.mean(circle_vals)) if circle_vals.size else float(np.mean(E)),
    )

    return dict(
        E=E, img=img, xs=xs, ys=ys, mask=mask,
        stats=stats, five=five,
        params=dict(W=W, H=H, Wres=Wres, Hres=Hres,
                    xL=xL, yL=yL, zL=zL, I0=I0,
                    x0=x0, y0=y0, R=R)
    )


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Lambert Plane — Irradiance, new UI")
        self.resizable(True, True)

        self.vars = {k: tk.DoubleVar(value=v) for k, v in DEFAULTS.items()}
        self.vars["Wres"] = tk.IntVar(value=DEFAULTS["Wres"])
        self.vars["Hres"] = tk.IntVar(value=DEFAULTS["Hres"])
        self.log_scale = tk.BooleanVar(value=False)

        main = ttk.Frame(self, padding=8)
        main.grid(row=0, column=0, sticky="nsew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        # -------------------------
        # Блок параметров
        # -------------------------
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nw")

        # Экран
        box1 = ttk.LabelFrame(left, text="Экран")
        box1.grid(row=0, column=0, sticky="we", pady=6)

        self._add_entry(box1, "W (мм)", "W", 0)
        self._add_entry(box1, "H (мм)", "H", 1)
        self._add_entry(box1, "Wres (px)", "Wres", 2)
        self._add_entry(box1, "Hres (px)", "Hres", 3, readonly=True)

        # Источник
        box2 = ttk.LabelFrame(left, text="Источник света")
        box2.grid(row=1, column=0, sticky="we", pady=6)

        self._add_entry(box2, "xL (мм)", "xL", 0)
        self._add_entry(box2, "yL (мм)", "yL", 1)
        self._add_entry(box2, "zL (мм)", "zL", 2)
        self._add_entry(box2, "I0 (Вт/ср)", "I0", 3)

        # Круг
        box3 = ttk.LabelFrame(left, text="Круг (область нормировки)")
        box3.grid(row=2, column=0, sticky="we", pady=6)

        self._add_entry(box3, "x0", "x0", 0)
        self._add_entry(box3, "y0", "y0", 1)
        self._add_entry(box3, "R (мм)", "R", 2)

        # Кнопки
        btns = ttk.Frame(left)
        btns.grid(row=4, column=0, pady=6, sticky="we")
        ttk.Button(btns, text="Пересчитать", command=self.compute).grid(row=0, column=0)
        ttk.Button(btns, text="Сохранить", command=self.save_outputs).grid(row=0, column=1, padx=6)
        ttk.Button(btns, text="Сечение X", command=self.show_section_x).grid(row=0, column=2)
        ttk.Button(btns, text="Сечение Y", command=self.show_section_y).grid(row=0, column=3, padx=6)

        # -------------------------
        # Предпросмотр изображения
        # -------------------------
        self.preview = ttk.Label(main)
        self.preview.grid(row=0, column=1, padx=12, sticky="nsew")
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        # Вывод точек
        self.points_frame = ttk.Frame(main)
        self.points_frame.grid(row=1, column=1, sticky="nw", pady=6)

        self.last = None
        self.compute()

    # ==========================================================================
    # GUI helpers
    # ==========================================================================
    def _add_entry(self, parent, text, key, row, readonly=False):
        ttk.Label(parent, text=text).grid(row=row, column=0, sticky="e", padx=(4, 6), pady=2)
        state = "readonly" if readonly else "normal"
        ent = ttk.Entry(parent, textvariable=self.vars[key], width=10, state=state)
        ent.grid(row=row, column=1, sticky="w", pady=2)
        if not readonly:
            ent.bind("<Return>", lambda e: self.compute())
            ent.bind("<FocusOut>", lambda e: self.compute())

    # ==========================================================================
    # Computation
    # ==========================================================================
    def compute(self):
        vals = {k: v.get() for k, v in self.vars.items()}

        # enforce square pixel condition
        vals["Hres"] = int(round(vals["Wres"] * (vals["H"] / vals["W"])))
        vals["Hres"] = max(1, vals["Hres"])
        self.vars["Hres"].set(vals["Hres"])

        self.last = compute_fields(**vals)

        # Choose scale
        E = self.last["E"]
        if self.log_scale.get():
            disp = np.log1p(E)
            disp = disp / np.max(disp)
            img_arr = (disp * 255).astype(np.uint8)
        else:
            img_arr = self.last["img"]

        pil = Image.fromarray(img_arr, mode="L")

        # Resize preview
        max_w, max_h = 600, 600
        s = min(max_w / pil.width, max_h / pil.height, 1.0)
        pil = pil.resize((int(pil.width * s), int(pil.height * s)), Image.NEAREST)

        self.tk_img = ImageTk.PhotoImage(pil.convert("RGB"))
        self.preview.config(image=self.tk_img)

        # Update stats panel
        for w in self.points_frame.winfo_children():
            w.destroy()

        five = self.last["five"]
        for i, (name, (x, y, val)) in enumerate(five.items()):
            ttk.Label(self.points_frame, text=f"{name}: ({x:.1f}, {y:.1f})  E={format_sci(val)}").grid(
                row=i, column=0, sticky="w"
            )

        s = self.last["stats"]
        base = len(five)
        ttk.Label(self.points_frame, text=f"E_max = {format_sci(s['E_max'])}").grid(row=base, column=0, sticky="w")
        ttk.Label(self.points_frame, text=f"E_min = {format_sci(s['E_min'])}").grid(row=base + 1, column=0, sticky="w")
        ttk.Label(self.points_frame, text=f"E_mean = {format_sci(s['E_mean'])}").grid(row=base + 2, column=0, sticky="w")

        self.title(f"Lambert Plane — max {s['E_max']:.5g}")

    # ==========================================================================
    # Sections
    # ==========================================================================
    def show_section_x(self):
        if not self.last:
            return

        ys = self.last["ys"]
        y0 = self.last["params"]["y0"]
        xs = self.last["xs"]

        idx = np.argmin(np.abs(ys - y0))
        section = np.where(self.last["mask"][idx, :], self.last["E"][idx, :], 0)

        plt.figure()
        plt.plot(xs, section)
        plt.grid()
        plt.xlabel("X, мм (y = y0)")
        plt.ylabel("E, Вт/м²")
        plt.title("Сечение по X")
        plt.show()

    def show_section_y(self):
        if not self.last:
            return

        xs = self.last["xs"]
        x0 = self.last["params"]["x0"]
        ys = self.last["ys"]

        idx = np.argmin(np.abs(xs - x0))
        section = np.where(self.last["mask"][:, idx], self.last["E"][:, idx], 0)

        plt.figure()
        plt.plot(ys, section)
        plt.grid()
        plt.xlabel("Y, мм (x = x0)")
        plt.ylabel("E, Вт/м²")
        plt.title("Сечение по Y")
        plt.show()

    # ==========================================================================
    # Save
    # ==========================================================================
    def save_outputs(self):
        if not self.last:
            return

        out = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            title="Сохранить картинку"
        )
        if not out:
            return

        Image.fromarray(self.last["img"]).save(out)

        # X-section export
        ys = self.last["ys"]
        xs = self.last["xs"]
        y0 = self.last["params"]["y0"]
        idx = np.argmin(np.abs(ys - y0))
        section = np.where(self.last["mask"][idx], self.last["E"][idx], 0)

        plt.figure()
        plt.plot(xs, section)
        plt.grid()
        plt.xlabel("X, мм")
        plt.ylabel("E")
        plt.tight_layout()
        plt.savefig(out.replace(".png", "_section.png"), dpi=200)
        plt.close()

        messagebox.showinfo("Готово", "Файлы сохранены.")


if __name__ == "__main__":
    App().mainloop()
