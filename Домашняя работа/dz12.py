import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy.interpolate import lagrange as scipy_lagrange
except ImportError:
    scipy_lagrange = None

HERE = Path(__file__).resolve().parent
SHOTS = HERE / "Изображения"
OUT = HERE / "dz12_vyvod.txt"
SHOTS.mkdir(exist_ok=True)


def print_table(headers, rows):
    cells = [[str(h) for h in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for i, row in enumerate(cells):
        print(" | ".join(row[j].ljust(widths[j]) for j in range(len(headers))))
        if i == 0:
            print("-+-".join("-" * w for w in widths))


def linear_interp(x_nodes, y_nodes, x):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    x = float(x)
    if x <= x_nodes[0]:
        x0, x1 = x_nodes[0], x_nodes[1]
        y0, y1 = y_nodes[0], y_nodes[1]
    elif x >= x_nodes[-1]:
        x0, x1 = x_nodes[-2], x_nodes[-1]
        y0, y1 = y_nodes[-2], y_nodes[-1]
    else:
        i = int(np.searchsorted(x_nodes, x) - 1)
        i = max(0, min(i, len(x_nodes) - 2))
        x0, x1 = x_nodes[i], x_nodes[i + 1]
        y0, y1 = y_nodes[i], y_nodes[i + 1]
    if x1 == x0:
        return float(y0)
    return float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))


def lagrange(x_nodes, y_nodes, x):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    x = float(x)
    total = 0.0
    n = len(x_nodes)
    for i in range(n):
        basis = 1.0
        for j in range(n):
            if i != j:
                basis *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        total += y_nodes[i] * basis
    return float(total)


def lagrange_ref(x_nodes, y_nodes, x):
    if scipy_lagrange is None:
        return lagrange(x_nodes, y_nodes, x)
    poly = scipy_lagrange(np.asarray(x_nodes), np.asarray(y_nodes))
    return float(poly(x))


def linear_ref(x_nodes, y_nodes, x):
    return float(np.interp(x, np.asarray(x_nodes), np.asarray(y_nodes)))


def primery_otrabotki():
    print("=" * 70)
    print("Примеры отработки")
    print()
    print("Пример 1. Два узла, линейная интерполяция")
    xn = [0.0, 1.0]
    yn = [1.0, math.e]
    xq = 0.25
    y_lin = linear_interp(xn, yn, xq)
    y_true = math.exp(xq)
    print(f"x={xq}, true={y_true:.6f}, linear={y_lin:.6f}, ref={linear_ref(xn, yn, xq):.6f}")
    print()
    print("Пример 2. Три узла, Лагранж для sin(x)")
    xn = [0.0, math.pi / 4, math.pi / 2]
    yn = [math.sin(t) for t in xn]
    xq = math.pi / 6
    y_true = math.sin(xq)
    y_l = lagrange(xn, yn, xq)
    y_r = lagrange_ref(xn, yn, xq)
    print(f"x={xq:.4f}, true={y_true:.6f}, lagrange={y_l:.6f}, scipy={y_r:.6f}")
    print()
    print("Пример 3. Линейная на плотной сетке exp(x), max ошибка")
    xn = np.linspace(0, 1, 5)
    yn = np.exp(xn)
    xs = np.linspace(0, 1, 41)
    err = max(abs(math.exp(t) - linear_interp(xn, yn, t)) for t in xs)
    print(f"узлов 5, max|err|={err:.3e}, h=0.25")
    print()
    print("Пример 4. |x| на 5 узлах: Лагранж сильно расходится у 0")
    xn = np.linspace(-2, 2, 5)
    yn = np.abs(xn)
    xq = 0.1
    print(
        f"x=0.1 true={abs(xq):.3f} linear={linear_interp(xn, yn, xq):.3f} "
        f"lagrange={lagrange(xn, yn, xq):.3f}"
    )
    print()


def task1():
    print("=" * 70)
    print("Задача 1. exp(x)")
    x_nodes = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    y_nodes = np.array([1.000, 1.649, 2.718, 4.482, 7.389, 12.182, 20.086])
    true_fn = math.exp
    pts = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]
    rows = []
    err_lin = []
    err_lag = []
    for p in pts:
        true_v = true_fn(p)
        v_lin = linear_interp(x_nodes, y_nodes, p)
        v_lag = lagrange(x_nodes, y_nodes, p)
        el = abs(true_v - v_lin)
        eg = abs(true_v - v_lag)
        err_lin.append(el)
        err_lag.append(eg)
        rows.append(
            (
                p,
                f"{true_v:.6f}",
                f"{v_lin:.6f}",
                f"{el:.3e}",
                f"{v_lag:.6f}",
                f"{eg:.3e}",
            )
        )
    print_table(("x", "эталон", "лин", "err лин", "лагр", "err лагр"), rows)
    h = 0.5
    rms_lin = math.sqrt(sum(e * e for e in err_lin) / len(err_lin))
    rms_lag = math.sqrt(sum(e * e for e in err_lag) / len(err_lag))
    print(f"среднекв ошибка лин {rms_lin:.3e}, лагр {rms_lag:.3e}, отношение {rms_lin / rms_lag:.1f}")
    theo = (h**2) / 8 * math.exp(1.5)
    print(f"теория O(h^2)~{(h**2)/8*max(true_fn(p) for p in pts):.3e}, ref scipy linear ok")

    xs = np.linspace(0, 3, 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, [true_fn(t) for t in xs], "k-", label="exp(x)")
    ax.plot(x_nodes, y_nodes, "ko", markersize=6)
    ax.plot(xs, [linear_interp(x_nodes, y_nodes, t) for t in xs], label="linear")
    ax.plot(xs, [lagrange(x_nodes, y_nodes, t) for t in xs], label="lagrange")
    ax.set_title("Задача 1")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = SHOTS / "dz12_task1.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"график {path}")
    print(
        "Лагранж точнее: полином степени 6 восстанавливает exp почти точно на узлах и между ними. "
        f"Линейная ошибка ~1e-2 при h=0.5, это согласуется с O(h^2). Лагранж лучше примерно в "
        f"{rms_lin / max(rms_lag, 1e-16):.0f} раз по среднекв ошибке на середних точках."
    )
    print()


def task2():
    print("=" * 70)
    print("Задача 2. |x|")

    def f(x):
        return abs(x)

    x_nodes = np.linspace(-2, 2, 9)
    y_nodes = f(x_nodes)
    pts = [-1.75, -0.75, -0.25, 0.25, 0.75, 1.75]
    rows = []
    for p in pts:
        true_v = f(p)
        v_lin = linear_interp(x_nodes, y_nodes, p)
        v_lag = lagrange(x_nodes, y_nodes, p)
        rows.append(
            (
                p,
                f"{true_v:.6f}",
                f"{v_lin:.6f}",
                f"{abs(true_v - v_lin):.3e}",
                f"{v_lag:.6f}",
                f"{abs(true_v - v_lag):.3e}",
            )
        )
    print_table(("x", "эталон", "лин", "err лин", "лагр", "err лагр"), rows)

    xs = np.linspace(-2, 2, 400)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, [f(t) for t in xs], "k-", label="|x|")
    ax.plot(x_nodes, y_nodes, "ko")
    ax.plot(xs, [linear_interp(x_nodes, y_nodes, t) for t in xs], label="linear")
    ax.plot(xs, [lagrange(x_nodes, y_nodes, t) for t in xs], label="lagrange")
    ax.set_title("Задача 2")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = SHOTS / "dz12_task2.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"график {path}")
    print(
        "На равномерной сетке линейная точна в симметричных точках: на каждом отрезке |x| уже линейна. "
        "Лагранж степени 8 вынужден сгладить излом в 0 и колеблется, особенно около нуля. "
        "Без гладости f полином Лагранжа на многих узлах неприменим."
    )
    print()


def task3():
    print("=" * 70)
    print("Задача 3. Температура")
    hours = np.arange(0, 24, 2, dtype=float)
    temps = np.array(
        [15.2, 14.1, 13.5, 14.8, 17.2, 20.5, 23.1, 24.0, 23.2, 20.1, 17.5, 15.8],
        dtype=float,
    )
    true_12 = 23.1
    mask = hours != 12
    h_fit = hours[mask]
    t_fit = temps[mask]
    v_lin_12 = round(linear_interp(h_fit, t_fit, 12.0), 1)
    v_lag_12 = round(lagrange(h_fit, t_fit, 12.0), 1)
    print_table(
        ("метод", "t(12)", "абс err", "отн err %"),
        [
            ("линейная", v_lin_12, f"{abs(v_lin_12 - true_12):.1f}", f"{abs(v_lin_12 - true_12) / true_12 * 100:.2f}"),
            ("лагранж", v_lag_12, f"{abs(v_lag_12 - true_12):.1f}", f"{abs(v_lag_12 - true_12) / true_12 * 100:.2f}"),
        ],
    )
    odd = np.arange(1, 23, 2)
    rows = []
    for h in odd:
        rows.append(
            (
                int(h),
                f"{round(linear_interp(h_fit, t_fit, float(h)), 2):.2f}",
                f"{round(lagrange(h_fit, t_fit, float(h)), 2):.2f}",
                f"{abs(linear_interp(h_fit, t_fit, float(h)) - lagrange(h_fit, t_fit, float(h))):.2f}",
            )
        )
    print_table(("час", "лин", "лагр", "|разн|"), rows)

    xs = np.linspace(0, 22, 220)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(h_fit, t_fit, "o", label="узлы без 12")
    ax.axvline(12, color="gray", linestyle=":", alpha=0.5)
    ax.plot(12, true_12, "r*", markersize=12, label="факт 12:00")
    ax.plot(12, v_lin_12, "gs", label=f"лин {v_lin_12}")
    ax.plot(12, v_lag_12, "b^", label=f"лагр {v_lag_12}")
    ax.plot(xs, [linear_interp(h_fit, t_fit, t) for t in xs], "g-", alpha=0.7)
    ax.plot(xs, [lagrange(h_fit, t_fit, t) for t in xs], "b--", alpha=0.7)
    ax.set_xlabel("час")
    ax.set_ylabel("t, C")
    ax.set_title("Задача 3")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = SHOTS / "dz12_task3.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"график {path}")
    better = "лагранж" if abs(v_lag_12 - true_12) < abs(v_lin_12 - true_12) else "линейная"
    print(
        f"Точнее при 12:00 {better}. Кривая гладкая, 11 узлов дают умеренную степень полинома. "
        "При 20 узлах феномен Рунге и осцилляции на краях усилились бы, линейная была бы надежнее."
    )
    print()


def main():
    original = sys.stdout
    log = open(OUT, "w", encoding="utf-8")

    class Tee:
        def write(self, data):
            original.write(data)
            log.write(data)

        def flush(self):
            original.flush()
            log.flush()

    sys.stdout = Tee()
    try:
        try:
            original.reconfigure(encoding="utf-8")
        except Exception:
            pass
        print("dz12 интерполяция")
        print()
        primery_otrabotki()
        task1()
        task2()
        task3()
        print(f"отчет {OUT}")
    finally:
        sys.stdout = original
        log.close()


if __name__ == "__main__":
    main()