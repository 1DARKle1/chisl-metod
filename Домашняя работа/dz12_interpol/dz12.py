import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy.interpolate import BarycentricInterpolator
except ImportError:
    BarycentricInterpolator = None

HERE = Path(__file__).resolve().parent
OUT = HERE / "dz12_vyvod.txt"
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def print_table(headers, rows):
    cells = [[str(h) for h in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for i, row in enumerate(cells):
        print(" | ".join(row[j].ljust(widths[j]) for j in range(len(headers))))
        if i == 0:
            print("-+-".join("-" * w for w in widths))


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"график {path.name}")


def linear_interp(x_nodes, y_nodes, x):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_nodes = np.asarray(y_nodes, dtype=float)
    x = float(x)
    if x <= x_nodes[0]:
        i = 0
    elif x >= x_nodes[-1]:
        i = len(x_nodes) - 2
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


def linear_ref(x_nodes, y_nodes, x):
    return float(np.interp(x, np.asarray(x_nodes, dtype=float), np.asarray(y_nodes, dtype=float)))


def lagrange_ref(x_nodes, y_nodes, x):
    if BarycentricInterpolator is None:
        return lagrange(x_nodes, y_nodes, x)
    poly = BarycentricInterpolator(np.asarray(x_nodes, dtype=float), np.asarray(y_nodes, dtype=float))
    return float(poly(x))


def prepare_ax(ax, title, xlabel, ylabel):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.35)


def practice():
    print("=" * 70)
    print("Примеры отработки")
    print()
    print("Пример 1. Два узла, линейная интерполяция")
    xn = [0.0, 1.0]
    yn = [1.0, math.e]
    xq = 0.25
    y_lin = linear_interp(xn, yn, xq)
    print(
        f"x={xq}, true={math.exp(xq):.6f}, linear={y_lin:.6f}, "
        f"numpy.interp={linear_ref(xn, yn, xq):.6f}"
    )
    print()
    print("Пример 2. Три узла, Лагранж для sin(x)")
    xn = [0.0, math.pi / 4, math.pi / 2]
    yn = [math.sin(t) for t in xn]
    xq = math.pi / 6
    print(
        f"x={xq:.4f}, true={math.sin(xq):.6f}, lagrange={lagrange(xn, yn, xq):.6f}, "
        f"scipy={lagrange_ref(xn, yn, xq):.6f}"
    )
    print()
    print("Пример 3. Линейная на exp, 5 узлов")
    xn = np.linspace(0, 1, 5)
    yn = np.exp(xn)
    xs = np.linspace(0, 1, 41)
    err = max(abs(math.exp(float(t)) - linear_interp(xn, yn, t)) for t in xs)
    print(f"max |err| = {err:.3e}, h = 0.25")
    print()
    print("Пример 4. |x| на 5 узлах")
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
    pts = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]
    rows = []
    err_lin = []
    err_lag = []
    for p in pts:
        true_v = math.exp(p)
        v_lin = linear_interp(x_nodes, y_nodes, p)
        v_lag = lagrange(x_nodes, y_nodes, p)
        el = abs(true_v - v_lin)
        eg = abs(true_v - v_lag)
        err_lin.append(el)
        err_lag.append(eg)
        rows.append(
            (
                f"{p:.2f}",
                f"{true_v:.6f}",
                f"{v_lin:.6f}",
                f"{el:.3e}",
                f"{v_lag:.6f}",
                f"{eg:.3e}",
            )
        )
    print_table(("x", "эталон", "линейная", "ошибка лин.", "Лагранж", "ошибка Лагр."), rows)
    h = 0.5
    rms_lin = math.sqrt(sum(e * e for e in err_lin) / len(err_lin))
    rms_lag = math.sqrt(sum(e * e for e in err_lag) / len(err_lag))
    bound = (h ** 2) / 8 * math.exp(3.0)
    print(f"max ошибка лин. {max(err_lin):.3e}, Лагранж {max(err_lag):.3e}")
    print(f"среднекв лин. {rms_lin:.3e}, Лагранж {rms_lag:.3e}, отношение {rms_lin / rms_lag:.1f}")
    print(f"оценка (h^2/8)*max|f''| при h=0.5 и max exp = exp(3): {bound:.3e}")
    print(f"сверка линейной с numpy.interp: {all(abs(linear_interp(x_nodes, y_nodes, p) - linear_ref(x_nodes, y_nodes, p)) < 1e-12 for p in pts)}")

    xs = np.linspace(0, 3, 400)
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.plot(xs, np.exp(xs), "k-", linewidth=1.6, label="exp(x)")
    ax.plot(x_nodes, y_nodes, "o", color="black", markersize=6, label="узлы")
    ax.plot(xs, [linear_interp(x_nodes, y_nodes, t) for t in xs], label="линейная")
    ax.plot(xs, [lagrange(x_nodes, y_nodes, t) for t in xs], label="Лагранж")
    prepare_ax(ax, "Задача 1. Интерполяция exp(x)", "x", "y")
    ax.legend()
    save_fig(fig, HERE / "task1.png")
    print(
        f"Лагранж точнее: на средних точках его среднекв ошибка меньше линейной в {rms_lin / rms_lag:.0f} раз. "
        f"Максимальная линейная ошибка {max(err_lin):.3e} не выше оценки {bound:.3e} = (h^2/8)*exp(3) при h = 0.5, "
        "порядок O(h^2) с этой оценкой сходится. Полином степени 6 гладкую exp восстанавливает почти по узлам, "
        "кусочно-линейная на шаге 0.5 отстает на сотые и десятые."
    )
    print()


def task2():
    print("=" * 70)
    print("Задача 2. Функция с изломом |x|")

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
                f"{p:.2f}",
                f"{true_v:.6f}",
                f"{v_lin:.6f}",
                f"{abs(true_v - v_lin):.3e}",
                f"{v_lag:.6f}",
                f"{abs(true_v - v_lag):.3e}",
            )
        )
    print_table(("x", "эталон", "линейная", "ошибка лин.", "Лагранж", "ошибка Лагр."), rows)
    print(f"узлы: {np.array2string(x_nodes, precision=2)}")

    xs = np.linspace(-2, 2, 500)
    y_lag = np.array([lagrange(x_nodes, y_nodes, t) for t in xs])
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.plot(xs, np.abs(xs), "k-", linewidth=1.6, label="|x|")
    ax.plot(x_nodes, y_nodes, "o", color="black", markersize=6, label="узлы")
    ax.plot(xs, [linear_interp(x_nodes, y_nodes, t) for t in xs], label="линейная")
    ax.plot(xs, y_lag, label="Лагранж")
    prepare_ax(ax, "Задача 2. Интерполяция |x|", "x", "y")
    ax.legend()
    save_fig(fig, HERE / "task2.png")
    print(
        "Линейная ошибка в этих точках нулевая: ноль входит в узлы, и на каждом отрезке между соседними узлами |x| уже прямая. "
        "Симметрия точек относительно нуля это только показывает. Полином Лагранжа степени 8 излом в нуле сгладить не может "
        "и начинает колебаться, ошибка доходит до десятых. Гладкость здесь пропала, высокая степень Лагранжа для такой функции вредна."
    )
    print()


def task3():
    print("=" * 70)
    print("Задача 3. Температура, пропуск в 12:00")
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
        ("метод", "t(12)", "абс. ошибка", "отн. ошибка, %"),
        [
            (
                "линейная",
                f"{v_lin_12:.1f}",
                f"{abs(v_lin_12 - true_12):.1f}",
                f"{abs(v_lin_12 - true_12) / true_12 * 100:.2f}",
            ),
            (
                "Лагранж",
                f"{v_lag_12:.1f}",
                f"{abs(v_lag_12 - true_12):.1f}",
                f"{abs(v_lag_12 - true_12) / true_12 * 100:.2f}",
            ),
        ],
    )
    odd = np.arange(1, 23, 2)
    rows = []
    for h in odd:
        lin_v = linear_interp(h_fit, t_fit, float(h))
        lag_v = lagrange(h_fit, t_fit, float(h))
        rows.append((int(h), f"{lin_v:.2f}", f"{lag_v:.2f}", f"{abs(lin_v - lag_v):.2f}"))
    print_table(("час", "линейная", "Лагранж", "|разность|"), rows)

    xs = np.linspace(0, 22, 400)
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    ax.plot(h_fit, t_fit, "o", color="black", label="узлы без 12:00")
    ax.plot(xs, [linear_interp(h_fit, t_fit, t) for t in xs], color="C2", label="линейная")
    ax.plot(xs, [lagrange(h_fit, t_fit, t) for t in xs], color="C0", linestyle="--", label="Лагранж")
    ax.plot(12, true_12, "*", color="crimson", markersize=14, label="факт 12:00, 23.1")
    ax.plot(12, v_lin_12, "s", color="C2", markersize=7, label=f"линейная {v_lin_12:.1f}")
    ax.plot(12, v_lag_12, "^", color="C0", markersize=7, label=f"Лагранж {v_lag_12:.1f}")
    prepare_ax(ax, "Задача 3. Температура за сутки", "час", "температура, C")
    ax.legend(loc="upper right")
    save_fig(fig, HERE / "task3.png")
    better = "Лагранж" if abs(v_lag_12 - true_12) < abs(v_lin_12 - true_12) else "линейная"
    print(
        f"В 12:00 точнее {better}: {v_lag_12:.1f} против линейных {v_lin_12:.1f} при факте 23.1. "
        "Кривая за сутки гладкая, 11 узлов дают полином степени 10, и на этом участке он еще не разваливается. "
        "На нечетных часах методы расходятся на десятые и около градуса, сильнее у краев. "
        "При 20 узлах степень выросла бы, феномен Рунге усилил колебания по краям, и линейная стала бы надежнее."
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
        practice()
        task1()
        task2()
        task3()
        print(f"отчет {OUT.name}")
    finally:
        sys.stdout = original
        log.close()


if __name__ == "__main__":
    main()
