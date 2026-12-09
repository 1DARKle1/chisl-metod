import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath

mpmath.mp.dps = 50

HERE = Path(__file__).resolve().parent
SHOTS = HERE / "Изображения"
OUT = HERE / "dz9_vyvod.txt"
SHOTS.mkdir(exist_ok=True)


def print_table(headers, rows):
    cells = [[str(h) for h in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for i, row in enumerate(cells):
        print(" | ".join(row[j].ljust(widths[j]) for j in range(len(headers))))
        if i == 0:
            print("-+-".join("-" * w for w in widths))


def bisection(f, a, b, eps, max_iter=200):
    fa, fb = f(a), f(b)
    if fa == 0:
        return a, 0, [{"k": 0, "a": a, "b": b, "x": a, "f": fa}]
    if fb == 0:
        return b, 0, [{"k": 0, "a": a, "b": b, "x": b, "f": fb}]
    if fa * fb > 0:
        raise ValueError("нет смены знака")
    journal = []
    for k in range(max_iter):
        c = 0.5 * (a + b)
        fc = f(c)
        journal.append({"k": k, "a": a, "b": b, "x": c, "f": fc})
        if abs(b - a) < eps or abs(fc) < eps:
            return c, k + 1, journal
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return c, max_iter, journal


def newton(f, df, x0, eps, max_iter=100):
    journal = []
    x = x0
    for k in range(max_iter):
        fx = f(x)
        dfx = df(x)
        journal.append({"k": k, "x": x, "f": fx, "fp": dfx})
        if abs(dfx) < 1e-300:
            return x, k + 1, journal, False
        step = fx / dfx
        x_new = x - step
        journal[-1]["step"] = step
        journal[-1]["x_new"] = x_new
        if abs(x_new - x) < eps and abs(fx) < max(eps, 1e-15):
            return x_new, k + 1, journal, True
        if abs(x_new - x) < eps:
            return x_new, k + 1, journal, True
        x = x_new
    return x, max_iter, journal, False


def secant(f, x0, x1, eps, max_iter=100):
    journal = []
    a, b = x0, x1
    for k in range(max_iter):
        fa, fb = f(a), f(b)
        journal.append({"k": k, "x0": a, "x1": b, "f0": fa, "f1": fb})
        if abs(fb) < eps:
            return b, k + 1, journal
        denom = fb - fa
        if abs(denom) < 1e-300:
            return b, k + 1, journal
        x_new = b - fb * (b - a) / denom
        journal[-1]["x_new"] = x_new
        if abs(x_new - b) < eps:
            return x_new, k + 1, journal
        a, b = b, x_new
    return b, max_iter, journal


def plot_fn(f, xs, path, title, roots=None):
    ys = [f(x) for x in xs]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, ys, "b-", linewidth=1.2)
    ax.axhline(0, color="k", linewidth=0.8)
    if roots:
        for r in roots:
            ax.axvline(r, color="r", linestyle="--", alpha=0.5)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"график {path}")


def dump_newton(journal, limit=12):
    print("k\tx\tf(x)\tf'(x)\tшаг")
    for row in journal[:limit]:
        step = row.get("step", "")
        print(f"{row['k']}\t{row['x']:.8g}\t{row['f']:.8g}\t{row['fp']:.8g}\t{step}")


def dump_secant(journal, limit=12):
    print("k\tx0\tx1\tf(x0)\tf(x1)\tx_new")
    for row in journal[:limit]:
        xnew = row.get("x_new", "")
        print(
            f"{row['k']}\t{row['x0']:.8g}\t{row['x1']:.8g}\t"
            f"{row['f0']:.8g}\t{row['f1']:.8g}\t{xnew}"
        )


def task1():
    print("=" * 70)
    print("Задача 1. x^3 - 2x - 5")
    eps = 1e-10

    def f(x):
        return x**3 - 2 * x - 5

    def df(x):
        return 3 * x**2 - 2

    print("f(2) =", f(2), "f(3) =", f(3))
    plot_fn(f, [i * 0.05 - 1 for i in range(81)], SHOTS / "dz9_task1.png", "f(x)=x^3-2x-5")
    a, b = 2.0, 3.0
    rb, nb, jb = bisection(f, a, b, eps)
    xn, nn, jn, okn = newton(f, df, a, eps)
    xs, ns, js = secant(f, a, b, eps)
    print("журнал Ньютон")
    dump_newton(jn)
    print("журнал секущие")
    dump_secant(js)
    rows = [
        ("Бисекция", f"{rb:.12g}", nb),
        ("Секущие", f"{xs:.12g}", ns),
        ("Ньютон", f"{xn:.12g}", nn),
    ]
    print_table(("Метод", "Корень", "Итераций"), rows)
    ratio = nb / nn if nn else float("inf")
    diff = abs(rb - xn)
    print(
        f"Ньютон быстрее бисекции в {ratio:.1f} раз по числу итераций. "
        f"|x_бис - x_ньют| = {diff:.2e}, корни совпадают до 1e-10."
    )
    print()


def task2():
    print("=" * 70)
    print("Задача 2. x^3 - 2x + 2")
    eps = 1e-10

    def f(x):
        return x**3 - 2 * x + 2

    def df(x):
        return 3 * x**2 - 2

    plot_fn(f, [i * 0.1 - 3 for i in range(61)], SHOTS / "dz9_task2.png", "f(x)=x^3-2x+2")
    x0_bad, n0, j0, ok0 = newton(f, df, 0.0, eps, max_iter=30)
    print("Ньютон x0=0, журнал")
    dump_newton(j0, 15)
    xn, nn, jn, okn = newton(f, df, -2.0, eps)
    xs, ns, js = secant(f, -2.0, -1.0, eps)
    rb, nb, _ = bisection(f, -2.0, -1.0, eps)
    rows = [
        ("Ньютон", "0", f"{x0_bad:.12g}" if ok0 else "нет сходимости", n0),
        ("Ньютон", "-2", f"{xn:.12g}", nn),
        ("Секущие", "-2, -1", f"{xs:.12g}", ns),
        ("Бисекция", "[-2, -1]", f"{rb:.12g}", nb),
    ]
    print_table(("Метод", "Старт", "Корень", "Итераций"), rows)
    print(
        "При x0=0 метод осциллирует между 0 и 1: f'(0)=-2, шаг выбрасывает в 1, оттуда обратно. "
        "Корень не достигается, хотя производная ненулевая, ломается монотонность окрестности."
    )
    print()


def task3():
    print("=" * 70)
    print("Задача 3. cos(x) - kx = 0")
    eps = 1e-10

    def make(k):
        def f(x):
            return math.cos(x) - k * x

        def df(x):
            return -math.sin(x) - k

        return f, df

    f, df = make(0.5)
    print("k=0.5 f(0)", f(0), "f(2)", f(2))
    rb, nb, _ = bisection(f, 0.0, 2.0, eps)
    xn, nn, _, _ = newton(f, df, 0.5, eps)
    xs, ns, _ = secant(f, 0.0, 2.0, eps)
    print(f"бисекция {rb:.12g} за {nb} ит")
    print(f"ньютон {xn:.12g} за {nn} ит")
    print(f"секущие {xs:.12g} за {ns} ит")

    rows_k = []
    for k in (0.5, 1, 2, 5):
        fk, dfk = make(k)
        xk, nk, _, _ = newton(fk, dfk, 0.5 if k == 0.5 else 0.3, eps)
        rows_k.append((k, f"{xk:.12g}", nk))
    print_table(("k", "Корень", "Итераций Ньютона"), rows_k)

    f05, df05 = make(0.5)
    x_ref, _, _, _ = newton(f05, df05, 0.5, 1e-14, max_iter=50)
    rows_eps = []
    for ep in (1e-4, 1e-8, 1e-12):
        xk, nk, _, _ = newton(f05, df05, 0.5, ep)
        err = abs(xk - x_ref)
        rows_eps.append((f"{ep:.0e}", nk, f"{err:.2e}"))
    print_table(("eps", "Итераций", "Фактическая ошибка"), rows_eps)
    print(
        "С ростом k корень сдвигается, итераций чуть меняется. При ужесточении eps итераций +1..2 "
        "на каждые два знака, что похоже на квадратичную сходимость Ньютона."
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
        print("dz9 Ньютон и секущие")
        print()
        task1()
        task2()
        task3()
        print(f"отчет {OUT}")
    finally:
        sys.stdout = original
        log.close()


if __name__ == "__main__":
    main()