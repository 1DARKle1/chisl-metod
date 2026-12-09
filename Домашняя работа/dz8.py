import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SHOTS = HERE / "Изображения"
OUT = HERE / "dz8_vyvod.txt"
SHOTS.mkdir(exist_ok=True)


def bisection(f, a, b, eps, max_iter=300):
    fa, fb = f(a), f(b)
    if fa == 0:
        return a, 0, [{"k": 0, "a": a, "b": b, "c": a, "fc": fa, "width": b - a}]
    if fb == 0:
        return b, 0, [{"k": 0, "a": a, "b": b, "c": b, "fc": fb, "width": b - a}]
    if fa * fb > 0:
        raise ValueError("нет смены знака")
    journal = []
    for k in range(max_iter):
        c = 0.5 * (a + b)
        fc = f(c)
        width = b - a
        journal.append({"k": k, "a": a, "b": b, "c": c, "fc": fc, "width": width})
        if width < eps:
            return c, k + 1, journal
        if fc == 0:
            return c, k + 1, journal
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    c = 0.5 * (a + b)
    return c, max_iter, journal


def print_table(headers, rows):
    cells = [[str(h) for h in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for i, row in enumerate(cells):
        print(" | ".join(row[j].ljust(widths[j]) for j in range(len(headers))))
        if i == 0:
            print("-+-".join("-" * w for w in widths))


def dump_journal(journal):
    print_table(
        ("k", "a", "b", "c", "f(c)", "b-a"),
        [
            (
                r["k"],
                f"{r['a']:.10g}",
                f"{r['b']:.10g}",
                f"{r['c']:.10g}",
                f"{r['fc']:.10g}",
                f"{r['width']:.10g}",
            )
            for r in journal
        ],
    )


def first_width_below(journal, eps):
    for r in journal:
        if r["width"] < eps:
            return r["k"]
    return None


def task1():
    print("=" * 70)
    print("Задача 1. x^3 - 2x - 5")
    eps = 1e-6

    def f(x):
        return x**3 - 2 * x - 5

    print("f(2) =", f(2), "f(3) =", f(3))
    root, iters, journal = bisection(f, 2.0, 3.0, eps)
    dump_journal(journal)
    print("корень", root, "|f(root)|", abs(f(root)), "итераций", iters)
    k_eps = first_width_below(journal, eps)
    theory = math.log2((3 - 2) / eps)
    print(
        f"интервал < eps на итерации k={k_eps}. "
        f"log2(1/eps)={theory:.3f}, факт итераций {iters}."
    )
    print()


def task2():
    print("=" * 70)
    print("Задача 2. x^3 - 4x")

    def f(x):
        return x**3 - 4 * x

    xs = [i * 0.25 - 3 for i in range(25)]
    ys = [f(x) for x in xs]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, ys, "b-")
    ax.axhline(0, color="k", linewidth=0.8)
    for r in (-2, 0, 2):
        ax.axvline(r, color="r", linestyle="--", alpha=0.4)
    ax.set_title("f(x)=x^3-4x")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = SHOTS / "dz8_task2.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"график {path}")

    ints = [(-3.0, -1.5), (-1.0, 0.3), (1.5, 3.0)]
    analytic = [-2.0, 0.0, 2.0]
    rows = []
    iters_list = []
    for (a, b), exact in zip(ints, analytic):
        r, n, _ = bisection(f, a, b, 1e-8)
        rows.append((f"[{a}, {b}]", f"{r:.12g}", exact, f"{abs(r - exact):.2e}", n))
        iters_list.append(n)
    print_table(("интервал", "корень числ", "корень аналит", "|d|", "итераций"), rows)
    try:
        rw, nw, _ = bisection(f, -3.0, 3.0, 1e-8)
        print(f"бисекция на [-3, 3] целиком: корень {rw:.12g}, итераций {nw}")
    except ValueError as exc:
        print("[-3, 3]", exc)
    same = len(set(iters_list)) == 1
    print(
        f"итерации на трех интервалах одинаковые: {same} (длина отрезка и eps те же). "
        "На [-3, 3] найдется один из корней, куда сжимается отрезок по знаку f."
    )
    print()


def task3():
    print("=" * 70)
    print("Задача 3. exp(x) - 3x")

    def f(x):
        return math.exp(x) - 3 * x

    print("f(0) =", f(0), "f(1) =", f(1))
    eps_list = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
    rows = []
    iters = []
    for eps in eps_list:
        r, n, journal = bisection(f, 0.0, 1.0, eps)
        final_w = journal[-1]["width"] if journal else 0.0
        rows.append((f"{eps:.0e}", n, f"{final_w:.2e}", f"{abs(f(r)):.2e}"))
        iters.append(n)
    print_table(("eps", "итераций", "длина интервала", "|f(корень)|"), rows)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogx(eps_list, iters, "o-")
    ax.set_xlabel("eps")
    ax.set_ylabel("итераций")
    ax.set_title("бисекция exp(x)-3x на [0,1]")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    path = SHOTS / "dz8_task3.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"график {path}")

    for eps in eps_list:
        n_fact = bisection(f, 0.0, 1.0, eps)[1]
        n_th = math.ceil(math.log2(1.0 / eps))
        print(f"eps={eps:.0e} факт {n_fact} теория n>={n_th}")
    print(
        "Два порядка точнее добавляют около 6-7 итераций (log2(100)). Метод гарантированно "
        "сходится, но дает только линейную скорость по числу верных знаков."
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
        print("dz8 бисекция")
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