import sys
from itertools import permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "dz11_vyvod.txt"
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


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


def dominance_rows(A):
    A = np.asarray(A, dtype=float)
    rows = []
    for i in range(A.shape[0]):
        diag = float(abs(A[i, i]))
        others = float(np.sum(np.abs(A[i])) - diag)
        if diag > others:
            kind = "строгое"
        elif diag == others:
            kind = "равенство"
        else:
            kind = "нет"
        rows.append((i + 1, diag, others, kind))
    return rows


def jacobi_radius(A):
    A = np.asarray(A, dtype=float)
    diag = np.diag(A)
    iteration = np.eye(len(diag)) - A / diag[:, None]
    return float(np.max(np.abs(np.linalg.eigvals(iteration))))


def jacobi(A, b, eps, max_iter, x0=None):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    n = b.shape[0]
    diag = np.diag(A).copy()
    if np.any(np.abs(diag) < 1e-15):
        raise ZeroDivisionError("на диагонали есть нуль")
    off = A.copy()
    np.fill_diagonal(off, 0.0)
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).copy()
    journal = []
    status = "не сошелся"
    for k in range(1, max_iter + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            x_new = (b - off @ x) / diag
            step = float(np.max(np.abs(x_new - x)))
            res = float(np.max(np.abs(A @ x_new - b)))
        if not np.isfinite(step) or not np.isfinite(res):
            status = "расходится"
            break
        journal.append((k, step, res))
        x = x_new
        if step > 1e150 or res > 1e150:
            status = "расходится"
            break
        if step < eps:
            status = "сошелся"
            break
    else:
        status = "не сошелся"
    return x, journal[-1][0], status, journal


def print_journal(journal, head=6, tail=4):
    def line(item):
        k, step, res = item
        return (k, f"{step:.6e}", f"{res:.6e}")

    if len(journal) <= head + tail:
        rows = [line(item) for item in journal]
    else:
        rows = [line(item) for item in journal[:head]]
        rows.append(("...", "...", "..."))
        rows.extend(line(item) for item in journal[-tail:])
    print_table(("k", "шаг", "невязка"), rows)


def poisson_system(n, source=1.0):
    h = 1.0 / (n + 1)
    diag = 2.0 / h**2
    off = -1.0 / h**2
    A = np.zeros((n, n))
    idx = np.arange(n)
    A[idx, idx] = diag
    A[idx[:-1], idx[:-1] + 1] = off
    A[idx[1:], idx[1:] - 1] = off
    b = np.full(n, float(source))
    nodes = h * np.arange(1, n + 1)
    exact = nodes * (1.0 - nodes) / 2.0
    return A, b, nodes, exact, h


def plot_solution(path, nodes, exact, approx, journal, title):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    axes[0].plot(nodes, exact, "k-", linewidth=1.8, label="точное")
    axes[0].plot(nodes, approx, "o", markersize=3.5, label="Якоби")
    axes[0].set_title("решение в узлах")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("u")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()
    ks = np.array([item[0] for item in journal], dtype=float)
    res = np.array([item[2] for item in journal], dtype=float)
    step = np.array([item[1] for item in journal], dtype=float)
    mask = np.isfinite(res) & (res > 0) & np.isfinite(step) & (step > 0)
    axes[1].semilogy(ks[mask], res[mask], label="невязка")
    axes[1].semilogy(ks[mask], step[mask], label="шаг")
    axes[1].set_title("невязка и шаг")
    axes[1].set_xlabel("итерация")
    axes[1].set_ylabel("норма inf")
    axes[1].grid(True, which="both", alpha=0.35)
    axes[1].legend()
    fig.suptitle(title)
    save_fig(fig, path)


def plot_residual(path, series, title):
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for label, journal in series:
        ks = np.array([item[0] for item in journal], dtype=float)
        res = np.array([item[2] for item in journal], dtype=float)
        mask = np.isfinite(res) & (res > 0) & (res < 1e16)
        ax.semilogy(ks[mask], res[mask], label=label)
    ax.set_title(title)
    ax.set_xlabel("итерация")
    ax.set_ylabel("невязка, норма inf")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend()
    save_fig(fig, path)


def practice():
    section("Примеры отработки")
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([9.0, 7.0])
    rows = dominance_rows(A)
    print_table(
        ("строка", "|a_ii|", "сумма остальных", "преобладание"),
        [(i, f"{d:.4g}", f"{s:.4g}", kind) for i, d, s, kind in rows],
    )
    x, iters, status, journal = jacobi(A, b, 1e-10, 100)
    ref = np.linalg.solve(A, b)
    print(f"статус {status}, итераций {iters}, rho = {jacobi_radius(A):.4f}")
    print(f"Якоби {x}, numpy {ref}, max |разность| {np.max(np.abs(x - ref)):.3e}")
    print_journal(journal)


def task1():
    section("Задача 1. Уравнение Пуассона")
    print("Уравнение -u'' = 1 на (0, 1), u(0) = u(1) = 0.")
    print("Сетка h = 1/(n+1), диагональ 2/h^2, соседние диагонали -1/h^2, b = 1.")
    summary = []
    for n in (20, 50):
        print()
        print(f"n = {n}")
        A, b, nodes, exact, h = poisson_system(n)
        off_count = int(np.count_nonzero(A) - n)
        print(f"h = {h:.6g}, ненулевых вне диагонали {off_count}, трехдиагональная {off_count == 2 * (n - 1)}")
        rows = dominance_rows(A)
        strict = sum(kind == "строгое" for _i, _d, _s, kind in rows)
        equal = sum(kind == "равенство" for _i, _d, _s, kind in rows)
        bad = sum(kind == "нет" for _i, _d, _s, kind in rows)
        print(f"строк со строгим преобладанием {strict}, с равенством {equal}, без преобладания {bad}")
        print("краевые и средняя строки:")
        sample = [rows[0], rows[n // 2], rows[-1]]
        print_table(
            ("строка", "|a_ii|", "сумма остальных", "преобладание"),
            [(i, f"{d:.6g}", f"{s:.6g}", kind) for i, d, s, kind in sample],
        )
        rho_num = jacobi_radius(A)
        rho_th = float(np.cos(np.pi / (n + 1)))
        print(f"rho Якоби = {rho_num:.6f}, cos(pi/(n+1)) = {rho_th:.6f}")
        x, iters, status, journal = jacobi(A, b, 1e-8, 200000)
        err = float(np.max(np.abs(x - exact)))
        print(f"статус {status}, итераций {iters}, max |u - u_точн| = {err:.3e}")
        print(f"невязка на выходе {journal[-1][2]:.3e}, шаг {journal[-1][1]:.3e}")
        print_journal(journal)
        plot_solution(
            HERE / f"task1_n{n}.png",
            nodes,
            exact,
            x,
            journal,
            f"Пуассон, n = {n}",
        )
        summary.append((n, iters, f"{err:.3e}", f"{rho_num:.4f}", status))
    print()
    print_table(("n", "итераций", "max ошибка", "rho", "статус"), summary)
    print(
        "Внутри отрезка |a_ii| равно сумме соседей, строгое преобладание только в первой и последней строках. "
        "Этого хватает для сходимости: rho = cos(pi/(n+1)) меньше 1. "
        "С ростом n rho ближе к единице, потому что доля краевых строк падает и матрица итераций слабее сжимает ошибку. "
        "Поэтому при n = 50 итераций заметно больше, чем при n = 20, хотя шаг сетки и правая часть те же по смыслу. "
        "Точное u = x(1-x)/2 на узлах почти совпадает с ответом Якоби: для квадрата разностная вторая производная точная."
    )


def task2():
    section("Задача 2. Начальное приближение и перестановка строк")
    A = np.array(
        [
            [1.0, 2.0, -3.0, 1.0],
            [4.0, -1.0, 1.0, 2.0],
            [2.0, 3.0, 1.0, -1.0],
            [1.0, -2.0, 3.0, 5.0],
        ]
    )
    b = np.array([5.0, 0.0, 10.0, 3.0])
    print("исходная матрица")
    rows = dominance_rows(A)
    print_table(
        ("строка", "|a_ii|", "сумма остальных", "преобладание"),
        [(i, f"{d:.4g}", f"{s:.4g}", kind) for i, d, s, kind in rows],
    )
    weak = [i for i, _d, _s, kind in rows if kind != "строгое"]
    print(f"без строгого преобладания строки {weak}")
    print(f"rho = {jacobi_radius(A):.4f}")
    print(
        "Ни одна строка не доминирует строго. Теорема о сходимости Якоби по диагональному "
        "преобладанию здесь ничего не гарантирует, а rho > 1, значит метод расходится."
    )

    print()
    print("Эксперимент 1. x0 = 0, eps = 1e-10, max_iter = 500")
    x1, iters1, status1, journal1 = jacobi(A, b, 1e-10, 500, np.zeros(4))
    print(f"статус {status1}, итераций {iters1}, последняя невязка {journal1[-1][2]:.3e}")
    print_journal(journal1)
    plot_residual(HERE / "task2_exp1.png", [("как есть", journal1)], "Эксперимент 1. Невязка без перестановки")

    order = [1, 0, 3, 2]
    A_swap = A[order]
    b_swap = b[order]
    print()
    print("Эксперимент 2. Обмен строк 1 с 2 и 3 с 4")
    rows_swap = dominance_rows(A_swap)
    print_table(
        ("строка", "|a_ii|", "сумма остальных", "преобладание"),
        [(i, f"{d:.4g}", f"{s:.4g}", kind) for i, d, s, kind in rows_swap],
    )
    print(f"rho после заданной перестановки = {jacobi_radius(A_swap):.4f}")
    x2, iters2, status2, journal2 = jacobi(A_swap, b_swap, 1e-10, 500, np.zeros(4))
    print(f"статус {status2}, итераций {iters2}, последняя невязка {journal2[-1][2]:.3e}")
    print_journal(journal2)
    plot_residual(
        HERE / "task2_exp2.png",
        [("строки 2,1,4,3", journal2)],
        "Эксперимент 2. Невязка после обмена 1-2 и 3-4",
    )
    print(
        "Заданная перестановка строгого преобладания не дает: в первой строке модули сравниваются "
        "как 4 и 4, в остальных диагональ меньше суммы. rho остается больше 1, Якоби снова расходится."
    )

    print()
    print("Поиск порядка строк с rho < 1")
    good_order = None
    good_rho = None
    for perm in permutations(range(4)):
        rho = jacobi_radius(A[list(perm)])
        if rho < 1.0:
            good_order = perm
            good_rho = rho
            break
    print(f"порядок строк (с 1) {[i + 1 for i in good_order]}, rho = {good_rho:.4f}")
    A_good = A[list(good_order)]
    b_good = b[list(good_order)]
    rows_good = dominance_rows(A_good)
    print_table(
        ("строка", "|a_ii|", "сумма остальных", "преобладание"),
        [(i, f"{d:.4g}", f"{s:.4g}", kind) for i, d, s, kind in rows_good],
    )
    ref = np.linalg.solve(A_good, b_good)
    starts = [
        ("нули", np.zeros(4)),
        ("единицы", np.ones(4)),
        ("случайный", np.random.default_rng(0).normal(size=4)),
    ]
    print()
    print("Эксперимент 3. Три начальных вектора на порядке с rho < 1")
    series = []
    table = []
    for name, x0 in starts:
        x, iters, status, journal = jacobi(A_good, b_good, 1e-10, 500, x0)
        err = float(np.max(np.abs(x - ref)))
        table.append((name, iters, status, f"{err:.3e}"))
        series.append((name, journal))
        print(f"{name}: x0 = {np.array2string(x0, precision=4)}")
    print_table(("x0", "итераций", "статус", "max |x - numpy|"), table)
    plot_residual(
        HERE / "task2_exp3.png",
        series,
        "Эксперимент 3. Невязка при разных x0",
    )
    counts = [row[1] for row in table]
    print(
        f"Число итераций {counts[0]}, {counts[1]} и {counts[2]} почти одно и то же. "
        "Скорость задает rho матрицы итераций, а не старт: после нескольких шагов ошибка убывает "
        "как rho^k, постоянный множитель от x0 на число итераций почти не влияет. "
        "Строгое диагональное преобладание - достаточное условие rho < 1, но не необходимое: "
        "найденный порядок строк его не имеет, а Якоби все равно сходится. "
        "Перестановка лечит систему только когда меняет rho, заданный обмен строк 1-2 и 3-4 rho не уменьшил ниже 1."
    )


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
        print(f"dz11 метод Якоби, numpy {np.__version__}")
        practice()
        task1()
        task2()
        print()
        print(f"отчет {OUT.name}")
    finally:
        sys.stdout = original
        log.close()


if __name__ == "__main__":
    main()
