import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "dz10_vyvod.txt"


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


def show_matrix(M):
    for row in np.asarray(M, dtype=float):
        print(" ".join(f"{v:12.6g}" for v in row))


def nice(value):
    value = float(value)
    if abs(value - round(value)) < 1e-8 * max(1.0, abs(value)):
        return str(int(round(value)))
    return f"{value:.6g}"


def gauss_solve(A, b, pivoting=True):
    aug = np.column_stack([np.array(A, dtype=float), np.array(b, dtype=float)])
    n = aug.shape[0]
    swaps = 0
    stages = [("старт", aug.copy(), None)]
    for k in range(n):
        pivot_row = k
        if pivoting:
            pivot_row = k + int(np.argmax(np.abs(aug[k:, k])))
            if pivot_row != k:
                aug[[k, pivot_row]] = aug[[pivot_row, k]]
                swaps += 1
        pivot = float(aug[k, k])
        if abs(pivot) < 1e-14:
            raise ZeroDivisionError(f"нулевой ведущий элемент на шаге {k}")
        for i in range(k + 1, n):
            factor = aug[i, k] / pivot
            aug[i, k:] = aug[i, k:] - factor * aug[k, k:]
        note = f"шаг {k + 1}, ведущий {pivot:.6g}"
        if pivoting and pivot_row != k:
            note += f", обмен строк {k + 1} и {pivot_row + 1}"
        stages.append((note, aug.copy(), pivot))
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (aug[i, -1] - aug[i, i + 1 : n] @ x[i + 1 :]) / aug[i, i]
    return x, swaps, stages


def residual(A, x, b):
    return float(np.max(np.abs(np.asarray(A, dtype=float) @ x - np.asarray(b, dtype=float))))


def describe(A):
    A = np.asarray(A, dtype=float)
    det = float(np.linalg.det(A))
    rank = int(np.linalg.matrix_rank(A))
    cond = float(np.linalg.cond(A))
    return det, rank, cond


def dominance_table(A):
    A = np.asarray(A, dtype=float)
    rows = []
    ok_all = True
    for i in range(A.shape[0]):
        diag = abs(A[i, i])
        others = float(np.sum(np.abs(A[i])) - diag)
        ok = diag > others
        ok_all = ok_all and ok
        rows.append((i + 1, f"{diag:.6g}", f"{others:.6g}", "да" if ok else "нет"))
    return rows, ok_all


def run_variant(name, A, b, pivoting):
    x, swaps, stages = gauss_solve(A, b, pivoting=pivoting)
    ref = np.linalg.solve(np.asarray(A, dtype=float), np.asarray(b, dtype=float))
    err = float(np.max(np.abs(x - ref)))
    print(f"{name}, pivoting={pivoting}")
    for title, matrix, _pivot in stages:
        print(title)
        show_matrix(matrix)
    print(f"решение {np.array2string(x, precision=10, suppress_small=True)}")
    print(f"numpy {np.array2string(ref, precision=10, suppress_small=True)}")
    print(f"перестановок {swaps}, max |x - numpy| = {err:.3e}, невязка {residual(A, x, b):.3e}")
    same = "да" if np.allclose(x, ref, rtol=1e-8, atol=1e-8) else "нет"
    return x, swaps, err, same


def practice():
    section("Примеры отработки")
    A = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([9.0, 7.0])
    x, swaps, _stages = gauss_solve(A, b, pivoting=True)
    ref = np.linalg.solve(A, b)
    print("система 4x + y = 9, x + 3y = 7")
    print(f"Гаусс с pivoting {x}, numpy {ref}, перестановок {swaps}")
    print(f"совпало {np.allclose(x, ref)}, невязка {residual(A, x, b):.3e}")
    singular = np.array([[1.0, 2.0], [2.0, 4.0]])
    det, rank, cond = describe(singular)
    print(f"вырожденная [[1, 2], [2, 4]]: det {det:.3e}, rank {rank}, cond {cond:.3e}")


def task1():
    section("Задача 1. Перестановка строк и pivoting")
    A = np.array(
        [
            [2.0, 4.0, -2.0],
            [1.0, 3.0, 1.0],
            [3.0, 5.0, -3.0],
        ]
    )
    b = np.array([2.0, 7.0, 1.0])
    print("расширенная матрица [A|b]")
    show_matrix(np.column_stack([A, b]))
    det, rank, cond = describe(A)
    print(f"det = {nice(det)}, rank = {rank}, cond = {cond:.6g}")
    print(f"матрица невырождена: {rank == A.shape[0] and abs(det) > 1e-10}")
    print()
    x0, s0, e0, same0 = run_variant("без pivoting", A, b, False)
    print()
    x1, s1, e1, same1 = run_variant("с pivoting", A, b, True)
    print()
    print_table(
        ("вариант", "решение", "совпадает с NumPy", "перестановок"),
        [
            ("без pivoting", np.array2string(x0, precision=6), same0, s0),
            ("с pivoting", np.array2string(x1, precision=6), same1, s1),
        ],
    )
    print("проверка подстановкой, max |Ax - b|")
    print(f"без pivoting {residual(A, x0, b):.3e}, с pivoting {residual(A, x1, b):.3e}")
    print(
        "Pivoting срабатывает уже на первом шаге: в первом столбце максимум модуля "
        "стоит в третьей строке, |a31| = 3 больше |a11| = 2, поэтому строки меняются. "
        "Деление на a11 = 2 тоже доводит эту систему до того же ответа [-1, 2, 2], "
        "потому что ведущий элемент не нулевой и cond около 41. На матрице с почти "
        "нулевым a11 такой шаг потерял бы верные цифры, а выбор a31 = 3 этого избегает."
    )


def task2():
    section("Задача 2. Диагональное преобладание")
    print(
        "В тексте сказано про одну матрицу и разные правые части. "
        "В формулах матрицы разные, а b один и тот же: столбцы B идут в обратном порядке относительно A."
    )
    systems = {
        "A": (
            np.array([[10.0, 2.0, 1.0], [1.0, 8.0, 2.0], [2.0, 1.0, 12.0]]),
            np.array([13.0, 11.0, 15.0]),
        ),
        "B": (
            np.array([[1.0, 2.0, 10.0], [2.0, 8.0, 1.0], [12.0, 1.0, 2.0]]),
            np.array([13.0, 11.0, 15.0]),
        ),
    }
    summary = []
    for name, (A, b) in systems.items():
        print()
        print(f"Система {name}")
        rows, ok_all = dominance_table(A)
        print_table(("строка", "|a_ii|", "сумма остальных", "преобладание"), rows)
        det, rank, cond = describe(A)
        print(f"det = {nice(det)}, rank = {rank}, cond = {cond:.6g}")
        print(f"первый столбец {A[:, 0]}, |a11| = {abs(A[0, 0])}, max = {np.max(np.abs(A[:, 0]))}")
        x0, s0, e0, _same0 = run_variant(f"{name} без pivoting", A, b, False)
        print()
        x1, s1, e1, _same1 = run_variant(f"{name} с pivoting", A, b, True)
        summary.append(
            (
                name,
                "да" if ok_all else "нет",
                nice(det),
                f"{cond:.4g}",
                f"{e0:.3e}",
                f"{e1:.3e}",
                s0,
                s1,
            )
        )
    print()
    print_table(
        ("система", "преобладание", "det", "cond", "ошибка без pivoting", "ошибка с pivoting"),
        [row[:6] for row in summary],
    )
    A = systems["A"][0]
    B = systems["B"][0]
    print(f"B совпадает с A при обратном порядке столбцов: {np.allclose(B, A[:, ::-1])}")
    print(
        "Строгое диагональное преобладание в A означает, что диагональный элемент уже "
        "больше суммы остальных в строке, поэтому без pivoting ведущий элемент не мал "
        "и прямой ход устойчив. В B преобладания нет: на первом шаге a11 = 1, хотя в "
        "столбце есть 12, и множитель равен 12. Pivoting меняет строки и берет 12. "
        "Оба cond около 1.9, потому что B отличается от A только перестановкой столбцов, "
        "и pivoting cond не уменьшает. На этой матрице ошибка и так на уровне 1e-15, "
        "так что численно ответы совпали, но малый ведущий элемент опасен на более крупной системе."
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
        print(f"dz10 метод Гаусса, numpy {np.__version__}")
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
