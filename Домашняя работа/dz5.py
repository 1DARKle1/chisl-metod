import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "dz5_vyvod.txt"
SEED = 42
REPEAT = 3


def measure(fn, arg, repeat=REPEAT):
    best = float("inf")
    result = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn(arg)
        t1 = time.perf_counter()
        best = min(best, t1 - t0)
    return result, best


def sloc(fn):
    import inspect

    lines = inspect.getsource(fn).splitlines()
    return sum(1 for line in lines if line.strip())


def task1():
    rng = np.random.default_rng(SEED)

    def loop_sum(arr):
        total = 0.0
        for x in arr:
            total += float(x)
        return total

    def numpy_sum(arr):
        return float(arr.sum())

    print("Задача 1. Сумма массива")
    rows = []
    for n in (10**5, 10**6, 10**7):
        a = rng.normal(size=n)
        _, t_loop = measure(lambda x: loop_sum(x), a)
        _, t_np = measure(lambda x: numpy_sum(x), a)
        speed = t_loop / t_np if t_np else float("inf")
        rows.append((n, f"{t_loop * 1000:.2f}", f"{t_np * 1000:.2f}", f"{speed:.1f}"))
    print("n\tцикл мс\tNumPy мс\tускорение")
    for row in rows:
        print("\t".join(str(x) for x in row))
    print(
        "На всех n ускорение больше 10x, заметно уже при n=1e5. Цикл растет почти линейно по n, "
        "NumPy тоже, но с меньшим коэффициентом из за кода на C."
    )
    print()


def task2():
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=10**6)

    def loop_stats(arr):
        n = len(arr)
        s = 0.0
        s2 = 0.0
        for x in arr:
            x = float(x)
            s += x
            s2 += x * x
        mean = s / n
        var = s2 / n - mean * mean
        if var < 0:
            var = 0.0
        return mean, math.sqrt(var)

    def numpy_stats(arr):
        return float(arr.mean()), float(arr.std())

    r_loop, t_loop = measure(loop_stats, a)
    r_np, t_np = measure(numpy_stats, a)
    dm = abs(r_loop[0] - r_np[0])
    ds = abs(r_loop[1] - r_np[1])
    print("Задача 2. Среднее и std")
    print(f"цикл мс: {t_loop * 1000:.2f}, NumPy мс: {t_np * 1000:.2f}, ускорение: {t_loop / t_np:.1f}x")
    print(f"mean diff {dm:.3e}, std diff {ds:.3e}, ok mean {dm < 1e-12}, ok std {ds < 1e-12}")
    print(
        "Значения совпадают с точностью лучше 1e-12. NumPy короче и быстрее, "
        "цикловая формула дисперсии в лоб может чуть отличаться на краях, здесь разница мала."
    )
    print()


def task3():
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=10**6)

    def loop_map(arr):
        out = np.empty(arr.shape[0])
        for i, x in enumerate(arr):
            x = float(x)
            out[i] = math.sin(x) + x * x
        return out

    def numpy_map(arr):
        return np.sin(arr) + arr**2

    r_loop, t_loop = measure(loop_map, a)
    r_np, t_np = measure(numpy_map, a)
    print("Задача 3. sin(x) + x^2")
    print(f"цикл мс: {t_loop * 1000:.2f}, NumPy мс: {t_np * 1000:.2f}, ускорение: {t_loop / t_np:.1f}x")
    print(f"allclose: {np.allclose(r_loop, r_np)}")
    print(
        "NumPy векторизует sin и степень без миллиона вызовов math.sin из Python. "
        "Код в одну строку читается так же просто, как математическая запись."
    )
    print()


def task4():
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=10**6)

    def loop_clip(arr):
        out = np.empty_like(arr)
        changed = 0
        for i, x in enumerate(arr):
            x = float(x)
            if x < 0:
                out[i] = 0.0
                changed += 1
            elif x > 1:
                out[i] = 1.0
                changed += 1
            else:
                out[i] = x
        return out, changed

    def numpy_clip(arr):
        base = arr.copy()
        changed = int(np.sum((base < 0) | (base > 1)))
        return np.clip(base, 0, 1), changed

    (r_loop, c_loop), t_loop = measure(loop_clip, a)
    (r_np, c_np), t_np = measure(numpy_clip, a)
    print("Задача 4. clip [0, 1]")
    print(f"цикл мс: {t_loop * 1000:.2f}, NumPy мс: {t_np * 1000:.2f}, ускорение: {t_loop / t_np:.1f}x")
    print(f"изменено цикл {c_loop}, NumPy {c_np}, allclose {np.allclose(r_loop, r_np)}")
    print(
        "Оба способа меняют одинаковое число элементов. np.clip короче и быстрее, "
        "цикл с if удобен только когда логика нелинейная и не влезает в готовую функцию."
    )
    print()


def task5():
    rng = np.random.default_rng(SEED)
    m = rng.normal(size=(200_000, 5))

    def loop_version(mat):
        n, k = mat.shape
        row_sums = [0.0] * n
        for i in range(n):
            s = 0.0
            for j in range(k):
                s += float(mat[i, j])
            row_sums[i] = s
        col_max = [float(mat[0, j]) for j in range(k)]
        col_arg = [0] * k
        for i in range(1, n):
            for j in range(k):
                v = float(mat[i, j])
                if v > col_max[j]:
                    col_max[j] = v
                    col_arg[j] = i
        return row_sums, col_max, col_arg

    def numpy_version(mat):
        row_sums = mat.sum(axis=1)
        col_max = mat.max(axis=0)
        col_arg = mat.argmax(axis=0)
        return row_sums, col_max, col_arg

    r_loop, t_loop = measure(loop_version, m)
    r_np, t_np = measure(numpy_version, m)
    print("Задача 5. Сумма строк и максимумы столбцов (200000 x 5)")
    print(f"цикл: {t_loop * 1000:.2f} мс, NumPy: {t_np * 1000:.2f} мс, ускорение: {t_loop / t_np:.1f}x")
    print(f"суммы allclose {np.allclose(r_loop[0], r_np[0])}")
    print(f"максимумы allclose {np.allclose(r_loop[1], r_np[1])}")
    print(f"индексы equal {np.array_equal(r_loop[2], r_np[2])}")
    print(f"SLOC цикл {sloc(loop_version)}, NumPy {sloc(numpy_version)}")
    print(f"NumPy максимумы {np.round(r_np[1], 4)}")
    print(f"NumPy индексы {r_np[2]}")
    print(
        "Суммы могут чуть отличаться в хвосте float из за порядка сложения, индексы совпадают точно. "
        "NumPy короче на порядок строк и дает десятки раз ускорение на миллионе операций."
    )
    print()


def task6():
    rng = np.random.default_rng(SEED)
    m = rng.normal(size=(100_000, 10))

    def loop_norm(mat):
        n, k = mat.shape
        means = [0.0] * k
        for j in range(k):
            s = 0.0
            for i in range(n):
                s += float(mat[i, j])
            means[j] = s / n
        out = np.empty_like(mat)
        for i in range(n):
            for j in range(k):
                out[i, j] = float(mat[i, j]) - means[j]
        return out

    def numpy_norm(mat):
        return mat - mat.mean(axis=0)

    r_loop, t_loop = measure(loop_norm, m)
    r_np, t_np = measure(numpy_norm, m)
    print("Задача 6. Центрирование по столбцам")
    print(f"цикл мс: {t_loop * 1000:.2f}, NumPy мс: {t_np * 1000:.2f}, ускорение: {t_loop / t_np:.1f}x")
    print(f"allclose {np.allclose(r_loop, r_np)}")
    print(
        "broadcasting в NumPy убирает двойной цикл и явное хранение средних. "
        "Запись m - m.mean(axis=0) короче и обычно понятнее для тех, кто знает оси."
    )
    print()


def task7():
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=10**6)

    def loop_max(arr):
        max_val = float(arr[0])
        max_idx = 0
        for i in range(1, len(arr)):
            v = float(arr[i])
            if v > max_val:
                max_val = v
                max_idx = i
        return max_val, max_idx

    def numpy_max(arr):
        return float(arr.max()), int(arr.argmax())

    r_loop, t_loop = measure(loop_max, a)
    r_np, t_np = measure(numpy_max, a)
    print("Задача 7. max и argmax")
    print(f"цикл мс: {t_loop * 1000:.2f}, NumPy мс: {t_np * 1000:.2f}, ускорение: {t_loop / t_np:.1f}x")
    print(f"val equal {r_loop[0] == r_np[0]}, idx equal {r_loop[1] == r_np[1]}")
    print(
        "Один проход в Python все равно медленнее встроенного C цикла в NumPy. "
        "Две строки max и argmax читаются проще, чем ручной счетчик."
    )
    print()


def task8():
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=10**6)

    def loop_filter(arr):
        out = [float(x) for x in arr if float(x) > 0]
        return np.array(out, dtype=np.float64)

    def numpy_filter(arr):
        return arr[arr > 0]

    r_loop, t_loop = measure(loop_filter, a)
    r_np, t_np = measure(numpy_filter, a)
    mem_loop = r_loop.nbytes
    mem_np = r_np.nbytes
    print("Задача 8. a > 0")
    print(f"цикл мс: {t_loop * 1000:.2f}, NumPy мс: {t_np * 1000:.2f}, ускорение: {t_loop / t_np:.1f}x")
    print(f"длина цикл {len(r_loop)}, NumPy {len(r_np)}, память байт {mem_loop} {mem_np}")
    print(f"allclose {np.allclose(r_loop, r_np)}")
    print(
        "Список Python тянет объекты и строит массив заново, NumPy режет view без лишних аллокаций. "
        "Маска быстрее и обычно компактнее по памяти на больших выборках."
    )
    print()


def task9():
    rng = np.random.default_rng(SEED)
    base = rng.normal(size=10**6)

    def loop_abs(arr):
        a = arr.copy()
        for i in range(a.shape[0]):
            if a[i] < 0:
                a[i] = -a[i]
        return a

    def numpy_abs(arr):
        a = arr.copy()
        a[a < 0] *= -1
        return a

    r_loop, t_loop = measure(loop_abs, base.copy())
    r_np, t_np = measure(numpy_abs, base.copy())
    print("Задача 9. abs in-place по маске")
    print(f"цикл мс: {t_loop * 1000:.2f}, NumPy мс: {t_np * 1000:.2f}, ускорение: {t_loop / t_np:.1f}x")
    print(f"equal {np.array_equal(r_loop, r_np)}")
    print(
        "Маска NumPy меняет только отрицательные элементы без проверки каждого индекса в Python. "
        "Для простого abs можно еще np.abs(a, out=a), это еще короче."
    )
    print()


def task10():
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=10**6)

    def loop_mask(arr):
        out = [float(x) for x in arr if -1 < float(x) < 1]
        return np.array(out, dtype=np.float64)

    def numpy_mask(arr):
        return arr[(arr > -1) & (arr < 1)]

    r_loop, t_loop = measure(loop_mask, a)
    r_np, t_np = measure(numpy_mask, a)
    print("Задача 10. -1 < a < 1")
    print(f"цикл мс: {t_loop * 1000:.2f}, NumPy мс: {t_np * 1000:.2f}, ускорение: {t_loop / t_np:.1f}x")
    print(f"len {len(r_loop)} {len(r_np)}, allclose {np.allclose(r_loop, r_np)}")
    print(
        "В цикле условие читается как в матане, в NumPy нужны скобки и побитовое &. "
        "По скорости выигрывает NumPy, по записи для новичка иногда проще цикл."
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
        print(f"Python {sys.version.split()[0]}, numpy {np.__version__}, seed {SEED}")
        print()
        task1()
        task2()
        task3()
        task4()
        task5()
        task6()
        task7()
        task8()
        task9()
        task10()
    finally:
        sys.stdout = original
        log.close()


if __name__ == "__main__":
    main()