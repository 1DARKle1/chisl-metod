import math


def f(x):
    return math.exp(x) - 3 * x


def localize_roots(f, x_start, x_end, step=1.0):
    intervals = []
    x = x_start
    while x < x_end:
        x_next = round(min(x + step, x_end), 10)
        if f(x) * f(x_next) < 0:
            intervals.append((x, x_next))
        x = x_next
    return intervals


def bisection(f, a, b, eps=1e-9, max_iter=200):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(
            f"Нет смены знака на [{a}, {b}]: f(a)={fa:.4f}, f(b)={fb:.4f}"
        )

    journal = []
    for k in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        length = b - a
        journal.append({
            "iter": k,
            "a": a,
            "b": b,
            "c": c,
            "f(c)": fc,
            "length": length,
        })

        if fc == 0:
            return c, journal, "f_zero"
        if length < eps:
            return c, journal, "ok"

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    return c, journal, "max_iter"


def print_journal(journal, title=""):
    if title:
        print(f"\n=== {title} ===")
    print(f"{'k':>3} | {'a':>12} | {'b':>12} | {'c':>12} | {'f(c)':>14} | {'b-a':>10}")
    print("-" * 80)
    for row in journal:
        print(
            f"{row['iter']:>3} | {row['a']:>12.6f} | {row['b']:>12.6f} | "
            f"{row['c']:>12.6f} | {row['f(c)']:>14.3e} | {row['length']:>10.2e}"
        )


# 1. Локализация корней на [0, 2]
print("=== 1. Локализация корней f(x) = e^x - 3x на [0, 2] ===")
for x in [0.0, 0.5, 1.0, 1.5, 2.0]:
    print(f"x = {x:.1f} -> f(x) = {f(x):.4f}")

intervals = localize_roots(f, 0.0, 2.0, step=1.0)
print("Найденные интервалы (f(a)*f(b) < 0):", intervals)

# 2. Одна итерация и полный расчет бисекцией для каждого интервала
print("\n=== 2. Метод половинного деления ===")
for a, b in intervals:
    c1, j1, s1 = bisection(f, a, b, eps=1e-9, max_iter=1)
    print_journal(j1, f"1 итерация на [{a}, {b}]")

    root, j_full, status = bisection(f, a, b, eps=1e-9)
    print(
        f"Точный корень на [{a}, {b}]: {root:.12f}, "
        f"f(root) = {f(root):.3e}, итераций: {len(j_full)}, статус: {status}"
    )

    # 3. Округление до 3 знаков и погрешности округления
    root_round = round(root, 3)
    abs_err = abs(root - root_round)
    rel_err = abs_err / abs(root)
    print(
        f"Округление до 3 знаков: {root_round:.3f} | "
        f"абс. погрешность = {abs_err:.7f} | отн. погрешность = {rel_err:.6%}"
    )

# 4. Влияние слишком широкого интервала [0, 2]
print("\n=== 4. Влияние ширины интервала ===")
try:
    bisection(f, 0.0, 2.0, eps=1e-9)
except ValueError as e:
    print("Ошибка на [0, 2]:", e)

eps_test = 1e-3
for width in [1, 2, 10, 100, 1000]:
    n = math.ceil(math.log2(width / eps_test))
    print(f"Ширина = {width:>4}, eps = {eps_test} -> нужно итераций: {n}")
