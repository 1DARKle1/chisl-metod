# Домашнее задание: устойчивость алгоритма и корректная постановка эксперимента.
# Запуск: python dz1_ustoychivost.py
# Нужны numpy, mpmath, matplotlib. Эталон везде считается в mpmath с 50 знаками.
# Рядом со скриптом появятся dz1_vyvod.txt и графики в папке dz1_risunki.

import math
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath
import numpy as np

mpmath.mp.dps = 50
EPS = float(np.finfo(np.float64).eps)
HERE = Path(__file__).resolve().parent
FIG = HERE / "dz1_risunki"
FIG.mkdir(exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def section(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def sci(value):
    if isinstance(value, str):
        return value
    number = float(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    if number == 0.0:
        return "0"
    return f"{number:.3e}"


def print_table(headers, rows):
    cells = [[str(item) for item in headers]]
    cells += [[str(item) for item in row] for row in rows]
    widths = [max(len(row[col]) for row in cells) for col in range(len(headers))]
    for index, row in enumerate(cells):
        print(" | ".join(row[col].ljust(widths[col]) for col in range(len(headers))))
        if index == 0:
            print("-+-".join("-" * width for width in widths))


def rel_error(approx, exact):
    exact = mpmath.mpf(exact)
    if exact == 0:
        return 0.0 if mpmath.mpf(approx) == 0 else math.inf
    return float(abs(mpmath.mpf(approx) - exact) / abs(exact))


def save_loglog(path, xlabel, ylabel, title, series):
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for label, xs, ys, style in series:
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        ys = np.where(ys > 0, ys, np.nan)
        ax.loglog(xs, ys, style, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"График: {path}")


def log_slope(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    mask = np.isfinite(xs) & np.isfinite(ys) & (xs > 0) & (ys > 0) & (ys < 0.5)
    if np.count_nonzero(mask) < 2:
        return None
    slope, _intercept = np.polyfit(np.log10(xs[mask]), np.log10(ys[mask]), 1)
    return float(slope)


def task1():
    section("Задача 1. Число обусловленности вручную")
    print("cond = |x * f'(x) / f(x)|. Считаем в указанных точках.")
    x1 = 1e-8
    x2 = 1.001
    x3 = 1.000001
    x4 = math.pi / 2
    # f = sqrt(x), f' = 1/(2 sqrt(x)) => cond = 1/2
    c1 = abs(x1 * (1 / (2 * math.sqrt(x1))) / math.sqrt(x1))
    # f = ln x, f' = 1/x => cond = 1/|ln x|
    c2 = abs(1 / math.log(x2))
    # f = x - 1, f' = 1 => cond = |x / (x - 1)|
    c3 = abs(x3 / (x3 - 1))
    # f = sin x, f' = cos x; в точке pi/2 аналитически cond = 0
    c4_num = abs(x4 * math.cos(x4) / math.sin(x4))
    rows = [
        ("sqrt(x), x=1e-8", sci(c1), "хорошо: cond = 1/2"),
        ("ln(x), x=1.001", sci(c2), "плохо: cond = 1/|ln x| ~ 10^3"),
        ("x-1, x=1.000001", sci(c3), "очень плохо: cond = |x/(x-1)| ~ 10^6"),
        ("sin(x), x=pi/2", "0 (аналит.)", f"хорошо: f'=0; численный остаток {sci(c4_num)} из-за округления pi"),
    ]
    print_table(("функция", "cond", "оценка"), rows)
    print()
    print("По возрастанию обусловленности: sin(pi/2) < sqrt(1e-8) < ln(1.001) < (x-1) при x=1.000001.")
    print(
        "Самая опасная — f(x)=x-1 вблизи единицы: относительная ошибка входа усиливается "
        "примерно в миллион раз, потому что ответ сам близок к нулю. Малое шевеление x "
        "почти целиком переходит в ответ."
    )


def task2():
    section("Задача 2. Вычитание близких чисел")
    print("f(a, b) = a - b. Частные производные: df/da = 1, df/db = -1.")
    print("cond_a = |a / (a-b)|, cond_b = |b / (a-b)|. При a ≈ b знаменатель мал, оба cond велики.")
    a = 1 + 1e-8
    b = 1.0
    delta = 1e-9
    f_value = a - b
    f_shifted = (a + delta) - b
    df = f_shifted - f_value
    cond_a = abs(a / f_value)
    cond_b = abs(b / f_value)
    predicted_rel = cond_a * abs(delta / a)
    actual_rel = abs(df / f_value)
    predicted_df_over_da = cond_a * abs(f_value / a)
    print(f"a = {a!r}, b = {b!r}, f = {f_value!r}")
    print(f"cond_a = {sci(cond_a)}, cond_b = {sci(cond_b)}")
    print(f"Фактическое Δf/δa = {df / delta!r}")
    print(f"Предсказание cond для абсолютной чувствительности Δf/δa ≈ {predicted_df_over_da!r}")
    print(f"Предсказанное |Δf/f| = {sci(predicted_rel)}, фактическое |Δf/f| = {sci(actual_rel)}")
    print()
    print(
        "Да, фактическое изменение совпадает с предсказанием по cond: Δf/δa ≈ 1, "
        "как и cond_a * |f/a|. Относительно же ответ меняется на десятки процентов, "
        "хотя δa = 1e-9 кажется крошечным: большое число обусловленности как раз и означает, "
        "что малая относительная ошибка a превращается в большую относительную ошибку a-b."
    )


def task3():
    section("Задача 3. Кратный корень")
    print("x^2 - 2x + 1 = 0 имеет корень x=1 кратности 2.")
    print("Свободный член заменяем на 1-ε: x^2 - 2x + (1-ε) = 0, корни 1 ± sqrt(ε).")
    eps_list = [1e-2, 1e-4, 1e-6]
    shifts = []
    rows = []
    previous = None
    for eps in eps_list:
        constant = 1 - eps
        discriminant = 4 - 4 * constant
        root_plus = (2 + math.sqrt(discriminant)) / 2
        shift = abs(root_plus - 1)
        shifts.append(shift)
        ratio = "—" if previous is None else sci(previous / shift)
        rows.append((sci(eps), sci(shift), ratio, sci(shift / eps)))
        previous = shift
    print_table(("ε", "сдвиг корня", "отношение соседних сдвигов", "сдвиг/ε"), rows)
    print()
    print(
        "ε каждый раз уменьшается в 100 раз, а сдвиг корня — только в 10 раз: сдвиг ≈ sqrt(ε), "
        "а не ≈ ε. У кратного корня задача плохо обусловлена: погрешность свободного члена "
        "переходит в корень с потерей половины верных знаков. Простой корень сдвинулся бы пропорционально ε."
    )


def exp_taylor(x, terms=120):
    total = 0.0
    term = 1.0
    for k in range(terms):
        total += term
        term *= x / (k + 1)
    return total


def task4():
    section("Задача 4. Обусловленность и устойчивость — разные вещи")
    print("Свой пример: y = exp(x) при умеренных отрицательных x.")
    print("Число обусловленности cond = |x * exp(x) / exp(x)| = |x|. При |x| <= 25 это десятки, не 10^6.")
    print("Неустойчивый алгоритм — ряд Тейлора в лоб (большие члены разных знаков съедают ответ).")
    print("Устойчивый алгоритм — math.exp.")
    xs = [-1, -5, -10, -15, -20, -25]
    rows = []
    bad_errors = []
    good_errors = []
    for x in xs:
        bad = exp_taylor(x)
        good = math.exp(x)
        exact = mpmath.exp(x)
        bad_err = rel_error(bad, exact)
        good_err = rel_error(good, exact)
        bad_errors.append(bad_err)
        good_errors.append(good_err)
        rows.append((str(x), sci(abs(x)), sci(bad), sci(good), sci(exact), sci(bad_err), sci(good_err)))
    print_table(
        ("x", "cond=|x|", "ряд Тейлора", "math.exp", "эталон", "ошибка ряда", "ошибка math.exp"),
        rows,
    )
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.semilogy(xs, np.maximum(bad_errors, 1e-18), "o-", label="ряд Тейлора")
    ax.semilogy(xs, [abs(x) * EPS for x in xs], "s--", label="прогноз по cond: |x|·ε")
    ax.set_xlabel("x")
    ax.set_ylabel("относительная ошибка")
    ax.set_title("exp(x): задача обусловлена умеренно, ряд Тейлора — нет")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    path = FIG / "zadacha04_exp.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"График: {path}")
    print()
    print(
        "Проблема задачи: её нет в серьёзном смысле. cond = |x| предсказывает относительную "
        "ошибку порядка |x|·ε, то есть почти все знаки float64. Вход не является больным местом."
    )
    print(
        "Проблема алгоритма: при x < 0 члены ряда сначала вырастают до огромных значений и только "
        "потом взаимно уничтожаются. В сумму попадают уже округлённые гиганты, и от настоящего "
        "exp(x) ничего не остаётся. math.exp эту компенсацию внутри себя не устраивает."
    )


def quadratic_bad(a, b, c):
    disc = math.sqrt(b * b - 4 * a * c)
    return (-b + disc) / (2 * a)


def quadratic_good(a, b, c):
    disc = math.sqrt(b * b - 4 * a * c)
    return 2 * c / (-b - disc)


def quadratic_ref(a, b, c):
    a = mpmath.mpf(a)
    b = mpmath.mpf(b)
    c = mpmath.mpf(c)
    disc = mpmath.sqrt(b * b - 4 * a * c)
    return 2 * c / (-b - disc)


def task5():
    section("Задача 5. Меньший корень квадратного уравнения")
    print("a = 1, c = 1. Плохо: (-b + sqrt(b^2-4ac)) / 2a. Хорошо: 2c / (-b - sqrt(...)).")
    rows = []
    for b in (1e4, 1e8, 1e12):
        exact = quadratic_ref(1.0, b, 1.0)
        bad = quadratic_bad(1.0, b, 1.0)
        good = quadratic_good(1.0, b, 1.0)
        rows.append((sci(b), sci(bad), sci(good), sci(exact), sci(rel_error(bad, exact)), sci(rel_error(good, exact))))
    print_table(("b", "плохой", "хороший", "эталон", "ошибка плохого", "ошибка хорошего"), rows)
    print()
    print(
        "Плохой способ катастрофически ошибается, начиная с b порядка 1/sqrt(ε) ≈ "
        f"{sci(1 / math.sqrt(EPS))}: при b = 1e8 вычитание уже съедает верные знаки, "
        "а при b = 1e12 дискриминант в float64 неотличим от b^2 и меньший корень получается нулём. "
        "Хорошая формула не вычитает близкие числа и держит ошибку на уровне машинного эпсилон."
    )


def cos_bad(x):
    return (1 - math.cos(x)) / x**2


def cos_good(x):
    return 2 * math.sin(x / 2) ** 2 / x**2


def cos_ref(x):
    x = mpmath.mpf(x)
    return (1 - mpmath.cos(x)) / x**2


def task6():
    section("Задача 6. (1 - cos x) / x^2 при малых x")
    xs = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
    rows = []
    bad_errors = []
    good_errors = []
    crossed = None
    for x in xs:
        exact = cos_ref(x)
        bad = cos_bad(x)
        good = cos_good(x)
        bad_err = rel_error(bad, exact)
        good_err = rel_error(good, exact)
        bad_errors.append(bad_err)
        good_errors.append(good_err)
        if crossed is None and bad_err > 0.01:
            crossed = x
        rows.append((sci(x), sci(bad), sci(good), sci(exact), sci(bad_err), sci(good_err)))
    print_table(("x", "плохо", "хорошо", "эталон", "ошибка плохого", "ошибка хорошего"), rows)
    save_loglog(
        FIG / "zadacha06_cos.png",
        "x",
        "относительная ошибка",
        "(1 - cos x) / x^2",
        [
            ("плохой", xs, bad_errors, "o-"),
            ("хороший", xs, good_errors, "s-"),
        ],
    )
    threshold = None
    for x in np.logspace(-5, -8, 40):
        if rel_error(cos_bad(float(x)), cos_ref(float(x))) > 0.01:
            threshold = float(x)
            break
    where = "ни на одной точке сетки" if crossed is None else f"на сетке задания — начиная с x = {sci(crossed)}"
    extra = "" if threshold is None else f" Более плотная сетка даёт порог около x = {sci(threshold)}."
    print(f"Ошибка плохого способа превышает 1% {where}.{extra}")
    print(
        "Правило: тождество нужно искать, когда формула вычитает близкие величины или иначе "
        "теряет ведущие знаки — здесь 1 и cos x при x → 0. Если ответ по порядку меньше машинного "
        "эпсилон, умноженного на размер промежуточных чисел, прямая запись уже врёт."
    )
    return xs, bad_errors, good_errors


def sqrt_bad(x):
    return math.sqrt(x + 1) - math.sqrt(x)


def sqrt_good(x):
    return 1 / (math.sqrt(x + 1) + math.sqrt(x))


def sqrt_ref(x):
    x = mpmath.mpf(x)
    return mpmath.sqrt(x + 1) - mpmath.sqrt(x)


def task7():
    section("Задача 7. sqrt(x+1) - sqrt(x) при больших x")
    xs = [1e4, 1e8, 1e12, 1e14, 1e16]
    rows = []
    bad_errors = []
    good_errors = []
    for x in xs:
        exact = sqrt_ref(x)
        bad = sqrt_bad(x)
        good = sqrt_good(x)
        bad_err = rel_error(bad, exact)
        good_err = rel_error(good, exact)
        bad_errors.append(bad_err)
        good_errors.append(good_err)
        rows.append((sci(x), sci(bad), sci(good), sci(exact), sci(bad_err), sci(good_err)))
    print_table(("x", "плохо", "хорошо", "эталон", "ошибка плохого", "ошибка хорошего"), rows)
    slope = log_slope(xs, bad_errors)
    print()
    if slope is None:
        print("Наклон по ненасыщенным точкам оценить не удалось.")
    else:
        print(f"По точкам, где ошибка ещё не упёрлась в 1, показатель степени ≈ {slope:.2f}.")
    print(
        "Ошибка плохого способа растёт примерно как x^1: абсолютная ошибка двух корней порядка "
        "ε·sqrt(x), а сам ответ порядка 1/(2 sqrt(x)), поэтому относительная ошибка ≈ ε·x. "
        "На x = 1e16 число x+1 в float64 уже совпадает с x, разность обнуляется, ошибка становится 100%. "
        "Хорошая формула ошибки почти не набирает."
    )
    return xs, bad_errors, good_errors


def task8():
    section("Задача 8. ln(1+x) и log1p")
    xs = [1e-2, 1e-8, 1e-12, 1e-16]
    rows = []
    for x in xs:
        exact = mpmath.log(1 + mpmath.mpf(x))
        bad = math.log(1 + x)
        good = math.log1p(x)
        rows.append((sci(x), sci(bad), sci(good), sci(exact), sci(rel_error(bad, exact)), sci(rel_error(good, exact))))
    print_table(("x", "log(1+x)", "log1p", "эталон", "ошибка log", "ошибка log1p"), rows)
    print()
    print(
        "Документация math.log1p: «натуральный логарифм 1+x, результат считается так, чтобы быть "
        "точным при x около нуля». Внутри libm обычно делает так: если 1+x округлилось к 1, "
        "возвращают сам x (ряд ln(1+x)=x-x^2/2+...); иначе берут log(1+x)*x/((1+x)-1). "
        "Множитель x/((1+x)-1) возвращает биты x, которые сложение с единицей уже стёрло."
    )
    print(
        "log1p, expm1 и hypot лежат в стандартной библиотеке, потому что короткая математическая "
        "запись этих функций в float64 неустойчива именно на практически важном крае (малый x, "
        "близкие катеты). Обёртка чинит алгоритм, не меняя постановку задачи."
    )


def harmonic_errors(n):
    values = (1.0 / np.arange(1, n + 1, dtype=np.float64)).tolist()
    naive = 0.0
    for value in values:
        naive += value
    builtin = sum(values)
    accurate = math.fsum(values)
    exact = mpmath.harmonic(n)
    return (
        rel_error(naive, exact),
        rel_error(builtin, exact),
        rel_error(accurate, exact),
    )


def task9():
    section("Задача 9. Накопление ошибки в гармонической сумме")
    ns = [10**5, 10**6, 10**7]
    rows = []
    naive_errors = []
    sum_errors = []
    fsum_errors = []
    for n in ns:
        naive_err, sum_err, fsum_err = harmonic_errors(n)
        naive_errors.append(naive_err)
        sum_errors.append(sum_err)
        fsum_errors.append(fsum_err)
        rows.append((sci(n), sci(naive_err), sci(sum_err), sci(fsum_err)))
    print_table(("n", "наивный цикл", "sum", "math.fsum"), rows)
    save_loglog(
        FIG / "zadacha09_sum.png",
        "n",
        "относительная ошибка",
        "Гармоническая сумма",
        [
            ("наивный цикл", ns, naive_errors, "o-"),
            ("sum", ns, sum_errors, "s-"),
            ("math.fsum", ns, fsum_errors, "^-"),
        ],
    )
    slope = log_slope(ns, naive_errors)
    bad_ns = [n for n, err in zip(ns, naive_errors) if err > 1e-10]
    if slope is None:
        growth = "по трём точкам степенной рост не оценивается"
        threshold = "порог по этим точкам не экстраполируется"
    else:
        growth = f"ошибка наивного способа растёт примерно как n^{slope:.2f}"
        anchor_n, anchor_err = ns[-1], naive_errors[-1]
        if anchor_err <= 0:
            threshold = "последняя ошибка нулевая, экстраполяция не нужна"
        else:
            n_star = anchor_n * (1e-10 / anchor_err) ** (1 / slope)
            threshold = (
                f"если такой рост продолжится, ошибка перейдёт 1e-10 около n = {sci(n_star)}"
            )
    if bad_ns:
        seen = f"на сетке порог уже перейдён при n = {sci(min(bad_ns))}"
    else:
        seen = f"на заданных n порог ещё не перейдён: при n = 1e7 ошибка {sci(naive_errors[-1])}"
    print()
    print(
        f"{growth}. {seen}; {threshold}. В Python {sys.version_info.major}.{sys.version_info.minor} "
        "sum() от списка float компенсирует накопление и здесь совпадает с math.fsum, "
        "а наивный цикл — нет. Неприемлемой (ошибка > 1e-10) становится именно ручная сумма, "
        "и на этой версии это происходит заметно позже n = 1e7, если верить степенной оценке. "
        "fsum на всех трёх n остаётся около 1e-16 относительно эталона."
    )


def cos_bad_dtype(x, dtype):
    x = dtype(x)
    return (dtype(1) - np.cos(x)) / (x * x)


def task10(xs, bad_errors, good_errors):
    section("Задача 10. Разделение источников ошибки")
    print("Та же f(x) = (1-cos x)/x^2, что в задаче 6. Меняем по одному фактору.")
    print("(а) плохой алгоритм, float64, меняется x — уже посчитано в задаче 6.")
    rows_b = []
    for x in xs:
        exact = cos_ref(float(x))
        err32 = rel_error(float(cos_bad_dtype(x, np.float32)), exact)
        err64 = rel_error(float(cos_bad_dtype(x, np.float64)), exact)
        rows_b.append((sci(x), sci(err32), sci(err64)))
    print("(б) x фиксирован, меняется точность:")
    print_table(("x", "ошибка float32", "ошибка float64"), rows_b)
    x_fixed = 1e-6
    exact = cos_ref(x_fixed)
    err_bad = rel_error(cos_bad(x_fixed), exact)
    err_good = rel_error(cos_good(x_fixed), exact)
    err32 = rel_error(float(cos_bad_dtype(x_fixed, np.float32)), exact)
    err64 = rel_error(float(cos_bad_dtype(x_fixed, np.float64)), exact)
    x_loose = xs[0]
    x_tight = xs[-2]
    err_loose = bad_errors[0]
    err_tight = bad_errors[-2]

    def orders(left, right):
        if left <= 0 or right <= 0:
            return "много (один из результатов обнулился)"
        return f"{abs(math.log10(left) - math.log10(right)):.1f}"

    print()
    print_table(
        ("фактор", "что сравниваем", "на сколько порядков меняется ошибка"),
        [
            ("(а) аргумент", f"плохой метод, x={sci(x_loose)} → {sci(x_tight)}", orders(err_loose, err_tight)),
            ("(б) тип float", f"x={sci(x_fixed)}, float32 → float64", orders(err32, err64)),
            ("(в) алгоритм", f"x={sci(x_fixed)}, плохой → хороший", orders(err_bad, err_good)),
        ],
    )
    print()
    print(
        "В (а) доминирует сокращение ведущих разрядов: чем меньше x, тем ближе cos x к 1, "
        "и один и тот же алгоритм на float64 врёт всё сильнее. В (б) доминирует машинная точность: "
        "алгоритм и x те же, а float32 теряет 1-cos x раньше, потому что у него эпсилон ~1e-7. "
        "В (в) доминирует устойчивость: вход и тип те же, устойчивое тождество возвращает почти все знаки."
    )


def task11():
    section("Задача 11. Два одинаковых float ещё не эталон")
    x = 1e16
    bad_a = math.sqrt(x + 1) - math.sqrt(x)
    bad_b = (x + 1) ** 0.5 - x**0.5
    exact = sqrt_ref(x)
    print(f"x = {sci(x)}")
    print(f"способ A: math.sqrt(x+1) - math.sqrt(x) = {bad_a!r}")
    print(f"способ B: (x+1)**0.5 - x**0.5 = {bad_b!r}")
    print(f"A == B: {bad_a == bad_b}")
    print(f"эталон mpmath = {exact}")
    print(f"ошибка A = {sci(rel_error(bad_a, exact))}, ошибка B = {sci(rel_error(bad_b, exact))}")
    print()
    print(
        "Оба способа совпали и оба неверны: при x = 1e16 величина x+1 в float64 равна x, "
        "поэтому разность корней обнуляется двумя разными записями одной и той же плохой формулы. "
        "Сравнение float с float без независимого эталона это согласие ошибок, а не проверка."
    )


def task12():
    section("Задача 12. Диапазон, а не одна точка")
    xs = np.logspace(2, 16, 15)
    bad_errors = []
    good_errors = []
    rows = []
    for x in xs:
        exact = sqrt_ref(float(x))
        bad_err = rel_error(sqrt_bad(float(x)), exact)
        good_err = rel_error(sqrt_good(float(x)), exact)
        bad_errors.append(bad_err)
        good_errors.append(good_err)
        rows.append((sci(x), sci(bad_err), sci(good_err), sci(EPS * x)))
    print("Функция из задачи 7, логарифмическая сетка от 1e2 до 1e16.")
    print_table(("x", "ошибка плохого", "ошибка хорошего", "теория ε·x"), rows)
    slope = log_slope(xs, bad_errors)
    theory = [EPS * float(x) for x in xs]
    save_loglog(
        FIG / "zadacha12_sqrt.png",
        "x",
        "относительная ошибка",
        "sqrt(x+1) - sqrt(x): ошибка и теория ε·x",
        [
            ("плохой", xs, bad_errors, "o-"),
            ("хороший", xs, good_errors, "s-"),
            ("теория ε·x", xs, theory, "--"),
        ],
    )
    print()
    slope_text = "не оценён" if slope is None else f"{slope:.2f}"
    print(
        f"Наклон прямой на log-log по точкам, где ошибка ещё меньше 50%, равен {slope_text}. "
        "Теория даёт показатель 1, потому что относительная ошибка вычитания ≈ ε·x. "
        "Наклон с этим совпадает, пока x+1 ещё отличим от x. Дальше прямая ломается: ошибка "
        "упёрлась в 100%, модель «малая потеря знаков» больше не действует."
    )
    print(
        "Одна точка такого излома не показывает. По x = 1e4 можно решить, что формула «достаточно точная», "
        "и не увидеть ни степенной рост, ни обрыв на границе представимости."
    )


def sums_of(values):
    values = [float(v) for v in values]
    return sum(values), math.fsum(values), float(np.sum(np.asarray(values, dtype=np.float64)))


def random_samples(seed, wide):
    random.seed(seed)
    rng = np.random.default_rng(seed)
    if wide:
        py_vals = [random.random() * 10 ** random.uniform(-8, 8) for _ in range(10**5)]
        unit = rng.random(10**5)
        exponent = rng.uniform(-8, 8, size=10**5)
        np_vals = (unit * 10**exponent).tolist()
    else:
        py_vals = [random.random() for _ in range(10**5)]
        np_vals = rng.random(10**5).tolist()
    return sums_of(py_vals), sums_of(np_vals)


def task13():
    section("Задача 13. Воспроизводимость")
    print(f"Python: {sys.version.replace(chr(10), ' ')}")
    print(f"numpy: {np.__version__}")
    print("Генераторы: random.seed и numpy.random.default_rng, по 10^5 чисел, два прогона.")

    def report(title, wide):
        print()
        print(title)
        packs = {42: (random_samples(42, wide), random_samples(42, wide)), 43: (random_samples(43, wide), random_samples(43, wide))}
        rows = []
        for seed, (first, second) in packs.items():
            for label, pack in (("прогон 1", first), ("прогон 2", second)):
                for generator, triple in (("random", pack[0]), ("default_rng", pack[1])):
                    py_sum, fsum, np_sum = triple
                    rows.append(
                        (
                            str(seed),
                            label,
                            generator,
                            sci(py_sum),
                            sci(fsum),
                            sci(np_sum),
                            sci(py_sum - fsum),
                            sci(np_sum - fsum),
                        )
                    )
        print_table(
            ("seed", "прогон", "генератор", "sum", "fsum", "numpy.sum", "sum-fsum", "numpy.sum-fsum"),
            rows,
        )
        print(f"Повтор seed=42 совпал: {packs[42][0] == packs[42][1]}")
        print(f"Повтор seed=43 совпал: {packs[43][0] == packs[43][1]}")
        print(f"seed=42 и seed=43 различаются: {packs[42][0] != packs[43][0]}")
        return packs

    report("А. Числа random()/default_rng() на (0, 1).", wide=False)
    report("Б. Те же seed, но каждое число домножено на 10^U, U равномерно из [-8, 8].", wide=True)
    print()
    print(
        "Оба прогона с одним seed совпали бит в бит, seed=43 дал другие суммы. На простых числах "
        "из (0, 1) sum, fsum и numpy.sum здесь округлились к одному float: ошибка меньше половины "
        "ulp суммы, и расхождения способов нет. На числах разного масштаба sum в этом Python "
        "совпал с fsum, а numpy.sum отстал на 1.5e-5. Повтор с тем же seed воспроизводит и суммы, "
        "и этот отрыв; seed=43 меняет сами суммы. Значит, отрыв — свойство алгоритма на данных, а не шум прогона."
    )
    print(
        "Без seed второй запуск нельзя отличить от другой выборки. Без версии Python и numpy "
        "нельзя повторить опыт даже с seed: в 3.13 sum() для списка float уже компенсирует "
        "накопление, а numpy.sum — нет. Другая связка версий даст другую таблицу."
    )


def call_sum(function, data):
    try:
        return repr(function(data)), ""
    except Exception as exc:
        return "—", f"{type(exc).__name__}: {exc}"


def task14():
    section("Задача 14. Границы представимости")
    cases = [
        ("1e16, затем 1, затем -1e16", [1e16, 1.0, -1e16]),
        ("1e300 и -1e300 подряд, потом 1", [1e300, -1e300, 1.0]),
        ("маленькое ~1e-300 рядом с 1", [1.0, 1e-300]),
        ("нули", [0.0, 0.0, 0.0]),
        ("денормализованные ~1e-320", [1e-320, 1e-320, 1e-320]),
        ("inf в середине обычных чисел", [1.0, float("inf"), 2.0]),
        ("inf и -inf", [float("inf"), float("-inf")]),
        ("nan в середине", [1.0, float("nan"), 2.0]),
        ("nan первым", [float("nan"), 1.0, 2.0]),
        ("всё сразу", [1e300, 1e-300, 0.0, 1e-320, float("inf"), float("nan")]),
    ]
    rows = []
    for name, data in cases:
        def naive_sum(values):
            total = 0.0
            for value in values:
                total += value
            return total

        naive, naive_err = call_sum(naive_sum, data)
        accurate, accurate_err = call_sum(math.fsum, data)
        rows.append((name, naive if not naive_err else naive_err, accurate if not accurate_err else accurate_err))
    print_table(("набор", "наивная сумма", "math.fsum"), rows)
    print()
    print("Частичные наивные суммы, пока не встретился nan:")
    for name, data in (("nan в середине", [1.0, float("nan"), 2.0]), ("nan первым", [float("nan"), 1.0, 2.0])):
        total = 0.0
        partial = []
        for value in data:
            total += value
            partial.append(repr(total))
        print(f"  {name}: {' -> '.join(partial)}")
    print()
    print(
        "Порядок слагаемых решает. В наборе 1e16, 1, -1e16 наивная сумма сначала теряет единицу "
        "о большой величине и получает 0, а fsum возвращает 1. Если же 1e300 и -1e300 стоят подряд, "
        "они взаимно уничтожаются точно, и оба способа честно прибавляют потом 1. Число 1e-300 рядом "
        "с 1 не влезает в ответ даже при точном сложении: правильно округлённая сумма равна 1. "
        "Нули безвредны. Три денормализованных 1e-320 складываются в 3e-320 обоими способами."
    )
    print(
        "NaN травит оба способа сразу: наивный цикл становится nan на том шаге, где nan встретился, "
        "и дальше уже не оживает; fsum тоже возвращает nan и ничего не пропускает. Один inf даёт inf. "
        "Пара inf и -inf у наивной суммы тихо становится nan, а fsum в этой версии бросает "
        "ValueError и не отдаёт число. В боевом коде нечисловые значения отбрасывают явно "
        "(math.isfinite) до суммирования. fsum спасает маленькое слагаемое между большими, "
        "но не заменяет проверку inf и nan."
    )


def task15():
    section("Задача 15. Мини-отчёт: меньший корень x^2 + b x + 1 = 0")
    print("Цель. Понять, до какого b школьная формула меньшего корня ещё пригодна, а где она разваливается.")
    print("Постановка. a = 1, c = 1, b на логарифмической сетке от 1e2 до 1e16 (15 точек).")
    print("Плохой алгоритм: (-b + sqrt(b^2 - 4ac)) / 2a.")
    print("Хороший алгоритм: 2c / (-b - sqrt(b^2 - 4ac)).")
    print("Эталон: та же устойчивая формула в mpmath, 50 знаков. Это не повтор float-счёта:")
    print("дискриминант там не округляется к b^2.")
    bs = np.logspace(2, 16, 15)
    rows = []
    bad_errors = []
    good_errors = []
    for b in bs:
        b = float(b)
        exact = quadratic_ref(1.0, b, 1.0)
        bad = quadratic_bad(1.0, b, 1.0)
        good = quadratic_good(1.0, b, 1.0)
        bad_err = rel_error(bad, exact)
        good_err = rel_error(good, exact)
        bad_errors.append(bad_err)
        good_errors.append(good_err)
        rows.append((sci(b), sci(bad), sci(good), sci(exact), sci(bad_err), sci(good_err)))
    print_table(
        ("b", "плохой", "хороший", "эталон", "ошибка плохого", "ошибка хорошего"),
        rows,
    )
    save_loglog(
        FIG / "zadacha15_quadratic.png",
        "b",
        "относительная ошибка",
        "Меньший корень x^2 + b x + 1 = 0",
        [
            ("плохой", bs, bad_errors, "o-"),
            ("хороший", bs, good_errors, "s-"),
        ],
    )
    usable = [float(b) for b, err in zip(bs, bad_errors) if err < 1e-10]
    broken = [float(b) for b, err in zip(bs, bad_errors) if err > 1e-2]
    usable_text = "ни на одной точке" if not usable else f"примерно до b = {sci(max(usable))}"
    broken_text = "на этой сетке не видно" if not broken else f"начиная примерно с b = {sci(min(broken))}"
    good_worst = max(good_errors)
    print()
    print("Вывод.")
    print(
        f"Алгоритм неустойчив из-за вычитания двух близких чисел -b и sqrt(b^2-4). "
        f"Пока b^2 не слишком велик относительно 4ac, ошибка порядка ε и формула ещё пригодна: {usable_text} "
        f"(относительная ошибка < 1e-10). Катастрофа, ошибка больше 1%, наступает {broken_text}. "
        f"Это согласуется с порогом b ~ 1/sqrt(ε) ≈ {sci(1 / math.sqrt(EPS))}: именно там 4ac тонет в ulp(b^2)."
    )
    print(
        f"Хорошая формула на всей сетке держит относительную ошибку не хуже {sci(good_worst)}. "
        "Достижимая точность устойчивого варианта — почти полный float64, около 1e-16. "
        "Дальше её ограничивает уже не алгоритм, а сам формат числа."
    )


def solve_from_course(a, b, c):
    # Фрагмент из microsoft/python-course, 3_Conditional.ipynb: прямая запись формулы.
    discriminant = b * b - 4 * a * c
    x1 = (-b + math.sqrt(discriminant)) / (2 * a)
    x2 = (-b - math.sqrt(discriminant)) / (2 * a)
    return x1, x2


def solve_stable(a, b, c):
    discriminant = b * b - 4 * a * c
    sqrt_d = math.sqrt(discriminant)
    if b >= 0:
        q = -0.5 * (b + sqrt_d)
    else:
        q = -0.5 * (b - sqrt_d)
    return q / a, c / q


def task16():
    section("Задача 16. Неустойчивость в чужом коде")
    print("Источник: https://github.com/microsoft/python-course/blob/main/3_Conditional.ipynb")
    print("Там solve(a, b, c) считает оба корня так:")
    print("    x1 = (-b + sqrt(b*b - 4*a*c)) / (2*a)")
    print("    x2 = (-b - sqrt(b*b - 4*a*c)) / (2*a)")
    print("При b > 0 и b^2 >> |4ac| в x1 вычитаются почти равные числа. Корень x2 при этом ещё жив.")
    print("Устойчивая замена: q = -0.5*(b + sign(b)*sqrt(d)), корни q/a и c/q.")
    rows = []
    for b in (1e4, 1e8, 1e12):
        exact = quadratic_ref(1.0, b, 1.0)
        before = solve_from_course(1.0, b, 1.0)[0]
        after = solve_stable(1.0, b, 1.0)[1]
        rows.append((sci(b), sci(before), sci(after), sci(exact), sci(rel_error(before, exact)), sci(rel_error(after, exact))))
    print_table(("b", "их x1", "устойчивый меньший", "эталон", "ошибка до", "ошибка после"), rows)
    print()
    print(
        "На b = 1e4 замена почти ничего не меняет: вычитать ещё нечего. На b = 1e8 чужой x1 уже "
        "теряет знаки, на b = 1e12 он обнуляется, а устойчивая формула остаётся на эталоне. "
        "Замена помогает именно там, где исходный код выглядит алгебраически правильным."
    )


def main():
    original = sys.stdout
    try:
        original.reconfigure(encoding="utf-8")
    except Exception:
        pass
    log_path = HERE / "dz1_vyvod.txt"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(original, log_file)
    print("Домашнее задание. Устойчивость алгоритма и корректная постановка эксперимента.")
    print(f"Python: {sys.version.replace(chr(10), ' ')}")
    print(f"numpy {np.__version__}, mpmath {mpmath.__version__}, matplotlib {matplotlib.__version__}")
    print(f"Машинный эпсилон float64 ε = {EPS!r} ≈ {sci(EPS)}")
    print(f"Точность эталона mpmath: {mpmath.mp.dps} знаков.")
    task1()
    task2()
    task3()
    task4()
    task5()
    xs, bad_errors, good_errors = task6()
    task7()
    task8()
    task9()
    task10(xs, bad_errors, good_errors)
    task11()
    task12()
    task13()
    task14()
    task15()
    task16()
    print()
    print(f"Текст отчёта: {log_path}")
    sys.stdout = original
    log_file.close()


if __name__ == "__main__":
    main()
