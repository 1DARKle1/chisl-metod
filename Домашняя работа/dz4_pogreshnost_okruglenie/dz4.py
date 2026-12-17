import math
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "dz4_vyvod.txt"
EPS = float(np.finfo(np.float64).eps)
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


def sci(value):
    value = float(value)
    if value == 0.0:
        return "0"
    return f"{value:.6e}"


def relative_error(approx, exact):
    exact = float(exact)
    if exact == 0.0:
        return float("inf")
    return abs(float(approx) - exact) / abs(exact)


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"график {path.name}")


def task1():
    section("Задача 1. Ручной счет")
    pairs = [
        ("3.14 и pi", 3.14, math.pi),
        ("2.718 и e", 2.718, math.e),
        ("9.8 и 9.81", 9.8, 9.81),
        ("0.333 и 1/3", 0.333, 1.0 / 3.0),
    ]
    rows = []
    for name, approx, exact in pairs:
        delta = abs(approx - exact)
        rel = relative_error(approx, exact) * 100
        rows.append((name, sci(delta), f"{rel:.6f}", delta, rel))
    print_table(
        ("пара", "Delta", "delta, %"),
        [(a, b, c) for a, b, c, _d, _r in rows],
    )
    by_abs = sorted(rows, key=lambda item: item[3])
    by_rel = sorted(rows, key=lambda item: item[4])
    print("по возрастанию Delta: " + ", ".join(item[0] for item in by_abs))
    print("по возрастанию delta: " + ", ".join(item[0] for item in by_rel))
    print(
        "Порядок по абсолютной и относительной погрешности не совпадает. "
        "9.8 отличается от 9.81 на 0.01, это больше, чем ошибка 3.14, "
        "но относительно длины самой величины 0.01 от 9.81 меньше, чем хвост у 0.333. "
        "Абсолютная погрешность сравнивает величины одного масштаба, относительная - качество приближения."
    )
    return pairs


def task2():
    section("Задача 2. Мост и болт")
    cases = [
        ("мост, м", 1247.0, 1250.0),
        ("болт, мм", 9.7, 10.0),
    ]
    rows = []
    for name, approx, exact in cases:
        delta = abs(approx - exact)
        rel = relative_error(approx, exact) * 100
        rows.append((name, f"{delta:.4g}", f"{rel:.4f}"))
        print(f"{name}: Delta = {delta:.4g}, delta = {rel:.4f}%")
    print_table(("измерение", "Delta", "delta, %"), rows)
    print(
        "По абсолютной погрешности сильнее ошибся мост: 3 м против 0.3 мм. "
        "По относительной сильнее болт: 3% против 0.24%. "
        "Ответ зависит от выбранной погрешности, потому что у моста и болта разный масштаб, "
        "и одна и та же доля длины дает совсем разные абсолютные числа."
    )


def task3(pairs):
    section("Задача 3. Функция relative_error")
    print("проверка на парах задачи 1 и на exact = 0")
    rows = []
    for name, approx, exact in pairs:
        rows.append((name, sci(relative_error(approx, exact))))
    rows.append(("approx=1, exact=0", str(relative_error(1.0, 0.0))))
    print_table(("пара", "relative_error"), rows)
    print(
        "При exact = 0 функция возвращает inf и не делит на ноль. "
        "На четырех парах задачи 1 она совпадает с ручным delta = |x - x*| / |x*|."
    )


def task4():
    section("Задача 4. Интервал для точного значения")
    x = 47.3
    rel = 0.001
    delta = rel * abs(x)
    left = x - delta
    right = x + delta
    print(f"x = {x}, относительная погрешность не больше {rel * 100}%")
    print(f"Delta <= {delta:.6g}")
    print(f"x* лежит в [{left:.6g}, {right:.6g}]")
    print(
        "Относительная погрешность здесь отнесена к приближению, потому что точное значение неизвестно. "
        "Интервал [47.253, 47.347]. Края записаны до тысячных: сам x дан до десятых, "
        "а ширина интервала около 0.09, лишние знаки после тысячных уже ничего не добавляют."
    )


def task5():
    section("Задача 5. Два датчика")
    limit = 0.3 / 0.005
    print("датчик A: Delta <= 0.3")
    print("датчик B: delta <= 0.5%, то есть Delta_B = 0.005 * |T|")
    print(f"B точнее в смысле Delta <= 0.3 при |T| <= {limit:.4g}")
    print(
        "Неравенство 0.005 * |T| <= 0.3 дает |T| <= 60. "
        "При |T| меньше 60 градусов абсолютная ошибка B меньше 0.3, при большей температуре она растет "
        "и A становится точнее. Выбор датчика зависит от диапазона: у A ошибка постоянная, у B она пропорциональна показанию."
    )


def task6():
    section("Задача 6. Значащие цифры")
    rows = [
        ("0.004520", "4", "4.520e-3", "однозначно"),
        ("1200", "2, 3 или 4", "1.2e3 / 1.20e3 / 1.200e3", "неоднозначно"),
        ("1.200", "4", "1.200e0", "однозначно"),
        ("10.03", "4", "1.003e1", "однозначно"),
        ("0.03050", "4", "3.050e-2", "однозначно"),
        ("250000", "от 2 до 6", "2.5e5 ... 2.50000e5", "неоднозначно"),
    ]
    print_table(("число", "значащих цифр", "экспоненциальная запись", "ясность"), rows)
    print(
        "Нули впереди значащими не считаются, нули между цифрами и нули после десятичной точки считаются. "
        "У целых 1200 и 250000 хвостовые нули могут быть и значащими, и просто заполнителем разряда. "
        "Без экспоненциальной записи это не различить, поэтому количество значащих цифр у них неоднозначно."
    )


def task7():
    section("Задача 7. Честная запись")
    x = 4.738291
    delta = 0.02
    shown = round(x, 2)
    print(f"измерение {x}, Delta = {delta}")
    print(f"запись с верными разрядами: {shown:.2f} +/- {delta:.2f}")
    print("значащих цифр в 4.74: 3")
    print(
        "Погрешность 0.02 сидит в сотых, поэтому последняя оставляемая цифра тоже в сотых: 4.74 +/- 0.02. "
        "Запись 4.738291 +/- 0.02 врет: цифры 8291 меньше погрешности и выглядят так, будто они известны."
    )


def task8():
    section("Задача 8. Banker's rounding")
    values = [0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5]
    rounded = [round(v) for v in values]
    print("round:", list(zip(values, rounded)))
    rng = np.random.default_rng(42)
    k = rng.integers(0, 10, size=10**6)
    vals = k.astype(np.float64) + 0.5
    bank = np.round(vals)
    school = np.floor(vals) + 1.0
    shift = float(np.sum(school - bank))
    print(f"суммарный сдвиг школьного округления вверх на 10^6 чисел: {shift:.0f}")
    print(f"средний сдвиг на одно число: {shift / len(vals):.4f}")
    print(
        "Python округляет половину к ближайшему четному, а не всегда вверх. "
        "Поэтому 0.5 идет в 0, 1.5 в 2, 2.5 в 2. На случайных k + 0.5 для k = 0..9 "
        f"правило всегда вверх завышает сумму примерно на {shift:.0f}, то есть около 0.5 на число. "
        "В финансах такой сдвиг копится на каждой операции и систематически увеличивает итог."
    )


def task9():
    section("Задача 9. Промежуточное округление")
    terms = [1.0 / k for k in range(1, 101)]
    plain = math.fsum(terms)
    naive = 0.0
    for term in terms:
        naive += term
    rounded = 0.0
    for term in terms:
        rounded += round(term, 3)
    ref = plain
    err_a = abs(naive - ref)
    err_b = abs(rounded - ref)
    rel_a = err_a / abs(ref)
    rel_b = err_b / abs(ref)
    print_table(
        ("вариант", "S", "Delta", "delta"),
        [
            ("(а) float", f"{naive:.10f}", sci(err_a), sci(rel_a)),
            ("(б) округление до 0.001", f"{rounded:.10f}", sci(err_b), sci(rel_b)),
            ("math.fsum", f"{ref:.10f}", "0", "0"),
        ],
    )
    if err_a == 0.0:
        print(f"вариант (а) совпал с math.fsum, абсолютная ошибка (б) = {err_b:.3e}")
    else:
        print(f"ошибка (б) больше ошибки (а) в {err_b / err_a:.3g} раз")
    print(
        "Округлять нужно итог, а не каждое слагаемое. "
        "В варианте (б) на каждом из 100 шагов отрезается до 0.0005, и эти куски складываются. "
        "Обычный float на ста слагаемых здесь совпал с math.fsum."
    )


def task10():
    section("Задача 10. 0.1 + 0.2")
    total = 0.1 + 0.2
    delta = abs(total - 0.3)
    rel = relative_error(total, 0.3)
    print(f"0.1 + 0.2 = {total!r}")
    print(f"равно 0.3 через == : {total == 0.3}")
    print(f"math.isclose: {math.isclose(total, 0.3)}")
    print(f"Delta = {delta:.6e}, delta = {rel:.6e}")
    print(
        "Десятичная дробь 0.1 в двоичной системе бесконечная: ее нельзя набрать конечной суммой степеней двойки. "
        "В памяти лежит ближайшее двоичное число, оно чуть-чуть не равно 0.1. "
        "Сумма двух таких приближений не обязана совпасть с ближайшим приближением к 0.3, поэтому == дает False, а isclose про эту мелочь знает."
    )


def smaller_root_bad(a, b, c):
    disc = math.sqrt(b * b - 4 * a * c)
    return (-b + disc) / (2 * a)


def smaller_root_good(a, b, c):
    disc = math.sqrt(b * b - 4 * a * c)
    return 2 * c / (-b - disc)


def task11():
    section("Задача 11. Потеря точности")
    a = 1.0 + 1e-15
    b = 1.0
    diff = a - b
    expected = 1e-15
    rel = relative_error(diff, expected)
    print(f"a = {a!r}, b = {b!r}")
    print(f"a - b = {diff!r}, ожидали {expected:.6e}")
    print(f"относительная погрешность разности = {rel:.6e}")
    coef_b = 1e8
    bad = smaller_root_bad(1.0, coef_b, 1.0)
    good = smaller_root_good(1.0, coef_b, 1.0)
    with localcontext() as ctx:
        ctx.prec = 40
        bd = Decimal("100000000")
        disc = (bd * bd - 4).sqrt()
        exact_dec = (-bd + disc) / 2
        exact = float(exact_dec)
        rel_bad = float(abs(Decimal(bad) - exact_dec) / abs(exact_dec))
        rel_good = float(abs(Decimal(good) - exact_dec) / abs(exact_dec))
    print(f"меньший корень, плохая формула {bad:.6e}, ошибка {rel_bad:.6e}")
    print(f"меньший корень, устойчивая формула {good:.6e}, ошибка {rel_good:.6e}")
    print(f"эталон меньшего корня {exact:.6e}")
    print(
        f"Разность 1 + 1e-15 и 1 равна {diff:.6e}, а не ровно 1e-15: относительная ошибка {rel:.3e}. "
        "1e-15 больше машинного eps, число от единицы отличимо, но в разности остается только несколько верных двоичных разрядов. "
        f"При b = 1e8 школьная формула дает {bad:.3e} вместо {exact:.3e}, относительная ошибка около 25%. "
        "Формула 2c / (-b - sqrt(b^2 - 4ac)) близкие числа не вычитает, ошибка остается на уровне eps."
    )


def task12():
    section("Задача 12. Сумма миллиона значений 0.1")
    arr = [0.1] * 10**6
    ref = 1e5

    def naive(values):
        total = 0.0
        for value in values:
            total += value
        return total

    results = [
        ("наивный цикл", naive(arr)),
        ("sum", sum(arr)),
        ("math.fsum", math.fsum(arr)),
    ]
    rows = []
    errors = {}
    for name, value in results:
        delta = abs(value - ref)
        errors[name] = delta
        rows.append((name, f"{value:.12g}", sci(delta), sci(delta / ref)))
    print_table(("способ", "сумма", "Delta", "delta"), rows)
    print(f"эталон 1e5 = {ref:.1f}")
    print(
        f"Наивный цикл ошибся на {errors['наивный цикл']:.3e}. "
        f"sum и math.fsum на этом наборе дали ровно {ref:.0f}, их абсолютная ошибка 0. "
        "Точнее оба библиотечных способа: ошибка цикла здесь больше на много порядков, "
        "потому что он копит округление на каждом из миллиона шагов, а fsum компенсирует хвост."
    )


def task13():
    section("Задача 13. Порядок суммирования")
    half = 10**6 // 2
    small = [1e-10] * half
    large = [1e6] * half

    def naive(values):
        total = 0.0
        for value in values:
            total += value
        return total

    ref = math.fsum(small + large)
    first_small = naive(small + large)
    first_large = naive(large + small)
    rows = [
        ("сначала маленькие", f"{first_small:.16g}", sci(first_small - ref), sci(relative_error(first_small, ref))),
        ("сначала большие", f"{first_large:.16g}", sci(first_large - ref), sci(relative_error(first_large, ref))),
        ("math.fsum", f"{ref:.16g}", "0", "0"),
    ]
    print_table(("порядок", "сумма", "отклонение от fsum", "delta"), rows)
    print(
        "Сумма маленьких равна 5e-5. Если сложить их первыми, этот кусок еще помещается в ответ и совпадает с fsum. "
        "Если сначала набрать большие числа около 5e11, шаг сетки float уже больше 5e-5, и маленькие слагаемые пропадают. "
        "Лучше складывать от маленьких к большим либо брать math.fsum: иначе вклад мелких чисел теряется у больших."
    )


def task14():
    section("Задача 14. Рост погрешности при умножении")
    steps = 10000
    factor = 1.0001
    x = 1.0
    errors = np.empty(steps)
    passed = {}
    limits = (1e-9, 1e-6, 1e-3)
    for i in range(1, steps + 1):
        x *= factor
        exact = math.exp(i * math.log(factor))
        err = relative_error(x, exact)
        errors[i - 1] = err
        for limit in limits:
            if limit not in passed and err > limit:
                passed[limit] = i
    exact_end = math.exp(steps * math.log(factor))
    print(f"после {steps} шагов x = {x:.10g}, эталон = {exact_end:.10g}")
    print(f"итоговая delta = {errors[-1]:.6e}")
    for limit in limits:
        step = passed.get(limit)
        if step is None:
            print(f"порог {limit:.0e} за {steps} шагов не пройден")
        else:
            print(f"delta превысила {limit:.0e} на шаге {step}")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    xs = np.arange(1, steps + 1)
    plot_err = errors.copy()
    plot_err[plot_err <= 0] = np.nan
    ax.semilogy(xs, plot_err, color="C0", linewidth=1.2, label="относительная ошибка")
    ax.set_ylim(5e-17, 5e-14)
    ax.set_xlabel("номер шага")
    ax.set_ylabel("относительная погрешность")
    ax.set_title("x = x * 1.0001, порог 1e-9 выше графика")
    ax.grid(True, which="both", alpha=0.35)
    ax.legend(loc="lower right")
    save_fig(fig, HERE / "zadacha14.png")
    if passed:
        text = ", ".join(f"{limit:.0e} на шаге {passed[limit]}" for limit in limits if limit in passed)
        print(f"Пороги, которые успели пройтись: {text}.")
    else:
        print("Пороги 1e-9, 1e-6 и 1e-3 за 10000 шагов не пройдены.")
    if errors[-1] > 0:
        for limit in limits:
            if limit not in passed:
                n_star = steps * limit / errors[-1]
                print(f"если рост останется как n * eps, порог {limit:.0e} около шага {n_star:.3e}")
    print(
        f"Максимальная относительная ошибка на отрезке {errors.max():.3e}. "
        "Каждый шаг добавляет примерно машинный eps, за 10000 умножений это все еще около 1e-14. "
        "Пороги из условия далеко: множитель 1.0001 не вычитает близкие числа, ошибка копится медленно, а не взрывается."
    )


def task15():
    section("Задача 15. Float, Decimal и копейки")
    n = 10**6
    total_float = 0.0
    for _ in range(n):
        total_float += 0.01
    with localcontext() as ctx:
        ctx.prec = 28
        total_dec = Decimal(0)
        step = Decimal("0.01")
        for _ in range(n):
            total_dec += step
        dec_value = float(total_dec)
    kopecks = 0
    for _ in range(n):
        kopecks += 1
    rub_int = kopecks / 100
    gap = total_float - dec_value
    rel = abs(gap) / dec_value
    print(f"float: {total_float:.16f}")
    print(f"Decimal(28): {total_dec}")
    print(f"целые копейки: {kopecks} коп. = {rub_int:.2f} руб.")
    print(f"расхождение float и Decimal: {gap:.6e} руб., {rel * 100:.6e}%")
    print(
        "Правильный бухгалтерский итог 10000.00 рубля: миллион раз по одной копейке. "
        "Decimal с 28 знаками и счет в целых копейках дают ровно это число. "
        "Float отъезжает на доли копейки, потому что 0.01 не лежит в двоичной сетке. "
        "В финансовых системах float не используют: ошибка систематическая и всплывает в сверке."
    )


def task16():
    section("Задача 16. Среднее случайных чисел")
    rng = np.random.default_rng(7)
    data = rng.random(10**5)
    values = data.tolist()

    def naive(arr):
        total = 0.0
        for value in arr:
            total += value
        return total / len(arr)

    means = {
        "цикл": naive(values),
        "sum": sum(values) / len(values),
        "math.fsum": math.fsum(values) / len(values),
        "numpy.mean": float(np.mean(data)),
    }
    ref = means["math.fsum"]
    rows = []
    for name, value in means.items():
        gap = value - ref
        rows.append((name, f"{value:.16f}", sci(gap), f"{gap / EPS:.3f}"))
    print_table(("метод", "среднее", "минус fsum", "в единицах eps"), rows)
    print(f"машинный eps = {EPS:.6e}, чисел {len(values)}")
    print(
        "Самым точным ориентиром здесь взят math.fsum: он компенсирует накопление. "
        "numpy.mean быстрый и обычно близок к нему, но считает сумму своим порядком и может отойти на доли eps. "
        "Наивный цикл на 1e5 числах из (0, 1) тоже остается в пределах нескольких eps, "
        "потому что слагаемые одного масштаба и их немного относительно 1/eps."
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
        print(f"dz4 погрешность и округление, numpy {np.__version__}, eps {EPS:.6e}")
        pairs = task1()
        task2()
        task3(pairs)
        task4()
        task5()
        task6()
        task7()
        task8()
        task9()
        task10()
        task11()
        task12()
        task13()
        task14()
        task15()
        task16()
        print()
        print(f"отчет {OUT.name}")
    finally:
        sys.stdout = original
        log.close()


if __name__ == "__main__":
    main()
