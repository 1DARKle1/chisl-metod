import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "dz2_vyvod.txt"


def section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def task17():
    section("Задача 17. Число верных цифр")
    a = 81.359
    delta = 0.04
    print(f"a = {a}, абсолютная погрешность = {delta}")
    places = [
        ("десятки", 10.0, "8"),
        ("единицы", 1.0, "1"),
        ("десятые", 0.1, "3"),
        ("сотые", 0.01, "5"),
        ("тысячные", 0.001, "9"),
    ]
    correct = 0
    for name, unit, digit in places:
        half = 0.5 * unit
        ok = delta <= half
        mark = "да" if ok else "нет"
        print(f"цифра {digit}, разряд {name}: половина единицы разряда = {half}, верная: {mark}")
        if ok:
            correct += 1
        else:
            break
    rel = delta / abs(a)
    m = 0
    while rel <= 0.5 * 10 ** (-(m + 1)):
        m += 1
    print(f"относительная погрешность = {rel:.6e}")
    print(f"по правилу delta <= 0.5 * 10^(-m) тоже получается m = {m}")
    print(f"Ответ: {correct} верные цифры.")
    print(
        "Цифра верная в узком смысле, если абсолютная погрешность не больше "
        "половины единицы ее разряда. Погрешность 0.04 меньше 0.05 и больше 0.005, "
        "поэтому верны десятки, единицы и десятые: цифры 8, 1 и 3. Сотые уже неверные."
    )


def task18():
    section("Задача 18. Сумма и разность")
    x, dx = 35.49, 0.002
    y, dy = 1.27, 0.003
    total = x + y
    diff = x - y
    d_both = dx + dy
    print(f"x = {x} +/- {dx}, y = {y} +/- {dy}")
    print(f"x + y = {total:.2f} +/- {d_both:.3f}")
    print(f"x - y = {diff:.2f} +/- {d_both:.3f}")
    print(f"относительная погрешность суммы = {d_both / abs(total):.3e}")
    print(f"относительная погрешность разности = {d_both / abs(diff):.3e}")
    print(
        "Абсолютные погрешности складываются и у суммы, и у разности. "
        f"Сумма равна {total:.2f} +/- {d_both:.3f}, разность равна {diff:.2f} +/- {d_both:.3f}."
    )


def task27():
    section("Задача 27. Интеграл от sqrt(x)")
    exact = (2.0 / 3.0) * (2.0 ** 1.5 - 1.0)
    approx = 1.2188
    delta = abs(exact - approx)
    rel = delta / abs(exact)
    print("отрезок [1, 2], приближение 1.2188")
    print(f"точное значение (2/3) * (2^(3/2) - 1) = {exact:.12f}")
    print(f"абсолютная погрешность = {delta:.6e}")
    print(f"относительная погрешность = {rel:.6e}")
    print(f"относительная погрешность в процентах = {rel * 100:.4f}%")
    print(
        "Точный интеграл больше приближения примерно на 1.514e-4. "
        f"Относительная погрешность {rel * 100:.4f}% от точного значения."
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
        print("dz2. Абсолютная и относительная погрешность")
        task17()
        task18()
        task27()
        print()
        print(f"отчет {OUT.name}")
    finally:
        sys.stdout = original
        log.close()


if __name__ == "__main__":
    main()
