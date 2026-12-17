import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "dz13_vyvod.txt"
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


def r2_score(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot


def rmse(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def least_squares_linear(x, y, weights=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if weights is None:
        weights = np.ones_like(x)
    else:
        weights = np.asarray(weights, dtype=float)
    sw = np.sum(weights)
    swx = np.sum(weights * x)
    swy = np.sum(weights * y)
    swxx = np.sum(weights * x * x)
    swxy = np.sum(weights * x * y)
    slope = (sw * swxy - swx * swy) / (sw * swxx - swx * swx)
    intercept = (swy - slope * swx) / sw
    return float(slope), float(intercept)


def task1():
    section("Задача 1. Взвешенный МНК")
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 10.0, 25)
    eps = np.empty(25)
    eps[:10] = rng.normal(0.0, 0.5, 10)
    eps[10:] = rng.normal(0.0, 3.0, 15)
    y = 4.0 * x - 1.0 + eps
    sigma = np.array([0.5] * 10 + [3.0] * 15)
    weights = 1.0 / sigma**2

    a_ols, b_ols = least_squares_linear(x, y)
    a_w, b_w = least_squares_linear(x, y, weights)
    coef_np = np.polyfit(x, y, 1)
    sw = np.sqrt(weights)
    design = np.column_stack([x, np.ones_like(x)])
    coef_w = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)[0]

    pred_ols = a_ols * x + b_ols
    pred_w = a_w * x + b_w
    rows = [
        ("обычный МНК", f"{a_ols:.4f}", f"{b_ols:.4f}", f"{r2_score(y, pred_ols):.4f}", f"{rmse(y, pred_ols):.4f}"),
        ("взвешенный МНК", f"{a_w:.4f}", f"{b_w:.4f}", f"{r2_score(y, pred_w):.4f}", f"{rmse(y, pred_w):.4f}"),
        ("истина", "4", "-1", "-", "-"),
    ]
    print_table(("метод", "a", "b", "R^2", "RMSE"), rows)
    print(f"polyfit обычный: a = {coef_np[0]:.6f}, b = {coef_np[1]:.6f}")
    print(f"lstsq взвешенный: a = {coef_w[0]:.6f}, b = {coef_w[1]:.6f}")
    print(f"|формула - lstsq| по a, b: {abs(a_w - coef_w[0]):.3e}, {abs(b_w - coef_w[1]):.3e}")
    err_a_ols, err_b_ols = abs(a_ols - 4.0), abs(b_ols + 1.0)
    err_a_w, err_b_w = abs(a_w - 4.0), abs(b_w + 1.0)
    rmse10_ols = rmse(y[:10], pred_ols[:10])
    rmse10_w = rmse(y[:10], pred_w[:10])
    print(f"|a - 4| обычный {err_a_ols:.4f}, взвешенный {err_a_w:.4f}")
    print(f"|b + 1| обычный {err_b_ols:.4f}, взвешенный {err_b_w:.4f}")
    print(f"RMSE на первых 10 точках: обычный {rmse10_ols:.4f}, взвешенный {rmse10_w:.4f}")

    grid = np.linspace(0, 10, 200)
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.scatter(x[:10], y[:10], marker="o", label="sigma = 0.5", zorder=3)
    ax.scatter(x[10:], y[10:], marker="s", label="sigma = 3", zorder=3)
    ax.plot(grid, 4 * grid - 1, "k-", linewidth=1.6, label="истина 4x - 1")
    ax.plot(grid, a_ols * grid + b_ols, label="обычный МНК")
    ax.plot(grid, a_w * grid + b_w, label="взвешенный МНК")
    ax.set_title("Задача 1. Прямые МНК")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.35)
    ax.legend()
    save_fig(fig, HERE / "task1_model.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True)
    for ax, pred, title in (
        (axes[0], pred_ols, "остатки, обычный МНК"),
        (axes[1], pred_w, "остатки, взвешенный МНК"),
    ):
        resid = y - pred
        ax.scatter(x[:10], resid[:10], marker="o", label="sigma = 0.5")
        ax.scatter(x[10:], resid[10:], marker="s", label="sigma = 3")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("остаток")
        ax.grid(True, alpha=0.35)
        ax.legend()
    save_fig(fig, HERE / "task1_residuals.png")
    print(
        f"На этой выборке к (4, -1) ближе обычный МНК: |a-4| = {err_a_ols:.3f} против {err_a_w:.3f}, "
        f"|b+1| = {err_b_ols:.3f} против {err_b_w:.3f}. "
        "Взвешенный метод почти не слушает 15 шумных точек, и по одним 10 точным свободный член здесь уехал сильнее. "
        "Одной реализации мало: в среднем веса 1/sigma^2 разумнее, если шум независимый и дисперсия известна. "
        f"RMSE по всем точкам почти одинаковый, около {rmse(y, pred_ols):.2f}, его делают точки с sigma = 3. "
        f"На первых 10 точках RMSE обычного {rmse10_ols:.3f}, взвешенного {rmse10_w:.3f}. "
        "На графике остатков разброс второй группы заметно больше у обоих методов."
    )


def task2():
    section("Задача 2. Степень полинома")
    rng = np.random.default_rng(4)
    x = rng.uniform(-3.0, 3.0, 50)
    noise = rng.normal(0.0, np.sqrt(2.0), 50)
    y = x**3 - 2 * x**2 + x + 5 + noise
    true = lambda t: t**3 - 2 * t**2 + t + 5
    degrees = [1, 2, 3, 4, 5]
    coefs = {}
    rows = []
    grid = np.linspace(-3, 3, 400)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.scatter(x, y, color="0.35", s=22, label="точки", zorder=3)
    ax.plot(grid, true(grid), "k-", linewidth=1.8, label="истина")
    for degree in degrees:
        coef = np.polyfit(x, y, degree)
        coefs[degree] = coef
        pred = np.polyval(coef, x)
        mark = "да, x^3 - 2x^2 + x + 5" if degree == 3 else "-"
        rows.append((degree, f"{r2_score(y, pred):.4f}", f"{rmse(y, pred):.4f}", mark))
        ax.plot(grid, np.polyval(coef, grid), label=f"степень {degree}")
    print("шум N(0, 2): дисперсия 2, в rng.normal scale = sqrt(2)")
    print_table(("степень", "R^2", "RMSE", "совпадает с истиной"), rows)
    for degree in degrees:
        text = ", ".join(f"{c:.4g}" for c in coefs[degree])
        print(f"коэффициенты степени {degree}, старшая первая: {text}")
    ax.set_title("Задача 2. Полиномы степеней 1-5")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.35)
    ax.legend()
    save_fig(fig, HERE / "task2_poly.png")

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.0), sharey=True)
    for ax, degree in zip(axes, (1, 3, 5)):
        resid = y - np.polyval(coefs[degree], x)
        ax.scatter(x, resid, s=18)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"остатки, степень {degree}")
        ax.set_xlabel("x")
        ax.grid(True, alpha=0.35)
    axes[0].set_ylabel("остаток")
    save_fig(fig, HERE / "task2_residuals.png")

    x_out = 4.0
    y_true = true(x_out)
    y5 = float(np.polyval(coefs[5], x_out))
    y3 = float(np.polyval(coefs[3], x_out))
    print(f"в точке x = 4 истина {y_true:.4f}, степень 3 дает {y3:.4f}, степень 5 дает {y5:.4f}")
    rmse3 = rmse(y, np.polyval(coefs[3], x))
    rmse5 = rmse(y, np.polyval(coefs[5], x))
    print(
        "Адекватна степень 3: коэффициенты близки к 1, -2, 1, 5, остатки без систематической дуги. "
        "У степени 1 остатки изгибаются, R^2 только около 0.78. "
        f"Степень 5 уменьшает RMSE совсем немного, с {rmse3:.4f} до {rmse5:.4f}. "
        "Лишние коэффициенты на этой выборке маленькие, не огромные, но это уже подгонка шума, а не новая зависимость. "
        f"При x = 4 истина {y_true:.0f}, степень 3 дает {y3:.2f}, степень 5 дает {y5:.2f}: снаружи отрезок обе ошибаются, старшая степень не лучше."
    )


def task3():
    section("Задача 3. Две переменные")
    rng = np.random.default_rng(5)
    x1 = rng.uniform(0.0, 5.0, 100)
    x2 = rng.uniform(0.0, 5.0, 100)
    eps = rng.normal(0.0, 1.0, 100)
    y = 2.0 * x1 + 3.0 * x2 + 4.0 + eps
    X = np.column_stack([np.ones(100), x1, x2])
    beta_solve = np.linalg.solve(X.T @ X, X.T @ y)
    beta_lstsq = np.linalg.lstsq(X, y, rcond=None)[0]
    truth = np.array([4.0, 2.0, 3.0])
    names = ["beta0", "beta1", "beta2"]
    rows = []
    for i, name in enumerate(names):
        rows.append(
            (
                name,
                f"{beta_solve[i]:.4f}",
                f"{beta_lstsq[i]:.4f}",
                f"{truth[i]:.1f}",
                f"{abs(beta_solve[i] - truth[i]):.4f}",
            )
        )
    print_table(("коэффициент", "МНК", "NumPy lstsq", "истина", "ошибка"), rows)
    pred = X @ beta_solve
    print(f"R^2 = {r2_score(y, pred):.4f}, RMSE = {rmse(y, pred):.4f}")
    print(f"max |solve - lstsq| = {np.max(np.abs(beta_solve - beta_lstsq)):.3e}")

    X_no = np.column_stack([x1, x2])
    beta_no = np.linalg.lstsq(X_no, y, rcond=None)[0]
    pred_no = X_no @ beta_no
    print(f"без столбца единиц: beta1 = {beta_no[0]:.4f}, beta2 = {beta_no[1]:.4f}")
    print(f"R^2 без свободного члена = {r2_score(y, pred_no):.4f}, RMSE = {rmse(y, pred_no):.4f}")

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.scatter(pred, y, s=22, label="точки")
    lo = min(pred.min(), y.min())
    hi = max(pred.max(), y.max())
    ax.plot([lo, hi], [lo, hi], "k-", label="y = прогноз")
    ax.set_title("Задача 3. Наблюдение и прогноз")
    ax.set_xlabel("прогноз")
    ax.set_ylabel("наблюдение y")
    ax.grid(True, alpha=0.35)
    ax.legend()
    save_fig(fig, HERE / "task3_fit.png")

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.scatter(pred, y - pred, s=22)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("Задача 3. Остатки от прогноза")
    ax.set_xlabel("прогноз")
    ax.set_ylabel("остаток")
    ax.grid(True, alpha=0.35)
    save_fig(fig, HERE / "task3_residuals.png")
    print(
        "МНК с одной переменной и с двумя - одна и та же задача: минимизировать сумму квадратов невязки линейной модели. "
        "Формула beta = (X^T X)^{-1} X^T y не меняется, в X просто появляется еще один столбец. "
        "Столбец из единиц - это свободный член. Без него модель обязана проходить через ноль при x1 = x2 = 0, "
        "а истинный уровень равен 4, поэтому коэффициенты при x1 и x2 съезжают и R^2 падает. "
        "Нормальные уравнения решались через solve и lstsq, без явного обращения матрицы, ответы совпали."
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
        print(f"dz13 аппроксимация и МНК, numpy {np.__version__}")
        task1()
        task2()
        task3()
        print()
        print(f"отчет {OUT.name}")
    finally:
        sys.stdout = original
        log.close()


if __name__ == "__main__":
    main()
