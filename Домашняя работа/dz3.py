import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "dz3_vyvod.txt"


def task01():
    print("Задача 1")
    arr = np.arange(60).reshape(3, 4, 5)
    print("shape", arr.shape)
    print("ndim", arr.ndim)
    print("size", arr.size)
    print("dtype", arr.dtype)
    print("strides", arr.strides)
    print("C_CONTIGUOUS", arr.flags["C_CONTIGUOUS"])
    print(
        "strides (160, 40, 8): шаг по оси 0 в байтах 160 (4*5*8), по оси 1 40 (5*8), по оси 2 8. "
        "size=60 потому что 3*4*5 элементов. reshape только меняет вид в памяти."
    )
    print()


def task02():
    print("Задача 2")
    a = np.array([1, 2, 3, 4])
    print("a / 2", a / 2)
    print("a // 2", a // 2)
    print("a / 2.0", a / 2.0)
    print("a после деления", a)
    print("a.dtype", a.dtype)
    print("(a / 2).dtype", (a / 2).dtype)
    print("(a // 2).dtype", (a // 2).dtype)
    b = np.array([1, 2, 3], dtype=np.int8)
    r = b + 127
    print("b + 127", r, "dtype", r.dtype)
    print(
        "a / 2 создает новый float массив, исходный a не трогается. b + 127 в int8 переполняется "
        "по модулю 256 без ошибки, NumPy молча режет биты."
    )
    print()


def task03():
    print("Задача 3")
    e32 = float(np.float32(0.1)) - 0.1
    e64 = float(np.float64(0.1)) - 0.1
    print("float32 err repr", repr(e32))
    print("float32 err fmt", f"{e32:.20e}")
    print("float64 err repr", repr(e64))
    print("float64 err fmt", f"{e64:.20e}")
    ratio = abs(e32) / abs(e64) if e64 != 0 else float("inf")
    print("ratio", ratio)
    print(
        "float32 ошибка примерно в тысячу раз больше. float32 норм для графики и больших объемов, "
        "для итераций и накопления лучше float64."
    )
    print()


def task04():
    print("Задача 4")
    z64 = np.zeros((2, 3), dtype=np.float64)
    z32 = np.zeros((2, 3), dtype=np.float32)
    o16 = np.ones((2, 3), dtype=np.int16)
    u8 = np.full((2, 3), 7, dtype=np.uint8)
    for name, m in ("z64", z64), ("z32", z32), ("o16", o16), ("u8", u8):
        print(name, "dtype", m.dtype, "nbytes", m.nbytes)
    big64 = 1000 * 1000 * 8
    big32 = 1000 * 1000 * 4
    print("1000x1000 float64 байт", big64, "float32 байт", big32, "экономия", big64 - big32)
    print("Меньший dtype экономит память в 2 раза для float32, но теряет точность и диапазон.")
    print()


def task05():
    print("Задача 5")
    a = np.arange(24)
    base = a.copy()
    shapes = [(4, 6), (2, 3, 4), (2, 2, 6), (24,)]
    cur = a
    for sh in shapes:
        cur = cur.reshape(sh)
        print("shape", cur.shape, "equal ravel", np.array_equal(base, cur.ravel()))
    print(
        "Пока массив C-contiguous, reshape это view с новыми strides. Копия нужна при reshape "
        "неупорядоченных данных или с параметром order, несовместимым с памятью."
    )
    print()


def task06():
    print("Задача 6")
    M = np.arange(12).reshape(3, 4)
    f = M.flatten()
    r = M.ravel()
    print("f.base is None", f.base is None)
    print("r.base is M", r.base is M)
    f[0] = 999
    r[1] = 888
    print("M после изменений", M)
    print("ravel view меняет M, flatten копия нет. flatten когда нужна изоляция, ravel для скорости.")
    print()


def task07():
    print("Задача 7")
    v = np.arange(5)
    a = v[:, None]
    b = v[None, :]
    c = np.squeeze(v[:, None])
    t = np.arange(6).reshape(2, 3).T
    print("v[:, None] shape", a.shape, "столбец из вектора")
    print("v[None, :] shape", b.shape, "строка из вектора")
    print("squeeze shape", c.shape, "убрали ось длины 1")
    print("transpose shape", t.shape, "t", t)
    G = v[:, None] + v[None, :]
    print("outer sum shape", G.shape, "matrix", G)
    print("Это таблица сумм i+j, broadcasting по двум осям.")
    print()


def task08():
    print("Задача 8")
    A = np.arange(6).reshape(2, 3)
    B = A.T
    print("B.base is A", B.base is A)
    B[0, 1] = 999
    print("A после B[0,1]=999", A)
    print("T меняет strides, данные те же. Запись в B пишет в память A.")
    print()


def task09():
    print("Задача 9")
    A = np.arange(6).reshape(2, 3)
    B = np.arange(6).reshape(3, 2)
    print("A@B shape", (A @ B).shape, A @ B)
    print("A.T@B.T shape", (A.T @ B.T).shape, A.T @ B.T)
    print("A*A shape", (A * A).shape, A * A)
    try:
        print("A*B", A * B)
    except ValueError as exc:
        print("A*B ошибка", exc)
    D = np.diag(np.arange(1, 4))
    x = np.arange(1, 4)
    print("diag @ x", D @ x)
    print("diag * x", D * x)
    print("* поэлементно, @ матричное. Для диагонали оба совпадают с поэлементным умножением.")
    print()


def task10():
    print("Задача 10")
    M = np.arange(12).reshape(3, 4)
    print("M", M)
    s0 = M.sum(axis=0)
    s1 = M.sum(axis=1)
    print("sum axis=0 столбцы", s0)
    print("sum axis=1 строки", s1)
    print("mean axis=0", M.mean(axis=0))
    print("mean axis=1", M.mean(axis=1))
    print("argmax axis=0 индекс строки в столбце", M.argmax(axis=0))
    print("argmax axis=1 индекс столбца в строке", M.argmax(axis=1))
    check = np.arange(12).reshape(3, 4)
    print("проверка sum(axis=0)", check.sum(axis=0), "= сумма каждого столбца")
    print()


def task11():
    print("Задача 11")
    X = np.random.default_rng(42).normal(size=(5, 3))
    m0 = X.mean(axis=0)
    m0k = X.mean(axis=0, keepdims=True)
    print("mean axis=0 shape", m0.shape, "keepdims shape", m0k.shape)
    c1 = X - m0
    c2 = X - m0k
    print("X - mean shapes", c1.shape, c2.shape)
    std1 = X.std(axis=1)
    std1k = X.std(axis=1, keepdims=True)
    Z = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    print("row means", Z.mean(axis=1))
    print("row std", Z.std(axis=1))
    print("keepdims оставляет ось длиной 1, чтобы broadcasting вычитал среднее по каждой строке, а не сжимал форму.")
    print()


def task12():
    print("Задача 12")
    a = np.arange(10)
    b = a[2:5]
    b[0] = 999
    print("a после b view", a)
    c = a[2:5].copy()
    c[0] = 111
    print("a после c copy", a)
    print("Срез view портит исходник, copy безопасен. View экономит память на больших данных.")
    print()


def task13():
    print("Задача 13")
    a = np.random.default_rng(0).normal(size=20)
    print("a>0 count", (a > 0).sum())
    print("(-1,1) count", ((a > -1) & (a < 1)).sum())
    print("fancy", a[[0, 5, 10, 15]])
    print("|a|>2 count", (np.abs(a) > 2).sum())
    a[a < 0] = 0
    print("after zero neg", a)
    try:
        _ = a[a > 0] & (a < 1)
        print("bad mask unexpectedly worked")
    except Exception as exc:
        print("bad mask error", type(exc).__name__, exc)
    print("Нужны скобки: сначала маски, потом &, иначе сравниваются массивы и число.")
    print()


def task14():
    print("Задача 14")
    X = np.random.default_rng(1).normal(size=(100, 3))
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    X_norm = (X - mu) / sigma
    print("col means", X_norm.mean(axis=0))
    print("col std", X_norm.std(axis=0))
    diff = X_norm[:, None, :] - X_norm[None, :, :]
    D = np.sqrt((diff * diff).sum(axis=2))
    print("D shape", D.shape)
    print("diag max", np.max(np.abs(np.diag(D))))
    print("sym max", np.max(np.abs(D - D.T)))
    print()


def task15():
    print("Задача 15")
    rng = np.random.default_rng(42)
    raw = rng.normal(loc=20, scale=2, size=(30, 4))
    raw[7, 2] = 100.0
    print("1 shape", raw.shape, "dtype", raw.dtype, "size", raw.size)
    mask = np.abs(raw - raw.mean(axis=0)) > 3 * raw.std(axis=0)
    print("2 outliers count", mask.sum())
    cleaned = raw.astype(np.float64).copy()
    cleaned[mask] = np.nan
    col_mean = np.nanmean(cleaned, axis=0)
    fixed = np.where(mask, col_mean, cleaned)
    print("3 fixed outlier cell", fixed[7, 2])
    t1 = fixed.T
    back = t1.T
    print("4 transpose equal", np.array_equal(fixed, back))
    flat = fixed.ravel()
    restored = flat.reshape(30, 4)
    print("5 ravel reshape equal", np.array_equal(fixed, restored))
    print("6 mean", fixed.mean(axis=0), "std", fixed.std(axis=0))
    mu = fixed.mean(axis=0)
    sd = fixed.std(axis=0)
    norm = (fixed - mu) / sd
    print("7 norm mean", norm.mean(axis=0), "std", norm.std(axis=0))
    print(
        "copy понадобился при замене выбросов и nan. broadcasting в шагах 7 и 14. "
        "Ошибка формы была бы без keepdims при нормировке строк. reshape требует size 120."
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
        print("dz3 numpy", "numpy", np.__version__)
        print()
        task01()
        task02()
        task03()
        task04()
        task05()
        task06()
        task07()
        task08()
        task09()
        task10()
        task11()
        task12()
        task13()
        task14()
        task15()
    finally:
        sys.stdout = original
        log.close()


if __name__ == "__main__":
    main()