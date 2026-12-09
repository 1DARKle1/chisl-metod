import timeit
import tracemalloc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SHOTS = HERE / "screenshots"
N_VALUES = (50_000, 200_000, 800_000)
REPEAT = 5

STMTS = (
    ("append", "out = []\nfor i in range(N):\n    out.append(i * i)"),
    ("comp", "out = [i * i for i in range(N)]"),
    ("map", "out = list(map(lambda i: i * i, range(N)))"),
)


def min_time(stmt, n):
    timer = timeit.Timer(stmt, globals={"N": n})
    return min(timer.repeat(REPEAT, 1))


def peak_mb(stmt, n):
    tracemalloc.start()
    exec(stmt, {"N": n})
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / (1024 * 1024)


def main():
    times = {name: [] for name, _ in STMTS}
    mems = {name: [] for name, _ in STMTS}
    for n in N_VALUES:
        for name, stmt in STMTS:
            times[name].append(min_time(stmt, n))
            mems[name].append(peak_mb(stmt, n))
        print(f"N={n}")
        for name, _ in STMTS:
            print(f"  {name} time {times[name][-1]:.4f} s mem {mems[name][-1]:.2f} MiB")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for name, _ in STMTS:
        ax1.plot(N_VALUES, times[name], "o-", label=name)
    ax1.set_xlabel("N")
    ax1.set_ylabel("секунды")
    ax1.set_title("время")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    x = list(range(len(N_VALUES)))
    width = 0.25
    for i, (name, _) in enumerate(STMTS):
        offset = (i - 1) * width
        ax2.bar([xi + offset for xi in x], mems[name], width, label=name)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"N={n}" for n in N_VALUES])
    ax2.set_ylabel("пик MiB")
    ax2.set_title("память tracemalloc")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    SHOTS.mkdir(exist_ok=True)
    out = SHOTS / "hw2_squares.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"график {out}")
    print("(a) память почти одинакова: один и тот же список int на выходе.")
    print("(b) comprehension быстрее: меньше вызовов append в интерпретаторе.")
    print("(c) map+lambda медленнее: lambda на каждый элемент.")
    print("(d) генератор дал бы константную память, список не держал бы все квадраты сразу.")


if __name__ == "__main__":
    main()