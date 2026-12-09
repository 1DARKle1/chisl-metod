import timeit
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SHOTS = HERE / "screenshots"
NS = (100, 1_000, 10_000, 100_000)
CHECKS = 1000
REPEAT = 5
TARGET = -1


def us_per_check(data, target):
    timer = timeit.Timer("target in data", globals={"target": target, "data": data})
    best = min(timer.repeat(REPEAT, CHECKS))
    return best / CHECKS * 1_000_000


def main():
    rows = []
    list_us = []
    set_us = []
    dict_us = []
    for n in NS:
        data_list = list(range(n))
        data_set = set(range(n))
        data_dict = {i: i for i in range(n)}
        t_list = us_per_check(data_list, TARGET)
        t_set = us_per_check(data_set, TARGET)
        t_dict = us_per_check(data_dict, TARGET)
        list_us.append(t_list)
        set_us.append(t_set)
        dict_us.append(t_dict)
        rows.append(
            (
                n,
                t_list,
                t_set,
                t_dict,
                t_list / t_set if t_set else float("inf"),
                t_list / t_dict if t_dict else float("inf"),
            )
        )

    print("n\tlist us\tset us\tdict us\tlist/set\tlist/dict")
    for n, tl, ts, td, r1, r2 in rows:
        print(f"{n}\t{tl:.3f}\t{ts:.3f}\t{td:.3f}\t{r1:.1f}\t{r2:.1f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(NS, list_us, "o-", label="list")
    ax.plot(NS, set_us, "s-", label="set")
    ax.plot(NS, dict_us, "^-", label="dict")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("мкс на одну проверку")
    ax.set_title("in: list vs set vs dict")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    SHOTS.mkdir(exist_ok=True)
    out = SHOTS / "hw1_search.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"график {out}")
    print(
        "list растет с n, set и dict почти плоские. dict чуть тяжелее set из за пар ключ значение. "
        "Ищем -1, худший случай для list."
    )


if __name__ == "__main__":
    main()