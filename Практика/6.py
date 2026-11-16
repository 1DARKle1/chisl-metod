import timeit
import tracemalloc
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Segoe UI"


# Задача 1

print("=" * 60)
print("Задача 1. Проверка вхождения: list и set")
print("=" * 60)

n_values = [100, 1000, 10000]
number = 1000
repeat = 5
target = -1

time_list = []
time_set = []

for n in n_values:
    data_list = list(range(n))
    data_set = set(range(n))

    times_list = timeit.repeat(
        "target in data_list",
        globals={"target": target, "data_list": data_list},
        number=number,
        repeat=repeat,
    )
    times_set = timeit.repeat(
        "target in data_set",
        globals={"target": target, "data_set": data_set},
        number=number,
        repeat=repeat,
    )

    best_list = min(times_list) / number * 1_000_000
    best_set = min(times_set) / number * 1_000_000

    time_list.append(best_list)
    time_set.append(best_set)

    print(f"n = {n}")
    print(f"  list: {best_list:10.3f} мкс на одну проверку")
    print(f"  set:  {best_set:10.3f} мкс на одну проверку")
    print(f"  set быстрее в {best_list / best_set:.1f} раз")
    print()

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(n_values, time_list, "o-", label="x in list", linewidth=2)
ax.plot(n_values, time_set, "s-", label="x in set", linewidth=2)
ax.set_xlabel("Размер коллекции (n)", fontsize=12)
ax.set_ylabel("Время одной проверки (мкс)", fontsize=12)
ax.set_title("Поиск отсутствующего элемента: list и set", fontsize=14)
ax.set_yscale("log")
ax.legend(fontsize=11)
ax.grid(True, which="both", alpha=0.2)
plt.tight_layout()
fig.savefig("zadanie6_list_vs_set.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("График сохранён: zadanie6_list_vs_set.png")
print()


# Задача 2

print("=" * 60)
print("Задача 2. Список квадратов: цикл, comprehension, map")
print("=" * 60)

N_values = [100_000, 1_000_000]

stmt_append = "out = []\nfor i in range(N):\n    out.append(i * i)"
stmt_comp = "out = [i * i for i in range(N)]"
stmt_map = "out = list(map(lambda i: i * i, range(N)))"

names = ["цикл + append", "list comprehension", "map + lambda"]
stmts = [stmt_append, stmt_comp, stmt_map]

res_time = {name: [] for name in names}
res_mem = {name: [] for name in names}

for N in N_values:
    print(f"N = {N}")
    for name, stmt in zip(names, stmts):
        times = timeit.repeat(stmt, globals={"N": N}, number=1, repeat=5)
        best_ms = min(times) * 1000

        tracemalloc.start()
        exec(stmt, {"N": N})
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak / 1024 / 1024

        res_time[name].append(best_ms)
        res_mem[name].append(peak_mb)

        print(f"  {name:20s}  время={best_ms:8.2f} мс  память={peak_mb:6.2f} МБ")
    print()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

for name in names:
    ax1.plot(N_values, res_time[name], "o-", label=name, linewidth=2)
ax1.set_xlabel("N", fontsize=12)
ax1.set_ylabel("Время (мс)", fontsize=12)
ax1.set_title("Время создания списка квадратов", fontsize=13)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

x = list(range(len(N_values)))
width = 0.25
for i, name in enumerate(names):
    ax2.bar([pos + (i - 1) * width for pos in x], res_mem[name], width, label=name, alpha=0.85)
ax2.set_xticks(x)
ax2.set_xticklabels([f"N={N}" for N in N_values])
ax2.set_ylabel("Пиковая память (МБ)", fontsize=12)
ax2.set_title("Память при создании списка", fontsize=13)
ax2.legend(fontsize=10)
ax2.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
fig.savefig("zadanie6_squares.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("График сохранён: zadanie6_squares.png")
print()

print("Вывод:")
print("1. По памяти все три способа равны: на каждом N пик один и тот же.")
print("   Память задаёт готовый список, а не то, как его собрали.")
print("2. По времени в этом запуске:")
for N, i in zip(N_values, range(len(N_values))):
    order = sorted(names, key=lambda name: res_time[name][i])
    parts = ", ".join(f"{name} {res_time[name][i]:.2f} мс" for name in order)
    print(f"   N = {N}: {parts}")
print("3. list comprehension обходится без вызова append на каждом шаге,")
print("   поэтому обычно он быстрее обычного цикла.")
print("   map + lambda медленнее: на каждый элемент вызывается lambda.")
if all(res_time["map + lambda"][i] > res_time["list comprehension"][i] for i in range(len(N_values))):
    print("   В этом запуске map + lambda и правда медленнее comprehension на обоих N.")
if all(res_time["list comprehension"][i] <= res_time["цикл + append"][i] for i in range(len(N_values))):
    print("   Comprehension не медленнее цикла ни на одном из двух N.")
