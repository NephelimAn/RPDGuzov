"""Графики по тем же результатам, которые записываются в таблицу."""
import csv
from contextlib import contextmanager
from pathlib import Path

import data
import gradient
import piecewise

import numpy as np



@contextmanager
def problem_data(**changes):
    """Временно меняем задачу и обязательно восстанавливаем исходные данные."""
    original = {key: getattr(data, key) for key in changes}
    try:
        for key, value in changes.items():
            setattr(data, key, value)
        yield
    finally:
        for key, value in original.items():
            setattr(data, key, value)


def capacity_experiment(points=150):
    h = np.minimum(data.d, data.u)
    minimum, desired = float(data.l.sum()), float(h.sum())
    # Включаем точки переключения пользователей, чтобы линии не сглаживали изломы.
    order = np.argsort(-data.p, kind="stable")
    breakpoints = minimum + np.cumsum((h-data.l)[order])
    capacities = np.unique(np.r_[np.linspace(minimum, 1.2*desired, points),
                                 data.C, desired, breakpoints])
    plans = []
    for capacity in capacities:
        with problem_data(C=float(capacity)):
            plans.append(piecewise.solve()[0])
    return capacities, np.asarray(plans)


def quadratic_reference():
    """Независимый оптимум F2 из условий ККТ (одномерная бисекция)."""
    h = np.minimum(data.d, data.u)
    if h.sum() <= data.C:
        return h.copy()
    left, right = 0., float(np.max(2*data.p*(data.d-data.l)))
    for _ in range(100):
        mid = (left+right)/2
        x = np.clip(data.d-mid/(2*data.p), data.l, h)
        if x.sum() > data.C:
            left = mid
        else:
            right = mid
    return np.clip(data.d-right/(2*data.p), data.l, h)


def convergence_experiment():
    optimum = quadratic_reference()
    optimum_value = data.objective_quadratic(optimum)
    lipschitz = 2*data.p.max()
    curves = []
    for factor in (0.25, 0.5, 1., 1.9):
        history = []
        x, iterations = gradient.solve(alpha=factor/lipschitz, history=history)
        gaps = [max(0., float(data.objective_quadratic(v)-optimum_value)) for v in history]
        curves.append({"factor": factor, "gaps": np.asarray(gaps),
                       "iterations": iterations, "x": x})
    return curves


def scaling_experiment(dimensions=(4, 10, 30, 100, 200, 400), repeats=3):
    """Сетевые профили исходного варианта; общие задачи для всех методов."""
    from main import run_methods
    rng = np.random.default_rng(42)
    base_n = len(data.l)
    h = np.minimum(data.d, data.u)
    fraction = (data.C-data.l.sum()) / (h-data.l).sum()
    records = []
    for n in sorted(set((base_n, *dimensions))):
        if n == base_n:
            records.append((n, run_methods(repeats)))
            continue
        profiles = np.resize(np.arange(base_n), n)
        rng.shuffle(profiles)
        scale = rng.uniform(0.8, 1.2, n)
        l = data.l[profiles]*scale
        d = data.d[profiles]*scale
        u = data.u[profiles]*scale
        capacity = float(l.sum()+fraction*(np.minimum(d,u)-l).sum())
        with problem_data(l=l, d=d, u=u, p=data.p[profiles].copy(), C=capacity,
                          n=n, names=[f"Пользователь {i+1}" for i in range(n)]):
            records.append((n, run_methods(repeats)))
    return records


def section_geometry():
    """Двумерное сечение; все отмеченные оптимумы решены именно в нём."""
    if len(data.l) < 2:
        raise ValueError("Для сечения нужны хотя бы два пользователя")
    indices = np.array([1, 2] if len(data.l) >= 3 else [0, 1])
    a, s = data.ellipsoid_parameters()
    lower = data.l[indices]
    upper = np.minimum(data.d, data.u)[indices]
    center, axes = a[indices], s[indices]
    weights = data.p[indices]
    total = float(center.sum())

    def ellipse_solution(m, radii):
        # x=m+radii*y, ||y||<=1, radii@y=total-sum(m).
        g = radii
        y0 = g*(total-m.sum()) / (g@g)
        q = radii*weights
        direction = q-g*(g@q)/(g@g)
        length = np.linalg.norm(direction)
        radius = np.sqrt(max(0., 1.-y0@y0))
        return m+radii*(y0 if length < 1e-12 else y0+radius*direction/length)

    # Оптимум линейного критерия на отрезке прямоугольника.
    left = max(lower[0], total-upper[1])
    right = min(upper[0], total-lower[1])
    first = right if weights[0] >= weights[1] else left
    linear = np.array([first, total-first])
    # Отдельная геометрическая иллюстрация: эллипс, описанный вокруг
    # прямоугольника сечения. Это не допустимое множество основных методов.
    outer_center = (lower+upper)/2
    outer_axes = np.sqrt(2)*(upper-lower)/2
    return {"indices": indices, "lower": lower, "upper": upper,
            "center": center, "axes": axes, "total": total,
            "fixed": [(i, a[i]) for i in range(len(a)) if i not in indices],
            "outer_center": outer_center, "outer_axes": outer_axes,
            "linear": linear, "inner": ellipse_solution(center, axes),
            "outer": ellipse_solution(outer_center, outer_axes)}


def save_experiment_csv(output_dir, capacities, plans, curves, scaling):
    def write(filename, headers, rows):
        with (output_dir / filename).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(headers)
            writer.writerows(rows)
    write("capacity.csv", ["C, Мбит/с", *data.names],
          [[c, *x] for c, x in zip(capacities, plans)])
    write("convergence.csv", ["Шаг, доля 1/L", "Итерация", "F2(x)-F2*"],
          [[r["factor"], k, gap] for r in curves for k, gap in enumerate(r["gaps"])])
    write("scaling.csv", ["Пользователей", "Метод", "Среднее время, мс", "Итерации"],
          [[n, r["name"], r["time_ms"], r["iterations"]] for n, rows in scaling for r in rows])


def plot_reference_experiments(plt, results, output_dir):
    from matplotlib.patches import Ellipse, Rectangle
    figures = []

    def save(fig, filename):
        fig.savefig(output_dir / filename, dpi=160)
        figures.append(fig)

    # Аналог рисунка 2: группы методов, цвет каждого пользователя постоянен.
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    labels = [r["name"].replace("метод ", "метод\n") for r in results]+["Желаемая\nскорость"]
    values = np.vstack([r["x"] for r in results]+[data.d])
    positions = np.arange(len(labels))
    width = 0.8/len(data.names)
    for i, name in enumerate(data.names):
        ax.bar(positions-0.4+width*(i+0.5), values[:, i], width, label=name)
    ax.set(xticks=positions, xticklabels=labels, ylabel="Скорость, Мбит/с",
           title=f"Распределение скоростей разными методами (C = {data.C:g} Мбит/с)")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(ncol=2, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    save(fig, "allocation_methods.png")

    # Аналог рисунка 3: условные оптимумы в одном и том же сечении.
    g = section_geometry()
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    lower, upper = g["lower"], g["upper"]
    ax.add_patch(Rectangle(lower, *(upper-lower), fill=False, color="0.4", lw=1.5,
                           label="Интервальные ограничения"))
    for center, axes, color, style, label in [
        (g["center"], g["axes"], "tab:blue", "-", "Сечение вписанного эллипсоида"),
        (g["outer_center"], g["outer_axes"], "tab:blue", "--", "Описанный эллипс прямоугольника"),
    ]:
        ax.add_patch(Ellipse(center, * (2*axes), fill=False, color=color,
                             linestyle=style, lw=1.6, label=label))
    xmin = min(lower[0], g["outer_center"][0]-g["outer_axes"][0])
    xmax = max(upper[0], g["outer_center"][0]+g["outer_axes"][0])
    x = np.linspace(xmin, xmax, 100)
    ax.plot(x, g["total"]-x, color="tab:orange", label="Полное использование канала")
    for key, marker, color, label in [
        ("inner", "o", "tab:green", "ПО: оптимум на вписанном эллипсе"),
        ("outer", "s", "tab:red", "Оптимум на описанном эллипсе"),
        ("linear", "*", "goldenrod", "Линейный оптимум в сечении"),
    ]:
        ax.scatter(*g[key], marker=marker, color=color, s=110, zorder=5, label=label)
    i, j = g["indices"]
    fixed = ", ".join(f"x{k+1}={v:.4f}" for k, v in g["fixed"]) or "без фиксированных координат"
    ax.set(xlabel=f"{data.names[i]}: x{i+1}, Мбит/с", ylabel=f"{data.names[j]}: x{j+1}, Мбит/с",
           title="Сечение допустимого множества\n"+fixed)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.supxlabel("Точки — оптимумы в сечении; описанный эллипс может нарушать интервальные ограничения.", fontsize=9)
    save(fig, "feasible_slice.png")

    capacities, plans = capacity_experiment()
    curves = convergence_experiment()
    print("Расчёт зависимости времени от числа пользователей...", flush=True)
    scaling = scaling_experiment()
    save_experiment_csv(output_dir, capacities, plans, curves, scaling)

    # Аналог рисунка 4: оптимальный план исходной линейной задачи.
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for i, name in enumerate(data.names):
        ax.plot(capacities, plans[:, i], lw=2, label=name)
    target = float(np.minimum(data.d, data.u).sum())
    ax.axvline(target, color="0.5", linestyle="--", label=f"Все достижимые потребности: {target:g} Мбит/с")
    ax.set(xlabel="Пропускная способность C, Мбит/с", ylabel="Выделенная скорость, Мбит/с",
           title="Зависимость оптимального распределения от пропускной способности\nСимплекс и кусочно-линейный метод")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    save(fig, "capacity.png")

    # Аналог рисунка 5: разность с независимым минимумом квадратичной задачи.
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for curve in curves:
        gaps = curve["gaps"]
        positive = gaps > 0
        ax.semilogy(np.arange(len(gaps))[positive], gaps[positive], lw=2,
                    label=f'α = {curve["factor"]:g}/L ({curve["iterations"]} ит.)')
    ax.set(xlabel="Номер итерации k", ylabel="F₂(xₖ) − F₂*",
           title=f"Сходимость метода проекции градиента при разных шагах (L = {2*data.p.max():g})")
    ax.legend()
    ax.grid(alpha=0.25, which="both")
    fig.supxlabel("Нулевые разности на уровне машинной точности не отображаются на логарифмической шкале.", fontsize=9)
    save(fig, "convergence.png")

    # Аналог рисунка 6: измерения на одинаковых для всех методов задачах.
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    dimensions = [n for n, _ in scaling]
    for i, r in enumerate(results):
        ax.loglog(dimensions, [rows[i]["time_ms"] for _, rows in scaling], "o-", label=r["name"])
    ax.set(xlabel="Количество пользователей n", ylabel="Среднее время, мс",
           title="Зависимость времени расчёта от числа пользователей")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, which="both")
    fig.supxlabel("Профили сетевых сервисов исходного варианта; seed=42; среднее по 3 запускам после прогрева.", fontsize=9)
    save(fig, "scaling.png")
    return figures

def plot_results(results, output_dir, show=True):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import data

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = [r["name"].replace("метод ", "метод\n") for r in results]
    figures = []
    for key, ylabel, title, filename in [
        ("time_ms", "Среднее время, мс", "Сравнение времени выполнения", "time.png"),
        ("quality", "Взвешенный дефицит", "Сравнение по общему показателю", "deficit.png"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(labels, [r[key] for r in results])
        ax.bar_label(bars, fmt="%.4f", padding=3)
        ax.set(ylabel=ylabel, title=title)
        ax.tick_params(axis="x", labelsize=9, rotation=12)
        ax.margins(y=0.15)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        figures.append(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    positions = np.arange(len(data.names))
    width = 0.8 / len(results)
    for i, r in enumerate(results):
        ax.bar(positions - 0.4 + width * (i + 0.5), r["x"], width, label=r["name"])
    ax.plot(positions, data.d, "k_", markersize=20, label="Желаемая скорость")
    ax.set(xticks=positions, xticklabels=data.names, ylabel="Скорость, Мбит/с",
           title="Распределение пропускной способности")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "allocation.png", dpi=160)
    figures.append(fig)
    figures.extend(plot_reference_experiments(plt, results, output_dir))
    if show:
        plt.show()
    for fig in figures:
        plt.close(fig)


if __name__ == "__main__":
    from main import main
    main()
