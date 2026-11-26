"""Запуск всех методов и единая сравнительная таблица."""
import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import data
from data import (objective_linear, objective_quadratic,
                  objective_projection_linear, objective_norm)
import simplex
import piecewise
import gradient
import pr_linear
import pr_enorm

methods = [
    (
        "Симплекс-метод",
        simplex.solve,
        objective_linear,
        "Линейный функционал",
        False
    ),
    (
        "Кусочно-линейный метод",
        piecewise.solve,
        objective_linear,
        "Кусочно-линейный функционал",
        False
    ),
    (
        "Метод проекции градиента",
        gradient.solve,
        objective_quadratic,
        "Квадратичный функционал",
        False
    ),
    (
        "ПО-метод линейного функционала",
        pr_linear.solve,
        objective_projection_linear,
        "Линейный функционал",
        True
    ),
    (
        "ПО-метод евклидовой нормы",
        pr_enorm.solve,
        objective_norm,
        "Квадрат евклидовой нормы",
        True
    )
]

HEADERS = ["Метод", "x, Мбит/с", "Сумма x", "Дефицит", "Взв. дефицит",
           "Свой критерий", "F(x)", "Итерации", "Время, мс",
           "Нарушение, Мбит/с", "Ограничения", "Эллипсоид"]


def run_methods(repeats=100):
    """Измеряем среднее время; метрики считаем вне измеряемого участка."""
    if repeats < 1:
        raise ValueError("Число повторов должно быть положительным")
    data.validate()
    results = []
    for name, method, objective, criterion, ellipsoid in methods:
        # Прогрев исключает первый запуск из измерения времени.
        method()
        start = perf_counter()
        for _ in range(repeats):
            x, iterations = method()
        elapsed = (perf_counter() - start) * 1000 / repeats
        x = np.asarray(x, dtype=float)
        if x.shape != data.l.shape or not np.all(np.isfinite(x)):
            raise RuntimeError(f"{name}: некорректный вектор решения")
        violation = max(0.0, float(np.max(data.l - x)),
                        float(np.max(x - data.u)), float(np.sum(x) - data.C))
        results.append({
            "name": name, "x": x, "total": float(np.sum(x)),
            "deficit": float(np.sum(data.deficit(x))),
            "quality": float(objective_linear(x)),
            "criterion": criterion, "objective": float(objective(x)),
            "iterations": iterations, "time_ms": elapsed,
            "violation": violation, "feasible": data.check_constraints(x),
            "ellipsoid": data.check_ellipsoid(x) if ellipsoid else None,
        })
    return results


def table_rows(results):
    rows = []
    for r in results:
        rows.append([
            r["name"], "; ".join(f"{v:.6f}" for v in r["x"]),
            f'{r["total"]:.6f}', f'{r["deficit"]:.6f}',
            f'{r["quality"]:.6f}', r["criterion"], f'{r["objective"]:.6f}',
            str(r["iterations"]), f'{r["time_ms"]:.6f}',
            f'{r["violation"]:.3e}', "Да" if r["feasible"] else "Нет",
            "—" if r["ellipsoid"] is None else ("Да" if r["ellipsoid"] else "Нет"),
        ])
    return rows


def print_grid(title, headers, rows):
    content = [headers] + rows
    widths = [max(len(row[i]) for row in content) for i in range(len(headers))]
    print(f"\n{title}")

    def border(left, middle, right):
        return left + middle.join("─" * (width + 2) for width in widths) + right

    print(border("┌", "┬", "┐"))
    for j, row in enumerate(content):
        cells = [
            value.ljust(width) if j == 0 or i == 0 else value.rjust(width)
            for i, (value, width) in enumerate(zip(row, widths))
        ]
        print("│ " + " │ ".join(cells) + " │")
        if j < len(content) - 1:
            print(border("├", "┼", "┤"))
    print(border("└", "┴", "┘"))


def print_table(results):
    # В консоли показываем основные показатели; CSV содержит все столбцы.
    indices = [0, 4, 6, 7, 8, 9]
    print_grid(
        "СРАВНИТЕЛЬНАЯ ТАБЛИЦА МЕТОДОВ",
        [HEADERS[i] for i in indices],
        [[row[i] for i in indices] for row in table_rows(results)],
    )


def print_allocation(results):
    print_grid(
        "ВЫДЕЛЕННЫЕ СКОРОСТИ, Мбит/с",
        ["Метод", *data.names],
        [[r["name"], *[f"{v:.6f}" for v in r["x"]]] for r in results],
    )


def save_table(results, output_dir):
    path = Path(output_dir) / "comparison.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    # BOM и разделитель ; удобны для открытия в русской версии Excel.
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(HEADERS)
        writer.writerows(table_rows(results))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=100,
                        help="число повторов для среднего времени (по умолчанию 100)")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--no-show", action="store_true", help="сохранить графики без открытия окон")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должен быть положительным")
    print(f"Пропускная способность: {data.C:g} Мбит/с")
    results = run_methods(args.repeats)
    print_allocation(results)
    print_table(results)
    path = save_table(results, args.output)
    sys.stdout.flush()
    from experiments import plot_results
    plot_results(results, args.output, show=not args.no_show)
    print(f"\nТаблица: {path.resolve()}")
    print(f"Графики: {args.output.resolve()}")


if __name__ == "__main__":
    main()
