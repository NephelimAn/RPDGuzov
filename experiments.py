"""Графики по тем же результатам, которые записываются в таблицу."""
from pathlib import Path

import numpy as np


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
    if show:
        plt.show()
    for fig in figures:
        plt.close(fig)


if __name__ == "__main__":
    from main import main
    main()
