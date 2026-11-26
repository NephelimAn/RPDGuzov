import numpy as np
import data


def solve():
    data.validate()
    l, d, u, p, C = data.l, data.d, data.u, data.p, data.C

    # Выделение минимальной скорости
    x = l.copy()

    remaining = C - np.sum(x)

    if remaining < 0:
        raise ValueError("Недостаточно пропускной способности")

    # Сортировка по убыванию веса
    order = np.argsort(-p, kind="stable")

    iterations = 0

    for i in order:

        if remaining <= 1e-9:
            break

        # Дополнительная потребность пользователя
        need = max(0, min(d[i], u[i]) - x[i])

        # Выделяемая дополнительная скорость
        addition = min(need, remaining)

        x[i] += addition
        remaining -= addition

        iterations += 1

    return x, iterations