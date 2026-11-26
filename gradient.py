import numpy as np
import data


# Проекция точки на допустимое множество
def project(v):
    l, d, u, C = data.l, data.d, data.u, data.C

    h = np.minimum(u, d)

    # Учитываем интервальные ограничения
    x = np.clip(v, l, h)

    if np.sum(x) <= C:
        return x

    # Если превышена общая пропускная способность,
    # находим параметр проекции методом бисекции
    left = 0.0
    right = float(np.max(v - l))

    for _ in range(60):

        middle = (left + right) / 2

        x = np.clip(v - middle, l, h)

        if np.sum(x) > C:
            left = middle
        else:
            right = middle

    return np.clip(v - right, l, h)


def solve(eps=1e-10, max_iter=10000):
    data.validate()
    l, d, u, p, C = data.l, data.d, data.u, data.p, data.C
    if eps <= 0 or max_iter < 1:
        raise ValueError("Точность и предел итераций должны быть положительными")

    # Начальное допустимое решение
    x = l.copy()

    # Шаг градиентного метода
    alpha = 1 / (2 * np.max(p))

    for iteration in range(1, max_iter + 1):

        # Вычисление градиента
        grad = 2 * p * (x - d)

        # Шаг в направлении антиградиента
        v = x - alpha * grad

        # Проекция на допустимое множество
        x_new = project(v)

        # Проверка условия остановки
        if np.linalg.norm(x_new - x) <= eps:
            return x_new, iteration

        x = x_new

    raise RuntimeError("Превышен предел итераций")