"""Минимизация sum(w * (x-d)**2) на вписанном эллипсоиде, sum(x)=C."""
import numpy as np
import data


def solve(eps=1e-12):
    if eps <= 0:
        raise ValueError("Точность должна быть положительной")
    a, s = data.ellipsoid_parameters()
    d = data.d
    w = data.norm_weights()

    g = s.copy()
    b = w * s * (d - a)

    # Вычисление точки для заданного lambda
    def point(lam):

        # x = a + s*y: (diag(w*s**2) + lam*I)y = b - mu*s.
        h = w * s**2 + lam

        mu = (
            np.sum(g * b / h)
            / np.sum(g * g / h)
        )

        y = (b - mu * g) / h

        return y

    # Проверяем решение без активного
    # эллипсоидального ограничения
    y = point(0)

    if np.linalg.norm(y) <= 1:
        return a + s * y, 0

    # Определение интервала поиска lambda
    left = 0.0
    right = 1.0

    iterations = 0

    while np.linalg.norm(point(right)) > 1:
        right *= 2
        iterations += 1

    # Метод бисекции
    while right - left > eps * max(1.0, right):

        middle = (left + right) / 2

        y = point(middle)

        if np.linalg.norm(y) > 1:
            left = middle
        else:
            right = middle

        iterations += 1

    # Восстановление решения
    y = point(right)

    x = a + s * y

    return x, iterations
