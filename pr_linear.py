import numpy as np
import data


def solve(eps=1e-12):
    if eps <= 0:
        raise ValueError("Точность должна быть положительной")
    a, s = data.ellipsoid_parameters()
    p = data.p

    # Вектор линейного ограничения
    g = s.copy()

    # Преобразованный вектор целевой функции
    q = s * p

    # Проекция на линейное многообразие
    q0 = q - g * np.dot(g, q) / np.dot(g, g)

    length = np.linalg.norm(q0)

    # Если функционал постоянен на множестве
    if length <= eps:
        return a.copy(), 0

    # Оптимальная точка единичного шара
    y = q0 / length

    # Возвращение к исходным координатам
    x = a + s * y

    return x, 1