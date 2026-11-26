"""Симплекс-метод для взвешенного дефицита."""
import numpy as np
import data


def solve(eps=1e-9, max_iter=10000):
    data.validate()
    if eps <= 0 or max_iter < 1:
        raise ValueError("Точность и предел итераций должны быть положительными")
    n = len(data.l)
    bounds = np.append(np.minimum(data.d, data.u) - data.l,
                       data.C - np.sum(data.l))
    A = np.vstack((np.eye(n), np.ones(n)))
    table = np.zeros((n + 2, 2 * n + 2))
    table[:-1, :n] = A
    table[:-1, n:-1] = np.eye(n + 1)
    table[:-1, -1] = bounds
    table[-1, :n] = -data.p
    basis = list(range(n, 2 * n + 1))

    for iteration in range(max_iter + 1):
        columns = np.flatnonzero(table[-1, :-1] < -eps)
        if not len(columns):
            result = np.zeros(2 * n + 1)
            result[basis] = table[:-1, -1]
            return data.l + result[:n], iteration
        if iteration == max_iter:
            break
        # Правило Бланда предотвращает зацикливание при вырождении.
        col = columns[0]
        rows = np.flatnonzero(table[:-1, col] > eps)
        if not len(rows):
            raise RuntimeError("Задача не ограничена")
        ratios = table[rows, -1] / table[rows, col]
        tied = rows[np.abs(ratios - ratios.min()) <= eps]
        row = min(tied, key=lambda i: basis[i])
        table[row] /= table[row, col]
        for i in range(len(table)):
            if i != row:
                table[i] -= table[i, col] * table[row]
        basis[row] = col
    raise RuntimeError("Превышен предел итераций симплекс-метода")
