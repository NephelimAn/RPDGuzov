import numpy as np

names = [
    "Microsoft Teams",
    "Zoom",
    "YouTube",
    "Remote Desktop"
]

n = len(names)
C = 10.0

# Минимальная скорость
l = np.array([0.01, 0.6, 0.7, 1.5])

# Желаемая скорость
d = np.array([0.058, 3.0, 5.0, 5.0])

# Максимальная скорость
u = np.array([0.076, 4.0, 20.0, 15.0])

# Весовые коэффициенты
p = np.array([15.0, 15.0, 13.0, 5.0])


# Дефицит пропускной способности
def deficit(x):
    return np.maximum(0, d - x)


# Целевая функция симплекс-метода
# и кусочно-линейного метода
def objective_linear(x):
    return np.dot(p, deficit(x))


# Целевая функция метода проекции градиента
def objective_quadratic(x):
    return np.sum(p * (d - x) ** 2)


# Целевая функция ПО-метода
# минимизации линейного функционала
def objective_projection_linear(x):
    # Формула (37): постоянная p @ d не влияет на оптимальное решение.
    return np.dot(p, d - x)


# Целевая функция ПО-метода
# минимизации евклидовой нормы
def objective_norm(x):
    # Формулы (45)–(46): квадрат взвешенной евклидовой нормы.
    return np.sum(norm_weights() * (d - x) ** 2)


def norm_weights():
    return p / np.mean(p)

# Проверка исходных ограничений
def check_constraints(x, eps=1e-7):
    x = np.asarray(x)
    return bool(
        x.shape == l.shape
        and np.all(np.isfinite(x))
        and np.all(x >= l - eps)
        and np.all(x <= u + eps)
        and np.sum(x) <= C + eps
    )
def validate():
    """Проверка данных до запуска алгоритмов."""
    arrays = [np.asarray(v) for v in (l, d, u, p)]
    if any(v.ndim != 1 or v.shape != arrays[0].shape for v in arrays):
        raise ValueError("l, d, u, p должны быть векторами одинаковой длины")
    if not len(l) or len(names) != len(l):
        raise ValueError("Число названий должно совпадать с числом пользователей")
    if not all(np.all(np.isfinite(v)) for v in arrays) or not np.isfinite(C):
        raise ValueError("Исходные данные должны быть конечными числами")
    if np.any(l < 0) or np.any(d < l) or np.any(u < l) or np.any(p <= 0):
        raise ValueError("Требуются 0 <= l <= d, l <= u и p > 0")
    if C < np.sum(l):
        raise ValueError("Канал не обеспечивает минимальные скорости пользователей")


def ellipsoid_parameters():
    """Эллипсоид внутри интервальных ограничений, sum(x) = C."""
    validate()
    h = np.minimum(d, u)
    if not np.sum(l) < C < np.sum(h) or np.any(h <= l):
        raise ValueError(
            "Для невырожденного эллипсоида нужны l < min(d,u) "
            "и sum(l) < C < sum(min(d,u))"
        )
    t = (C - np.sum(l)) / np.sum(h - l)
    a = l + t * (h - l)
    s = np.minimum(a - l, h - a)
    return a, s


def check_ellipsoid(x, eps=1e-7):
    a, s = ellipsoid_parameters()
    x = np.asarray(x)
    return bool(
        x.shape == a.shape
        and np.all(np.isfinite(x))
        and abs(np.sum(x) - C) <= eps
        and np.sum(((x - a) / s) ** 2) <= 1 + eps
    )
