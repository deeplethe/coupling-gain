"""Network builders + largest eigenvalue (lambda_max) via power iteration. Pure stdlib."""
import random


def complete(n):
    A = [[1 if i != j else 0 for j in range(n)] for i in range(n)]
    return A, None


def ring(n, k=1):
    A = [[0] * n for _ in range(n)]
    for i in range(n):
        for d in range(1, k + 1):
            A[i][(i + d) % n] = 1
            A[i][(i - d) % n] = 1
    return A, None


def erdos_renyi(n, p, seed=0):
    rng = random.Random(seed)
    A = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                A[i][j] = 1
                A[j][i] = 1
    return A, None


def sbm_two(n, p_in, p_out, seed=0):
    """Two equal communities; dense within (p_in), sparse across (p_out)."""
    rng = random.Random(seed)
    comm = [0 if i < n // 2 else 1 for i in range(n)]
    A = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if comm[i] == comm[j] else p_out
            if rng.random() < p:
                A[i][j] = 1
                A[j][i] = 1
    return A, comm


def row_normalize(A):
    n = len(A)
    W = [[0.0] * n for _ in range(n)]
    for i in range(n):
        s = sum(A[i])
        if s > 0:
            for j in range(n):
                W[i][j] = A[i][j] / s
    return W


def matvec(A, x):
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


def lambda_max(A, iters=400, seed=1):
    """Largest eigenvalue of symmetric A via power iteration + Rayleigh quotient."""
    rng = random.Random(seed)
    n = len(A)
    x = [rng.random() for _ in range(n)]
    for _ in range(iters):
        y = matvec(A, x)
        norm = sum(v * v for v in y) ** 0.5
        if norm == 0:
            return 0.0
        x = [v / norm for v in y]
    Ax = matvec(A, x)
    return sum(x[i] * Ax[i] for i in range(n))  # Rayleigh quotient
