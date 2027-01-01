from .params import n, q


def poly_mul(a: list[int], b: list[int]) -> list[int]:
    """
    Multiplies two polynomials in R_q = Z_q[X]/(X^n + 1) using schoolbook multiplication.

    Args:
        a (list[int]): First polynomial as a list of n coefficients in Z_q.
        b (list[int]): Second polynomial as a list of n coefficients in Z_q.

    Returns:
        list[int]: Product polynomial (a * b) mod (X^n + 1) as n coefficients in [0, q-1].
    """
    c = [0] * n
    for i in range(n):
        for j in range(n):
            if i + j < n:
                c[i + j] += a[i] * b[j]
            else:
                # reduction mod X^n + 1, i.e., X^n = -1
                c[i + j - n] -= a[i] * b[j]
    return [x % q for x in c]


def poly_add(a: list[int], b: list[int]) -> list[int]:
    """
    Addition of two polynomials in R_q

    Args:
        a (list[int]): First polynomial as a list of n coefficients in Z_q
        b (list[int]): Second polynomial as a list of n coefficients in Z_q.

    Returns:
        list[int]: Sum polynomial (a + b) mod q.
    """
    return [(x + y) % q for x, y in zip(a, b, strict=True)]


def poly_sub(a: list[int], b: list[int]) -> list[int]:
    """
    Subtraction of two polynomials in R_q

    Args:
        a (list[int]): First polynomial as a list of n coefficients in Z_q
        b (list[int]): Second polynomial as a list of n coefficients in Z_q.

    Returns:
        list[int]: Difference polynomial (a - b) mod q.
    """
    return [(x - y) % q for x, y in zip(a, b, strict=True)]
