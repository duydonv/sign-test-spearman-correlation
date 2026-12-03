"""
Sign Test

Quy trình toán học:
  1. Xác định chênh lệch d_i = X_i - m_0 (1 mẫu) hoặc d_i = Y_i - X_i (ghép cặp).
  2. Loại bỏ toàn bộ quan sát hòa (d_i = 0) -> cỡ mẫu hiệu dụng n = N+ + N-.
  3. Đếm số dấu dương K = N+. Dưới H_0 (p_0 = 0.5), K ~ B(n; 0.5).
  4. Tính xác suất nhị thức chính xác P(K = j) = C(n, j) / 2^n và p-value
     theo hướng giả thuyết ('less', 'greater', 'two-sided').
  5. Xác định miền bác bỏ rời rạc W_alpha và đưa ra kết luận.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


@dataclass
class SignTestResult:
    """Kết quả đầy đủ của Kiểm định Dấu (Sign Test)."""

    n_total: int
    n_pos: int
    n_neg: int
    n_zero: int
    n_effective: int
    k_observed: int
    p_hat: float
    alternative: str
    alpha: float
    p_value: float
    p_left: float
    p_right: float
    critical_left: Optional[int]
    critical_right: Optional[int]
    rejection_region: List[int]
    actual_alpha: float
    reject_h0: bool
    decision_text: str
    pmf_table: List[Tuple[int, float]]
    differences: Optional[List[float]] = None
    signs: Optional[List[str]] = None


def comb_exact(n: int, k: int) -> int:
    """
    Hàm tính tổ hợp
    """
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    result = 1
    for i in range(1, k + 1):
        result = (result * (n - k + i)) // i
    return result


def binomial_pmf(n: int, k: int, p: float = 0.5) -> float:
    """Xác suất chính xác P(K = k) với K ~ B(n; p)."""
    if k < 0 or k > n:
        return 0.0
    if p == 0.5:
        return comb_exact(n, k) / (2 ** n)
    return comb_exact(n, k) * (p ** k) * ((1.0 - p) ** (n - k))


def binomial_cdf(n: int, k: int, p: float = 0.5) -> float:
    """Xác suất tích lũy đuôi trái P(K <= k)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p == 0.5:
        total_ways = sum(comb_exact(n, j) for j in range(0, k + 1))
        return total_ways / (2 ** n)
    return sum(binomial_pmf(n, j, p) for j in range(0, k + 1))


def binomial_sf_inclusive(n: int, k: int, p: float = 0.5) -> float:
    """Xác suất tích lũy đuôi phải P(K >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p == 0.5:
        total_ways = sum(comb_exact(n, j) for j in range(k, n + 1))
        return total_ways / (2 ** n)
    return sum(binomial_pmf(n, j, p) for j in range(k, n + 1))


def compute_rejection_region(
    n: int,
    alpha: float,
    alternative: str,
) -> Tuple[List[int], float, Optional[int], Optional[int]]:
    """
    Tìm miền bác bỏ chính xác W_alpha cho K ~ B(n; 0.5) ở mức ý nghĩa alpha.

    Trả về:
        (danh sách các giá trị k thuộc W_alpha, mức ý nghĩa thực tế P(K in W_alpha),
         ngưỡng trái c_L nếu có, ngưỡng phải c_R nếu có)
    """
    if n <= 0:
        return [], 0.0, None, None

    if alternative == "less":
        c_left: Optional[int] = None
        for c in range(0, n + 1):
            if binomial_cdf(n, c, 0.5) <= alpha + 1e-15:
                c_left = c
            else:
                break
        if c_left is None:
            return [], 0.0, None, None
        w_alpha = list(range(0, c_left + 1))
        actual_alpha = binomial_cdf(n, c_left, 0.5)
        return w_alpha, actual_alpha, c_left, None

    if alternative == "greater":
        c_right: Optional[int] = None
        for c in range(n, -1, -1):
            if binomial_sf_inclusive(n, c, 0.5) <= alpha + 1e-15:
                c_right = c
            else:
                break
        if c_right is None:
            return [], 0.0, None, None
        w_alpha = list(range(c_right, n + 1))
        actual_alpha = binomial_sf_inclusive(n, c_right, 0.5)
        return w_alpha, actual_alpha, None, c_right

    if alternative == "two-sided":
        half_alpha = alpha / 2.0
        c_left = None
        for c in range(0, n // 2 + 1):
            if binomial_cdf(n, c, 0.5) <= half_alpha + 1e-15:
                c_left = c
            else:
                break
        if c_left is None:
            return [], 0.0, None, None
        c_right = n - c_left
        left_tail = list(range(0, c_left + 1))
        right_tail = list(range(c_right, n + 1))
        w_alpha = sorted(set(left_tail + right_tail))
        actual_alpha = sum(binomial_pmf(n, j, 0.5) for j in w_alpha)
        return w_alpha, actual_alpha, c_left, c_right

    raise ValueError("alternative phải là 'less', 'greater' hoặc 'two-sided'.")


def sign_test_from_counts(
    n_pos: int,
    n_neg: int,
    n_zero: int = 0,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    differences: Optional[List[float]] = None,
    signs: Optional[List[str]] = None,
) -> SignTestResult:
    """
    Thực hiện Kiểm định Dấu trực tiếp từ số lượng dấu (+), (−) và hòa (0).
    Phù hợp cho cả dữ liệu định lượng lẫn dữ liệu chỉ có chiều hướng (thử mù).
    """
    if n_pos < 0 or n_neg < 0 or n_zero < 0:
        raise ValueError("Số lượng quan sát không được âm.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("Mức ý nghĩa alpha phải nằm trong khoảng (0, 1).")

    n_effective = n_pos + n_neg
    if n_effective == 0:
        raise ValueError("Cỡ mẫu hiệu dụng n = 0 sau khi loại bỏ các trường hợp hòa.")

    n_total = n_effective + n_zero
    k = n_pos
    p_hat = k / n_effective

    # Xác suất chính xác hai đuôi dưới H_0: K ~ B(n; 0.5)
    p_left = binomial_cdf(n_effective, k, 0.5)
    p_right = binomial_sf_inclusive(n_effective, k, 0.5)

    if alternative == "less":
        p_value = p_left
    elif alternative == "greater":
        p_value = p_right
    elif alternative == "two-sided":
        p_value = min(1.0, 2.0 * min(p_left, p_right))
    else:
        raise ValueError("alternative phải là 'less', 'greater' hoặc 'two-sided'.")

    w_alpha, actual_alpha, c_left, c_right = compute_rejection_region(
        n_effective, alpha, alternative
    )
    reject_h0 = p_value <= alpha + 1e-15
    decision_text = "Bác bỏ H₀" if reject_h0 else "Chưa bác bỏ H₀"

    pmf_table = [(j, binomial_pmf(n_effective, j, 0.5)) for j in range(0, n_effective + 1)]

    if signs is None:
        signs = ["+"] * n_pos + ["-"] * n_neg + ["0"] * n_zero

    return SignTestResult(
        n_total=n_total,
        n_pos=n_pos,
        n_neg=n_neg,
        n_zero=n_zero,
        n_effective=n_effective,
        k_observed=k,
        p_hat=p_hat,
        alternative=alternative,
        alpha=alpha,
        p_value=p_value,
        p_left=p_left,
        p_right=p_right,
        critical_left=c_left,
        critical_right=c_right,
        rejection_region=w_alpha,
        actual_alpha=actual_alpha,
        reject_h0=reject_h0,
        decision_text=decision_text,
        pmf_table=pmf_table,
        differences=differences,
        signs=signs,
    )


def sign_test_from_differences(
    differences: Sequence[float],
    alternative: str = "two-sided",
    alpha: float = 0.05,
    tol: float = 1e-12,
) -> SignTestResult:
    """Thực hiện Kiểm định Dấu từ dãy hiệu số d_i."""
    diffs = [float(d) for d in differences]
    n_pos = 0
    n_neg = 0
    n_zero = 0
    signs: List[str] = []

    for d in diffs:
        if d > tol:
            n_pos += 1
            signs.append("+")
        elif d < -tol:
            n_neg += 1
            signs.append("-")
        else:
            n_zero += 1
            signs.append("0")

    return sign_test_from_counts(
        n_pos=n_pos,
        n_neg=n_neg,
        n_zero=n_zero,
        alternative=alternative,
        alpha=alpha,
        differences=diffs,
        signs=signs,
    )


def sign_test_one_sample(
    data: Sequence[float],
    m0: float,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> SignTestResult:
    """One-sample Sign Test kiểm định trung vị m so với mốc giả thuyết m_0."""
    diffs = [float(x) - float(m0) for x in data]
    return sign_test_from_differences(diffs, alternative=alternative, alpha=alpha)


def sign_test_paired(
    before: Sequence[float],
    after: Sequence[float],
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> SignTestResult:
    """Paired Sign Test trên hai mẫu ghép cặp (tính hiệu D_i = after_i - before_i)."""
    if len(before) != len(after):
        raise ValueError("Hai mẫu ghép cặp phải có cùng kích thước.")
    diffs = [float(y) - float(x) for x, y in zip(before, after)]
    return sign_test_from_differences(diffs, alternative=alternative, alpha=alpha)
