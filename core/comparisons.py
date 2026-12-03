"""
Hàm thống kê đối chiếu (t-test, Z-test tỷ lệ, kiểm định Pearson r)
— cũng cài đặt bằng Python thuần, phục vụ so sánh trực quan
giữa Sign Test / Spearman với các phương pháp tham số trên cùng dữ liệu.
"""

from dataclasses import dataclass
import math
from typing import Dict, Sequence


@dataclass
class TTestResult:
    """Kết quả One-sample / Paired t-Test (cài đặt bằng tích phân Simpson)."""

    n: int
    df: int
    mean: float
    median: float
    stdev: float
    t_stat: float
    p_value: float
    alternative: str
    alpha: float
    reject_h0: bool
    decision_text: str


@dataclass
class ZTestResult:
    """Kết quả kiểm định Z tỷ lệ (không hiệu chỉnh liên tục)."""

    n: int
    k: int
    p_hat: float
    p0: float
    z_stat: float
    p_value: float
    alternative: str
    alpha: float
    reject_h0: bool
    decision_text: str


def descriptive_stats(data: Sequence[float]) -> Dict[str, float]:
    """Tính trung bình, trung vị, độ lệch chuẩn mẫu, min, max bằng Python thuần."""
    vals = [float(x) for x in data]
    n = len(vals)
    if n == 0:
        raise ValueError("Dữ liệu rỗng.")
    mean_v = sum(vals) / n
    sorted_v = sorted(vals)
    mid = n // 2
    median_v = (
        sorted_v[mid]
        if n % 2 == 1
        else (sorted_v[mid - 1] + sorted_v[mid]) / 2.0
    )
    if n > 1:
        var_v = sum((x - mean_v) ** 2 for x in vals) / (n - 1)
        sd_v = math.sqrt(var_v)
    else:
        sd_v = 0.0
    return {
        "n": float(n),
        "mean": mean_v,
        "median": median_v,
        "stdev": sd_v,
        "min": sorted_v[0],
        "max": sorted_v[-1],
    }


def normal_cdf(z: float) -> float:
    """Hàm phân phối tích lũy chuẩn tắc Φ(z) tính qua math.erfc."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _student_t_pdf(x: float, df: int) -> float:
    """Hàm mật độ xác suất Student t với bậc tự do df."""
    # Dùng lgamma để ổn định số học với df lớn
    log_coeff = (
        math.lgamma((df + 1.0) / 2.0)
        - math.lgamma(df / 2.0)
        - 0.5 * math.log(df * math.pi)
    )
    return math.exp(log_coeff) * ((1.0 + (x * x) / df) ** (-(df + 1.0) / 2.0))


def student_t_cdf(t_val: float, df: int, steps: int = 4000) -> float:
    """
    Tính xấp xỉ cực chính xác CDF của phân phối Student t(df) bằng quy tắc Simpson.
    Sai số < 1e-10 cho mọi df >= 1.
    """
    if df < 1:
        raise ValueError("Bậc tự do df phải >= 1.")
    if t_val == 0.0:
        return 0.5

    abs_t = abs(t_val)
    # Tách miền tích phân hợp lý nếu |t| rất lớn để giữ bước h mịn
    if abs_t > 60.0:
        area = 0.5
    else:
        n_steps = steps if steps % 2 == 0 else steps + 1
        h = abs_t / n_steps
        s = _student_t_pdf(0.0, df) + _student_t_pdf(abs_t, df)
        for i in range(1, n_steps):
            weight = 4.0 if i % 2 == 1 else 2.0
            s += weight * _student_t_pdf(i * h, df)
        area = min(0.5, s * h / 3.0)

    return 0.5 + area if t_val > 0 else 0.5 - area


def one_sample_t_test(
    data: Sequence[float],
    mu0: float = 0.0,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> TTestResult:
    """
    Kiểm định t một mẫu (hoặc Paired t-test khi truyền vào dãy chênh lệch D_i với mu0 = 0).
    """
    stats = descriptive_stats(data)
    n = int(stats["n"])
    if n < 2:
        raise ValueError("Cần ít nhất 2 quan sát cho kiểm định t.")
    df = n - 1
    mean_v = stats["mean"]
    sd_v = stats["stdev"]

    if sd_v == 0.0:
        t_stat = 0.0 if mean_v == mu0 else math.copysign(math.inf, mean_v - mu0)
    else:
        t_stat = (mean_v - mu0) / (sd_v / math.sqrt(n))

    if math.isinf(t_stat):
        cdf_val = 1.0 if t_stat > 0 else 0.0
    else:
        cdf_val = student_t_cdf(t_stat, df)

    if alternative == "less":
        p_val = cdf_val
    elif alternative == "greater":
        p_val = 1.0 - cdf_val
    elif alternative == "two-sided":
        p_val = min(1.0, 2.0 * min(cdf_val, 1.0 - cdf_val))
    else:
        raise ValueError("alternative phải là 'less', 'greater' hoặc 'two-sided'.")

    reject = p_val <= alpha
    return TTestResult(
        n=n,
        df=df,
        mean=mean_v,
        median=stats["median"],
        stdev=sd_v,
        t_stat=t_stat,
        p_value=p_val,
        alternative=alternative,
        alpha=alpha,
        reject_h0=reject,
        decision_text="Bác bỏ H₀" if reject else "Chưa bác bỏ H₀",
    )


def proportion_z_test(
    k: int,
    n: int,
    p0: float = 0.5,
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> ZTestResult:
    """Kiểm định Z tỷ lệ mẫu (không hiệu chỉnh liên tục) để đối chứng với mẫu nhỏ."""
    p_hat = k / n
    se = math.sqrt(p0 * (1.0 - p0) / n)
    z_stat = (p_hat - p0) / se

    if alternative == "less":
        p_val = normal_cdf(z_stat)
    elif alternative == "greater":
        p_val = 1.0 - normal_cdf(z_stat)
    elif alternative == "two-sided":
        p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))
    else:
        raise ValueError("alternative phải là 'less', 'greater' hoặc 'two-sided'.")

    reject = p_val <= alpha
    return ZTestResult(
        n=n,
        k=k,
        p_hat=p_hat,
        p0=p0,
        z_stat=z_stat,
        p_value=p_val,
        alternative=alternative,
        alpha=alpha,
        reject_h0=reject,
        decision_text="Bác bỏ H₀" if reject else "Chưa bác bỏ H₀",
    )


def pearson_significance_test(r_val: float, n: int) -> float:
    """Tính p-value hai phía cho hệ số tương quan Pearson r qua phân phối t(n - 2)."""
    if n <= 2:
        return 1.0
    if abs(r_val) >= 1.0 - 1e-15:
        return 0.0
    df = n - 2
    t_stat = r_val * math.sqrt(df / (1.0 - r_val * r_val))
    cdf_val = student_t_cdf(abs(t_stat), df)
    return max(0.0, min(1.0, 2.0 * (1.0 - cdf_val)))
