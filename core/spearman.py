"""
Spearman's Rank Correlation

Quy trình toán học:
  1. Xếp hạng tăng dần từng biến X, Y; giá trị trùng nhận hạng trung bình (mid-rank).
  2. Tính hiệu hạng d_i = R(x_i) - R(y_i) và kiểm tra Σd_i = 0.
  3. Tính hệ số tương quan hạng CHÍNH XÁC r_s bằng công thức Pearson trên hai dãy hạng
     (đúng tuyệt đối cả khi không đồng hạng lẫn có nhiều đồng hạng); đồng thời tính
     công thức rút gọn 1 - 6*Σd_i^2 / [n(n^2 - 1)] để đối chiếu.
  4. Kiểm định hai phía H_0: rho_s = 0:
     - n < 30: tra bảng giá trị tới hạn r_alpha(n).
     - n >= 30: xấp xỉ chuẩn z = r_s * sqrt(n - 1) ~ N(0, 1), p-value = erfc(|z| / sqrt(2)).
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

from .comparisons import pearson_significance_test


# Ngưỡng bác bỏ hai phía, bao gồm cả giá trị đúng bằng ngưỡng.
# Nguồn: Conover, Practical Nonparametric Statistics, bảng A10 (tr. 542).
# Bảng gốc dùng |r_s| > w. Khi không đồng hạng, đặt M = n(n²−1)/6 thì
# r_s = (M − Σd²)/M và Σd² là số chẵn. Mỗi phân số dưới đây là mức
# kế tiếp trên lưới hạng sau w. Khi có đồng hạng, bảng chỉ mang tính xấp xỉ.
SPEARMAN_CRITICAL_TWO_SIDED: Dict[int, Dict[float, Optional[float]]] = {
    4:  {0.10: 1.0,         0.05: None,        0.01: None},
    5:  {0.10: 18 / 20,     0.05: 1.0,         0.01: None},
    6:  {0.10: 29 / 35,     0.05: 31 / 35,     0.01: 1.0},
    7:  {0.10: 40 / 56,     0.05: 44 / 56,     0.01: 52 / 56},
    8:  {0.10: 54 / 84,     0.05: 62 / 84,     0.01: 74 / 84},
    9:  {0.10: 72 / 120,    0.05: 84 / 120,    0.01: 100 / 120},
    10: {0.10: 93 / 165,    0.05: 107 / 165,   0.01: 131 / 165},
    11: {0.10: 118 / 220,   0.05: 136 / 220,   0.01: 166 / 220},
    12: {0.10: 144 / 286,   0.05: 168 / 286,   0.01: 208 / 286},
    13: {0.10: 176 / 364,   0.05: 204 / 364,   0.01: 256 / 364},
    14: {0.10: 211 / 455,   0.05: 245 / 455,   0.01: 309 / 455},
    15: {0.10: 250 / 560,   0.05: 292 / 560,   0.01: 366 / 560},
    16: {0.10: 292 / 680,   0.05: 342 / 680,   0.01: 432 / 680},
    17: {0.10: 338 / 816,   0.05: 398 / 816,   0.01: 504 / 816},
    18: {0.10: 389 / 969,   0.05: 457 / 969,   0.01: 581 / 969},
    19: {0.10: 446 / 1140,  0.05: 524 / 1140,  0.01: 666 / 1140},
    20: {0.10: 506 / 1330,  0.05: 594 / 1330,  0.01: 758 / 1330},
    21: {0.10: 570 / 1540,  0.05: 672 / 1540,  0.01: 856 / 1540},
    22: {0.10: 639 / 1771,  0.05: 753 / 1771,  0.01: 963 / 1771},
    23: {0.10: 714 / 2024,  0.05: 842 / 2024,  0.01: 1076 / 2024},
    24: {0.10: 792 / 2300,  0.05: 936 / 2300,  0.01: 1198 / 2300},
    25: {0.10: 876 / 2600,  0.05: 1036 / 2600, 0.01: 1328 / 2600},
    26: {0.10: 967 / 2925,  0.05: 1141 / 2925, 0.01: 1465 / 2925},
    27: {0.10: 1062 / 3276, 0.05: 1254 / 3276, 0.01: 1612 / 3276},
    28: {0.10: 1162 / 3654, 0.05: 1372 / 3654, 0.01: 1766 / 3654},
    29: {0.10: 1266 / 4060, 0.05: 1498 / 4060, 0.01: 1928 / 4060},
}

Z_CRITICAL_TWO_SIDED: Dict[float, float] = {
    0.10: 1.6448536269514729,
    0.05: 1.959963984540054,
    0.01: 2.5758293035489004,
}


@dataclass
class SpearmanResult:
    """Kết quả đầy đủ của Tương quan hạng Spearman."""

    n: int
    x: List[float]
    y: List[float]
    ranks_x: List[float]
    ranks_y: List[float]
    diffs: List[float]
    sum_d: float
    sum_d2: float
    ties_x: List[Tuple[float, int, float]]  # (giá trị, số lượng t, hạng trung bình)
    ties_y: List[Tuple[float, int, float]]
    has_ties: bool
    r_bar: float
    sx: float
    sy: float
    sxy: float
    rs_exact: float
    rs_shortcut: float
    strength_label: str
    direction_label: str
    alpha: float
    method_branch: str  # "table" (n < 30) hoặc "z_approx" (n >= 30)
    critical_value: Optional[float]
    z_stat: Optional[float]
    p_value_z: Optional[float]
    p_value_t_approx: float
    reject_h0: bool
    decision_text: str
    # Đối chứng trực tiếp với Pearson trên giá trị gốc
    pearson_r: float
    pearson_p_value: float
    pearson_reject_h0: bool


def assign_mid_ranks(values: Sequence[float]) -> Tuple[List[float], List[Tuple[float, int, float]]]:
    """
    Xếp hạng tăng dần (1..n) và gán hạng trung bình (mid-rank) cho các giá trị trùng nhau.

    Trả về:
        (ranks, tie_groups) với tie_groups là danh sách (giá_trị, số_lượng_t, mid_rank)
        chỉ gồm các nhóm có t >= 2.
    """
    n = len(values)
    indexed = sorted(enumerate(float(v) for v in values), key=lambda pair: pair[1])
    ranks = [0.0] * n
    tie_groups: List[Tuple[float, int, float]] = []

    i = 0
    while i < n:
        j = i
        val = indexed[i][1]
        while j + 1 < n and indexed[j + 1][1] == val:
            j += 1
        # Vị trí 1-based chạy từ (i + 1) đến (j + 1)
        mid_rank = (i + 1 + j + 1) / 2.0
        count = j - i + 1
        for k in range(i, j + 1):
            orig_idx = indexed[k][0]
            ranks[orig_idx] = mid_rank
        if count >= 2:
            tie_groups.append((val, count, mid_rank))
        i = j + 1

    return ranks, tie_groups


def pearson_correlation(
    x: Sequence[float],
    y: Sequence[float],
) -> Tuple[float, float, float, float]:
    """
    Tính hệ số tương quan.
    Trả về: (r, Sxy, Sx, Sy).
    """
    n = len(x)
    if n != len(y) or n < 2:
        raise ValueError("Hai biến phải có cùng độ dài và n >= 2.")

    mx = sum(x) / n
    my = sum(y) / n

    sx = sum((xi - mx) ** 2 for xi in x)
    sy = sum((yi - my) ** 2 for yi in y)
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))

    if sx == 0.0 or sy == 0.0:
        return 0.0, sxy, sx, sy
    r_val = sxy / math.sqrt(sx * sy)
    # Kẹp vào [-1, 1] phòng sai số dấu phẩy động 1.0000000000000002
    r_val = max(-1.0, min(1.0, r_val))
    return r_val, sxy, sx, sy


def interpret_strength_evans(rs: float) -> str:
    """Phân loại độ mạnh theo quy ước tham khảo Evans (1996) dùng trên Slide 21."""
    a = abs(rs)
    if a < 0.20:
        return "Rất yếu"
    if a < 0.40:
        return "Yếu"
    if a < 0.60:
        return "Trung bình"
    if a < 0.80:
        return "Mạnh"
    return "Rất mạnh"


def spearman_rank_test(
    x: Sequence[float],
    y: Sequence[float],
    alpha: float = 0.05,
) -> SpearmanResult:
    """
    Tính hệ số tương quan hạng Spearman và kiểm định hai phía H_0: rho_s = 0.
    """
    xs = [float(v) for v in x]
    ys = [float(v) for v in y]
    n = len(xs)
    if n != len(ys) or n < 4:
        raise ValueError("Hai biến phải có cùng số quan sát và n >= 4.")
    if alpha not in (0.10, 0.05, 0.01):
        raise ValueError("Mức ý nghĩa alpha hỗ trợ bảng tra: 0.10, 0.05 hoặc 0.01.")

    ranks_x, ties_x = assign_mid_ranks(xs)
    ranks_y, ties_y = assign_mid_ranks(ys)
    has_ties = bool(ties_x or ties_y)

    diffs = [rx - ry for rx, ry in zip(ranks_x, ranks_y)]
    sum_d = sum(diffs)
    sum_d2 = sum(d * d for d in diffs)

    r_bar = (n + 1.0) / 2.0
    # Công thức CHÍNH XÁC: Pearson tính trên hai dãy hạng (tương đương công thức hiệu chỉnh Sx, Sy)
    rs_exact, sxy, sx, sy = pearson_correlation(ranks_x, ranks_y)
    # Công thức rút gọn (chính xác khi không đồng hạng, xấp xỉ khi có đồng hạng)
    rs_shortcut = 1.0 - (6.0 * sum_d2) / (n * (n * n - 1.0))

    # Xấp xỉ t(n - 2) mà SciPy/R hay dùng để hiển thị tham khảo thêm
    p_value_t_approx = pearson_significance_test(rs_exact, n)

    if n < 30:
        method_branch = "table"
        critical_value = SPEARMAN_CRITICAL_TWO_SIDED[n][alpha]
        z_stat = None
        p_value_z = None
        reject_h0 = critical_value is not None and abs(rs_exact) >= critical_value
    else:
        method_branch = "z_approx"
        critical_value = Z_CRITICAL_TWO_SIDED[alpha]
        z_stat = rs_exact * math.sqrt(n - 1.0)
        p_value_z = math.erfc(abs(z_stat) / math.sqrt(2.0))
        reject_h0 = p_value_z <= alpha

    decision_text = "Bác bỏ H₀" if reject_h0 else "Chưa bác bỏ H₀"

    # Đối chứng Pearson trên dữ liệu gốc
    pearson_r, _, _, _ = pearson_correlation(xs, ys)
    pearson_p = pearson_significance_test(pearson_r, n)
    pearson_reject = pearson_p <= alpha

    if abs(rs_exact) < 1e-12:
        direction_label = "Không đơn điệu (rₛ ≈ 0)"
    elif rs_exact > 0:
        direction_label = "Đồng biến (+)"
    else:
        direction_label = "Nghịch biến (−)"

    return SpearmanResult(
        n=n,
        x=xs,
        y=ys,
        ranks_x=ranks_x,
        ranks_y=ranks_y,
        diffs=diffs,
        sum_d=sum_d,
        sum_d2=sum_d2,
        ties_x=ties_x,
        ties_y=ties_y,
        has_ties=has_ties,
        r_bar=r_bar,
        sx=sx,
        sy=sy,
        sxy=sxy,
        rs_exact=rs_exact,
        rs_shortcut=rs_shortcut,
        strength_label=interpret_strength_evans(rs_exact),
        direction_label=direction_label,
        alpha=alpha,
        method_branch=method_branch,
        critical_value=critical_value,
        z_stat=z_stat,
        p_value_z=p_value_z,
        p_value_t_approx=p_value_t_approx,
        reject_h0=reject_h0,
        decision_text=decision_text,
        pearson_r=pearson_r,
        pearson_p_value=pearson_p,
        pearson_reject_h0=pearson_reject,
    )
