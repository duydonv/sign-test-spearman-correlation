"""
Core pure-Python statistical implementations (Standard Library only).

Tuân thủ yêu cầu đề bài: KHÔNG sử dụng bất kỳ hàm kiểm định có sẵn nào từ
scipy, statsmodels, pandas hay numpy. Toàn bộ xác suất nhị thức, thứ hạng
đồng hạng (mid-rank), tương quan Pearson trên hạng, và kiểm định được cài đặt
từ đầu chỉ bằng module `math`.
"""

from .sign_test import (
    SignTestResult,
    comb_exact,
    binomial_pmf,
    binomial_cdf,
    binomial_sf_inclusive,
    sign_test_from_counts,
    sign_test_one_sample,
    sign_test_paired,
    sign_test_from_differences,
)
from .spearman import (
    SpearmanResult,
    SPEARMAN_CRITICAL_TWO_SIDED,
    assign_mid_ranks,
    pearson_correlation,
    spearman_rank_test,
    interpret_strength_evans,
)
from .comparisons import (
    TTestResult,
    ZTestResult,
    descriptive_stats,
    one_sample_t_test,
    proportion_z_test,
    pearson_significance_test,
)

__all__ = [
    "SignTestResult",
    "comb_exact",
    "binomial_pmf",
    "binomial_cdf",
    "binomial_sf_inclusive",
    "sign_test_from_counts",
    "sign_test_one_sample",
    "sign_test_paired",
    "sign_test_from_differences",
    "SpearmanResult",
    "SPEARMAN_CRITICAL_TWO_SIDED",
    "assign_mid_ranks",
    "pearson_correlation",
    "spearman_rank_test",
    "interpret_strength_evans",
    "TTestResult",
    "ZTestResult",
    "descriptive_stats",
    "one_sample_t_test",
    "proportion_z_test",
    "pearson_significance_test",
]
