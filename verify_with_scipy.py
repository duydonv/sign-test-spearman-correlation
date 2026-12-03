"""
Script kiểm thử chéo ĐỘC LẬP giữa thuật toán tự cài đặt trong `core/` và `scipy.stats`.

Lưu ý:
  - File này KHÔNG được import trong `core/`, `main.py` hay `app.py`.
  - Script so sánh kết quả của từng ví dụ với SciPy theo ngưỡng sai số ghi ở từng phép kiểm tra.
  - Phần cuối kiểm tra quyết định bác bỏ H₀ tại ngưỡng tới hạn Spearman.
"""

from scipy import stats

from core import (
    sign_test_one_sample,
    sign_test_from_counts,
    sign_test_from_differences,
    spearman_rank_test,
    one_sample_t_test,
)
from data import SIGN_TEST_EXAMPLES, SPEARMAN_EXAMPLES


def verify_all() -> None:
    print("=" * 78)
    print("  ĐỐI CHỨNG ĐỘC LẬP: CORE TỰ CÀI ĐẶT (math only) vs SCIPY.STATS")
    print("=" * 78)

    # 1. Sign Test vs scipy.stats.binomtest
    sign_cases = [
        (
            "Sign VD1 — Gói gạo (less)",
            sign_test_one_sample(
                SIGN_TEST_EXAMPLES["rice"]["data"],
                SIGN_TEST_EXAMPLES["rice"]["m0"],
                "less",
            ),
        ),
        (
            "Sign VD2 — Coca-Pepsi (two-sided)",
            sign_test_from_counts(12, 3, 15, "two-sided"),
        ),
        (
            "Sign VD3 — AI pin (greater)",
            sign_test_from_differences(
                SIGN_TEST_EXAMPLES["ai_battery"]["differences"], "greater"
            ),
        ),
        (
            "Sign PL — Đồng xu (two-sided)",
            sign_test_from_counts(7, 1, 0, "two-sided"),
        ),
    ]

    for name, res in sign_cases:
        sp = stats.binomtest(res.k_observed, res.n_effective, p=0.5, alternative=res.alternative)
        diff = abs(res.p_value - sp.pvalue)
        assert diff < 1e-12, f"Mismatch on {name}: {diff}"
        print(f"  [PASS] {name:<36} | core={res.p_value:.8f} | scipy={sp.pvalue:.8f} | Δ={diff:.1e}")

    # 2. Pure-Python t-test helper vs scipy.stats.ttest_1samp
    rice_before = SIGN_TEST_EXAMPLES["rice"]["data"]
    rice_after = list(rice_before)
    rice_after[29] = 1150.0
    for name, arr, mu0, alt in [
        ("t-Test Gói gạo (trước ngoại lai)", rice_before, 1000.0, "less"),
        ("t-Test Gói gạo (sau ngoại lai)", rice_after, 1000.0, "less"),
        ("Paired t-Test AI pin", SIGN_TEST_EXAMPLES["ai_battery"]["differences"], 0.0, "greater"),
    ]:
        mine = one_sample_t_test(arr, mu0, alt)
        sp = stats.ttest_1samp(arr, mu0, alternative=alt)
        diff_t = abs(mine.t_stat - sp.statistic)
        diff_p = abs(mine.p_value - sp.pvalue)
        assert diff_t < 1e-10 and diff_p < 1e-9, f"t-test mismatch {name}: {diff_t}, {diff_p}"
        print(f"  [PASS] {name:<36} | core_p={mine.p_value:.8f} | scipy_p={sp.pvalue:.8f} | Δp={diff_p:.1e}")

    # 3. Spearman vs scipy.stats.spearmanr
    for key, label in [
        ("vd1_outlier", "Spearman VD1 — 10 SV ngoại lai"),
        ("vd2_ties", "Spearman VD2 — 10 SV đồng hạng"),
        ("vd3_large", "Spearman VD3 — 40 SV mẫu lớn"),
        ("wifi_appendix", "Spearman PL A — Wi-Fi 24 điểm"),
        ("u_shape_appendix", "Spearman PL B — Chữ U ngược"),
    ]:
        ex = SPEARMAN_EXAMPLES[key]
        mine = spearman_rank_test(ex["x"], ex["y"])
        sp = stats.spearmanr(ex["x"], ex["y"])
        diff_r = abs(mine.rs_exact - sp.statistic)
        diff_pt = abs(mine.p_value_t_approx - sp.pvalue)
        assert diff_r < 1e-12, f"Spearman r_s mismatch on {label}: {diff_r}"
        assert diff_pt < 1e-9, f"Spearman t-approx p mismatch on {label}: {diff_pt}"
        print(f"  [PASS] {label:<36} | core_rs={mine.rs_exact:+.6f} | scipy_rs={sp.statistic:+.6f} | Δ={diff_r:.1e}")

    # Với n = 6, biên 5% là |rₛ| = 31/35 (24/720 hoán vị ở hai đuôi).
    # Mức kế tiếp phía trong là 29/35 và nằm ngoài miền bác bỏ.
    x = [1, 2, 3, 4, 5, 6]
    for y, expected in [
        ([2, 1, 4, 3, 5, 6], True),
        ([2, 1, 4, 3, 6, 5], False),
    ]:
        for ranks in (y, y[::-1]):
            result = spearman_rank_test(x, ranks, alpha=0.05)
            assert result.critical_value == 31 / 35
            assert result.reject_h0 == expected, f"Sai quyết định tại rₛ = {result.rs_exact}"

    print("\n  Đạt 12 phép đối chiếu SciPy và kiểm tra hai phía của ngưỡng Spearman.")


if __name__ == "__main__":
    verify_all()
