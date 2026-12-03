"""
CLI chạy kiểm chứng toàn bộ ví dụ.

Cách chạy:
    python main.py              # Chạy toàn bộ 6 ví dụ chính + ví dụ phụ lục
    python main.py sign         # Chỉ chạy phần Sign Test
    python main.py spearman     # Chỉ chạy phần Spearman
"""

import sys
from core import (
    sign_test_one_sample,
    sign_test_from_counts,
    sign_test_from_differences,
    spearman_rank_test,
    one_sample_t_test,
    proportion_z_test,
)
from data import SIGN_TEST_EXAMPLES, SPEARMAN_EXAMPLES


def _fmt_w_alpha(res) -> str:
    if not res.rejection_region:
        return "∅"
    if res.alternative == "less":
        return f"{{0..{res.critical_left}}}"
    if res.alternative == "greater":
        return f"{{{res.critical_right}..{res.n_effective}}}"
    return f"{{0..{res.critical_left}}} ∪ {{{res.critical_right}..{res.n_effective}}}"


def run_sign_test_cli() -> None:
    print("\n" + "=" * 86)
    print("  PHẦN 1 — SIGN TEST (KIỂM ĐỊNH DẤU)")
    print("=" * 86)

    # 1. Gói gạo (trước & sau ngoại lai)
    ex = SIGN_TEST_EXAMPLES["rice"]
    res_bef = sign_test_one_sample(ex["data"], ex["m0"], ex["alternative"], ex["alpha"])
    t_bef = one_sample_t_test(ex["data"], ex["m0"], ex["alternative"], ex["alpha"])
    data_out = list(ex["data"])
    data_out[ex["outlier_index"]] = ex["outlier_default"]
    res_aft = sign_test_one_sample(data_out, ex["m0"], ex["alternative"], ex["alpha"])
    t_aft = one_sample_t_test(data_out, ex["m0"], ex["alternative"], ex["alpha"])

    print(f"\n[VD 1] {ex['title']} ({ex['h0_text']} vs {ex['h1_text']}, α = {ex['alpha']})")
    print(f"  • Dấu: {res_bef.n_pos} (+), {res_bef.n_neg} (−), {res_bef.n_zero} (0)  =>  n = {res_bef.n_effective}, k = {res_bef.k_observed}")
    print(f"  • Sign Test: p-value = {res_bef.p_value:.5f} | Wα = {_fmt_w_alpha(res_bef)} (α_thực = {res_bef.actual_alpha:.5f}) => {res_bef.decision_text}")
    print(f"  • Đối chiếu t-Test (trước ngoại lai): mean = {t_bef.mean:.2f} g, t = {t_bef.t_stat:.4f}, p = {t_bef.p_value:.5f} => {t_bef.decision_text}")
    print(f"  • Đối chiếu sau ngoại lai (1 gói 1010 → 1150 g):")
    print(f"      - Sign Test: p-value = {res_aft.p_value:.5f} => {res_aft.decision_text} (KHÔNG ĐỔI)")
    print(f"      - t-Test   : mean = {t_aft.mean:.2f} g, t = {t_aft.t_stat:.4f}, p = {t_aft.p_value:.5f} => {t_aft.decision_text}")

    # 2. Coca-Cola vs Pepsi (2 phía)
    ex = SIGN_TEST_EXAMPLES["coca_pepsi"]
    res = sign_test_from_counts(ex["n_pos"], ex["n_neg"], ex["n_zero"], ex["alternative"], ex["alpha"])
    print(f"\n[VD 2] {ex['title']} ({ex['h0_text']} vs {ex['h1_text']}, α = {ex['alpha']})")
    print(f"  • N = {res.n_total}, loại {res.n_zero} hòa => n = {res.n_effective} ({res.n_pos} Coca, {res.n_neg} Pepsi, p̂ = {res.p_hat:.2f})")
    print(f"  • Sign Test (2 phía): p-value = 2 × {res.p_right:.5f} = {res.p_value:.5f} | Wα = {_fmt_w_alpha(res)} => {res.decision_text}")
    print("  • Đối chiếu Wilcoxon Signed-Rank: Không áp dụng được (thiếu độ lớn chênh lệch |Dᵢ|)")

    # 3. AI tiết kiệm pin
    ex = SIGN_TEST_EXAMPLES["ai_battery"]
    res = sign_test_from_differences(ex["differences"], ex["alternative"], ex["alpha"])
    t_ai = one_sample_t_test(ex["differences"], 0.0, ex["alternative"], ex["alpha"])
    print(f"\n[VD 3] {ex['title']} ({ex['h0_text']} vs {ex['h1_text']}, α = {ex['alpha']})")
    print(f"  • Dấu: {res.n_pos} (+), {res.n_neg} (−), {res.n_zero} (0)  =>  n = {res.n_effective}, k = {res.k_observed}")
    print(f"  • Sign Test     : p-value = {res.p_value:.5f} | Wα = {_fmt_w_alpha(res)} => {res.decision_text}")
    print(f"  • Paired t-Test : mean = +{t_ai.mean:.1f} phút, t = {t_ai.t_stat:.5f}, p = {t_ai.p_value:.5f} => {t_ai.decision_text}")

    # Phụ lục: Đồng xu
    ex = SIGN_TEST_EXAMPLES["coin_appendix"]
    res = sign_test_from_counts(ex["n_pos"], ex["n_neg"], ex["n_zero"], ex["alternative"], ex["alpha"])
    z_coin = proportion_z_test(ex["n_pos"], ex["n_pos"] + ex["n_neg"], 0.5, ex["alternative"], ex["alpha"])
    print(f"\n[Phụ lục] {ex['title']} (n = {res.n_effective}, k = {res.k_observed}, 2 phía)")
    print(f"  • Exact Binomial: p-value = {res.p_value:.5f} | Wα = {_fmt_w_alpha(res)} => {res.decision_text}")
    print(f"  • Z-Test tỷ lệ  : z = {z_coin.z_stat:.5f}, p = {z_coin.p_value:.5f} => {z_coin.decision_text} (sai do np₀ = 4 < 5)")


def run_spearman_cli() -> None:
    print("\n" + "=" * 86)
    print("  PHẦN 2 — SPEARMAN'S RANK CORRELATION")
    print("=" * 86)

    for key, label in [
        ("vd1_outlier", "VD 1"),
        ("vd2_ties", "VD 2"),
        ("vd3_large", "VD 3"),
        ("wifi_appendix", "Phụ lục A"),
        ("u_shape_appendix", "Phụ lục B"),
    ]:
        ex = SPEARMAN_EXAMPLES[key]
        res = spearman_rank_test(ex["x"], ex["y"], ex["alpha"])
        print(f"\n[{label}] {ex['title']} (n = {res.n}, α = {res.alpha})")
        print(f"  • Đồng hạng: {len(res.ties_x)} nhóm X, {len(res.ties_y)} nhóm Y | Σd = {res.sum_d:.1f}, Σd² = {res.sum_d2:.2f}")
        print(f"  • rₛ chính xác (Pearson trên hạng) = {res.rs_exact:.4f}  |  rₛ rút gọn = {res.rs_shortcut:.4f}  ({res.strength_label}, {res.direction_label})")
        if res.method_branch == "table":
            print(f"  • Kiểm định mẫu nhỏ (tra bảng): |rₛ| ≈ {abs(res.rs_exact):.4f} vs r_α({res.n}) ≈ {res.critical_value:.4f} => {res.decision_text}")
        else:
            print(f"  • Kiểm định mẫu lớn (xấp xỉ z): |z| ≈ {abs(res.z_stat):.4f} vs {res.critical_value:.4f} (p_z = {res.p_value_z:.4f}) => {res.decision_text}")
        p_dec = "Bác bỏ H₀" if res.pearson_reject_h0 else "Chưa bác bỏ H₀"
        print(f"  • Đối chiếu Pearson gốc: r = {res.pearson_r:.4f}, p = {res.pearson_p_value:.4f} => {p_dec}")


def main() -> None:
    arg = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
    if arg in ("all", "sign"):
        run_sign_test_cli()
    if arg in ("all", "spearman"):
        run_spearman_cli()
    print("\n" + "=" * 86)
    print("  HOÀN TẤT DEMO NHÓM 5.")
    print("=" * 86 + "\n")


if __name__ == "__main__":
    main()
