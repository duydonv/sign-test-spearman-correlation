"""
Ứng dụng Demo trực quan hóa — Sign Test & Spearman's Rank Correlation (Nhóm 5 · HUST).

Chạy ứng dụng:
    streamlit run app.py
"""

import csv
import io
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import streamlit as st

from core import (
    sign_test_one_sample,
    sign_test_from_counts,
    sign_test_from_differences,
    sign_test_paired,
    spearman_rank_test,
    one_sample_t_test,
    proportion_z_test,
)
from data import SIGN_TEST_EXAMPLES, SPEARMAN_EXAMPLES
from ui import (
    inject_custom_css,
    render_hero_header,
    render_kpi_card,
    render_badge,
    render_callout,
    render_section_header,
    render_comparison_table,
    plot_binomial_distribution,
    plot_pvalue_comparison,
    plot_battery_diverging,
    plot_spearman_dual_space,
    plot_spearman_z_curve,
)

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def fmt_vn(val: float, decimals: int = 5) -> str:
    """Định dạng số dùng dấu phẩy thập phân đồng nhất với slide."""
    return f"{val:.{decimals}f}".replace(".", ",")


def fmt_w_alpha(res) -> str:
    if not res.rejection_region:
        return "∅"
    if res.alternative == "less":
        return f"{{0..{res.critical_left}}}"
    if res.alternative == "greater":
        return f"{{{res.critical_right}..{res.n_effective}}}"
    return f"{{0..{res.critical_left}}} ∪ {{{res.critical_right}..{res.n_effective}}}"


def decision_pill(reject: bool) -> str:
    return (
        render_badge("Bác bỏ H₀", "emerald")
        if reject
        else render_badge("Chưa bác bỏ H₀", "amber")
    )


def parse_number_list(raw: str) -> List[float]:
    """Tách chuỗi số nhập tay (chấp nhận dấu phẩy, khoảng trắng, chấm phẩy hoặc xuống dòng)."""
    cleaned = raw.replace(";", " ").replace(",", " ").replace("\n", " ")
    tokens = [tok.strip() for tok in cleaned.split() if tok.strip()]
    if not tokens:
        raise ValueError("Chưa có số liệu nào được nhập.")
    return [float(t) for t in tokens]


# =============================================================================
# TAB 1 — KIỂM CHỨNG TOÀN BỘ 6 VÍ DỤ CHÍNH + PHỤ LỤC & XEM NHANH MÃ NGUỒN CORE
# =============================================================================
def render_tab_overview() -> None:
    col_left, col_right = st.columns(2, gap="medium")

    # --- BẢNG KIỂM CHỨNG SIGN TEST ---
    with col_left:
        with st.container(border=True):
            render_section_header(
                "Phần 1 · Kiểm chứng Sign Test",
                "Tính trực tiếp từ core/sign_test.py",
            )
            rice = SIGN_TEST_EXAMPLES["rice"]
            r_rice = sign_test_one_sample(rice["data"], rice["m0"], rice["alternative"], rice["alpha"])

            coke = SIGN_TEST_EXAMPLES["coca_pepsi"]
            r_coke = sign_test_from_counts(coke["n_pos"], coke["n_neg"], coke["n_zero"], coke["alternative"], coke["alpha"])

            ai = SIGN_TEST_EXAMPLES["ai_battery"]
            r_ai = sign_test_from_differences(ai["differences"], ai["alternative"], ai["alpha"])

            coin = SIGN_TEST_EXAMPLES["coin_appendix"]
            r_coin = sign_test_from_counts(coin["n_pos"], coin["n_neg"], coin["n_zero"], coin["alternative"], coin["alpha"])

            sign_rows = [
                (
                    f"<b>VD1 · Gói gạo 1 kg</b><br><span style='color:#64748B;font-size:0.78rem;'>1 mẫu · Trái · n={r_rice.n_effective}, k={r_rice.k_observed}</span>",
                    f"<span class='mono'>{fmt_vn(r_rice.p_value, 5)}</span>",
                    f"<span class='mono'>{fmt_w_alpha(r_rice)}</span>",
                    decision_pill(r_rice.reject_h0),
                ),
                (
                    f"<b>VD2 · Coca–Pepsi</b><br><span style='color:#64748B;font-size:0.78rem;'>Ghép cặp · 2 phía · Loại 15 hòa → n={r_coke.n_effective}</span>",
                    f"<span class='mono'>{fmt_vn(r_coke.p_value, 5)}</span>",
                    f"<span class='mono'>{fmt_w_alpha(r_coke)}</span>",
                    decision_pill(r_coke.reject_h0),
                ),
                (
                    f"<b>VD3 · AI tiết kiệm pin</b><br><span style='color:#64748B;font-size:0.78rem;'>Ghép cặp · Phải · n={r_ai.n_effective}, k={r_ai.k_observed}</span>",
                    f"<span class='mono'>{fmt_vn(r_ai.p_value, 5)}</span>",
                    f"<span class='mono'>{fmt_w_alpha(r_ai)}</span>",
                    decision_pill(r_ai.reject_h0),
                ),
                (
                    f"<span style='color:#475569;'>PL · Đồng xu (8 lần)</span><br><span style='color:#94A3B8;font-size:0.78rem;'>Exact Binomial · 2 phía · n={r_coin.n_effective}, k={r_coin.k_observed}</span>",
                    f"<span class='mono'>{fmt_vn(r_coin.p_value, 5)}</span>",
                    f"<span class='mono'>{fmt_w_alpha(r_coin)}</span>",
                    decision_pill(r_coin.reject_h0),
                ),
            ]
            render_comparison_table(["Ví dụ", "p-value", "Miền Wα", "Kết luận"], sign_rows)

    # --- BẢNG KIỂM CHỨNG SPEARMAN ---
    with col_right:
        with st.container(border=True):
            render_section_header(
                "Phần 2 · Kiểm chứng Spearman rₛ",
                "Tính trực tiếp từ core/spearman.py",
            )
            sp_rows = []
            for key, short_name, is_main in [
                ("vd1_outlier", "VD1 · 10 SV ngoại lai 30h", True),
                ("vd2_ties", "VD2 · 10 SV có đồng hạng", True),
                ("vd3_large", "VD3 · Lớp 40 SV mẫu lớn", True),
                ("wifi_appendix", "PL A · Wi-Fi (24 vị trí)", False),
                ("u_shape_appendix", "PL B · Bẫy chữ U ngược", False),
            ]:
                ex = SPEARMAN_EXAMPLES[key]
                r = spearman_rank_test(ex["x"], ex["y"], ex["alpha"])
                if r.method_branch == "table":
                    crit_str = f"r₀,₀₅({r.n}) ≈ {fmt_vn(r.critical_value, 4)}"
                    branch_note = f"n={r.n} · Tra bảng"
                else:
                    crit_str = f"z = {fmt_vn(r.z_stat, 3)} > 1,96"
                    branch_note = f"n={r.n} · Xấp xỉ z"
                title_html = (
                    f"<b>{short_name}</b>"
                    if is_main
                    else f"<span style='color:#475569;'>{short_name}</span>"
                )
                sp_rows.append(
                    (
                        f"{title_html}<br><span style='color:#64748B;font-size:0.78rem;'>{branch_note} · Pearson r = {fmt_vn(r.pearson_r, 3)}</span>",
                        f"<span class='mono'><b>{fmt_vn(r.rs_exact, 3 if r.n != 24 else 4)}</b></span>",
                        f"<span class='mono'>{crit_str}</span>",
                        decision_pill(r.reject_h0),
                    )
                )
            render_comparison_table(["Ví dụ", "rₛ chính xác", "Kiểm định H₀", "Kết luận"], sp_rows)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Accordion xem nhanh mã nguồn lõi ngay trong ứng dụng (tiện giải thích nhanh 30s lúc Demo)
    with st.expander("🔍 Các hàm lõi tự cài đặt", expanded=False):
        code_col1, code_col2 = st.columns(2)
        base_dir = Path(__file__).resolve().parent
        with code_col1:
            st.caption("`core/sign_test.py` — Tự cài đặt tổ hợp C(n, k) & xác suất nhị thức chính xác")
            st.code(
                """def comb_exact(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    result = 1
    for i in range(1, k + 1):
        result = (result * (n - k + i)) // i
    return result

def binomial_cdf(n: int, k: int, p: float = 0.5) -> float:
    return sum(comb_exact(n, j) for j in range(0, k + 1)) / (2 ** n)

# p-value 2 phía chính xác:
p_value = min(1.0, 2.0 * min(p_left, p_right))""",
                language="python",
            )
        with code_col2:
            st.caption("`core/spearman.py` — Tự cài đặt xếp hạng mid-rank & Pearson trên hai dãy hạng")
            st.code(
                """def assign_mid_ranks(values):
    indexed = sorted(enumerate(values), key=lambda p: p[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        mid_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = mid_rank
        i = j + 1
    return ranks

# Khi n >= 30:
z = rs_exact * math.sqrt(n - 1.0)
p_value_z = math.erfc(abs(z) / math.sqrt(2.0))""",
                language="python",
            )


# =============================================================================
# TAB 2 — TRỰC QUAN HÓA SIGN TEST (TƯƠNG TÁC ĐỘNG + ĐỔI ĐƯỢC MỌI VÍ DỤ)
# =============================================================================
def render_tab_sign_test() -> None:
    # Thanh chọn ví dụ & mức ý nghĩa alpha gọn trên 1 hàng
    sel_col, alpha_col = st.columns([3.5, 1.0], gap="medium")
    example_keys = ["rice", "coca_pepsi", "ai_battery", "coin_appendix"]
    with sel_col:
        chosen_key = st.selectbox(
            "Chọn ví dụ Sign Test muốn trực quan hóa:",
            options=example_keys,
            format_func=lambda k: SIGN_TEST_EXAMPLES[k]["short_title"],
            key="sign_example_selector",
        )
    with alpha_col:
        alpha = st.selectbox(
            "Mức ý nghĩa α",
            options=[0.05, 0.01, 0.10],
            format_func=lambda a: f"α = {fmt_vn(a, 2)}",
            key="sign_alpha_selector",
        )

    ex = SIGN_TEST_EXAMPLES[chosen_key]

    # --- VÍ DỤ 1: GÓI GẠO 1 KG (THANH TRƯỢT NGOẠI LAI TRỰC TIẾP) ---
    if chosen_key == "rice":
        original_weight = int(ex["data"][ex["outlier_index"]])
        if "rice_outlier_g" not in st.session_state:
            st.session_state["rice_outlier_g"] = original_weight

        left_col, right_col = st.columns([1.35, 1.0], gap="medium")

        with right_col:
            with st.container(border=True):
                render_section_header(
                    "Thử nghiệm ngoại lai trực tiếp",
                    "Thay đổi khối lượng duy nhất gói gạo #30 (ban đầu 1.010 g)",
                )
                b1, b2, b3 = st.columns(3)
                if b1.button("Gốc (1.010 g)", width="stretch"):
                    st.session_state["rice_outlier_g"] = original_weight
                if b2.button("Slide (1.150 g)", width="stretch"):
                    st.session_state["rice_outlier_g"] = 1150
                if b3.button("Cực đoan (2.000 g)", width="stretch"):
                    st.session_state["rice_outlier_g"] = 2000

                w30 = st.slider(
                    "Khối lượng gói gạo #30 (g)",
                    min_value=980,
                    max_value=2200,
                    step=10,
                    key="rice_outlier_g",
                )

                # Tính toán live từ core/
                weights = list(ex["data"])
                weights[ex["outlier_index"]] = float(w30)
                res_sign = sign_test_one_sample(weights, ex["m0"], "less", alpha)
                res_t = one_sample_t_test(weights, ex["m0"], "less", alpha)

                delta_g = w30 - original_weight
                st.markdown(
                    f"<div style='font-size:0.84rem;color:#475569;margin-bottom:8px;'>"
                    f"Gói #30: <b>{w30:,} g</b> ({delta_g:+d} g so với gốc) · "
                    f"Trung vị mẫu: <b>{res_t.median:.0f} g</b> · Trung bình mẫu: <b>{fmt_vn(res_t.mean, 2)} g</b>"
                    f"</div>".replace(",", "."),
                    unsafe_allow_html=True,
                )

                # Bảng so sánh đối đầu Sign Test vs t-Test
                rows = [
                    (
                        "<b>Sign Test</b> (Trung vị)",
                        f"<span class='mono'>k = {res_sign.k_observed}/{res_sign.n_effective}</span>",
                        f"<span class='mono'><b>{fmt_vn(res_sign.p_value, 5)}</b></span>",
                        decision_pill(res_sign.reject_h0),
                    ),
                    (
                        "<b>One-sample t-Test</b> (TB)",
                        f"<span class='mono'>t = {fmt_vn(res_t.t_stat, 4)}</span>",
                        f"<span class='mono'><b>{fmt_vn(res_t.p_value, 5)}</b></span>",
                        decision_pill(res_t.reject_h0),
                    ),
                ]
                render_comparison_table(["Phương pháp", "Thống kê", "p-value", "Kết luận"], rows)

                st.plotly_chart(
                    plot_pvalue_comparison(res_sign.p_value, res_t.p_value, "t-Test (TB)", alpha),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )

        with left_col:
            # KPI row nhỏ gọn phía trên biểu đồ
            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Dấu (+ / − / 0)", f"{res_sign.n_pos} / {res_sign.n_neg} / {res_sign.n_zero}", f"70% gói nhẹ hơn 1.000 g", "teal")
            with k2:
                render_kpi_card("p-value Sign Test", fmt_vn(res_sign.p_value, 5), f"Miền bác bỏ Wα = {fmt_w_alpha(res_sign)}", "rose" if res_sign.reject_h0 else "amber")
            with k3:
                render_kpi_card("p-value t-Test", fmt_vn(res_t.p_value, 5), f"x̄ = {fmt_vn(res_t.mean, 2)} g (m₀ = 1.000 g)", "blue")

            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                fig_bin = plot_binomial_distribution(
                    res_sign,
                    title=f"Phân phối K ~ B({res_sign.n_effective}; 0,5) · {ex['h0_text']} vs {ex['h1_text']}",
                    x_label="K = số gói nặng hơn 1.000 g",
                    height=370,
                )
                st.plotly_chart(fig_bin, width="stretch", theme=None, config=PLOTLY_CONFIG)

        render_callout(
            f"<b>Nhận xét trọng tâm:</b> {ex['highlight']} "
            f"(Kéo gói #30 lên trên 1.000 g dù tới <b>2.000 g</b> thì dấu vẫn là <b>(+)</b> nên biểu đồ Sign Test đứng yên hoàn toàn!)",
            variant="teal",
            icon="⚖️",
        )

    # --- VÍ DỤ 2: COCA-COLA VS PEPSI (CHUYỂN 2 PHÍA / 1 PHÍA & ĐỐI CHIẾU WILCOXON) ---
    elif chosen_key == "coca_pepsi":
        left_col, right_col = st.columns([1.35, 1.0], gap="medium")

        with right_col:
            with st.container(border=True):
                render_section_header(
                    "Điều chỉnh kịch bản Thử mù",
                    "Chỉ ghi nhận chiều hướng (+ / − / 0) — không chấm điểm",
                )
                alt_map = {
                    "Hai phía (H₁: p ≠ 0,5) — Chuẩn Slide": "two-sided",
                    "Một phía phải (H₁: p > 0,5)": "greater",
                    "Một phía trái (H₁: p < 0,5)": "less",
                }
                alt_label = st.radio("Dạng giả thuyết kiểm định:", list(alt_map.keys()), index=0)
                alt_code = alt_map[alt_label]

                c_s1, c_s2, c_s3 = st.columns(3)
                n_pos = c_s1.number_input("Coca (+)", min_value=0, max_value=50, value=12, step=1)
                n_neg = c_s2.number_input("Pepsi (−)", min_value=0, max_value=50, value=3, step=1)
                n_zero = c_s3.number_input("Hòa (0)", min_value=0, max_value=50, value=15, step=1)

                if n_pos + n_neg == 0:
                    st.error("Cần ít nhất 1 người có lựa chọn rõ ràng (Coca + Pepsi > 0).")
                    return

                res = sign_test_from_counts(int(n_pos), int(n_neg), int(n_zero), alt_code, alpha)

                st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
                rows = [
                    (
                        "<b>Sign Test</b>",
                        "Chỉ cần chiều hướng (+/−)",
                        f"<span class='mono'><b>{fmt_vn(res.p_value, 5)}</b></span>",
                        decision_pill(res.reject_h0),
                    ),
                    (
                        "<b>Wilcoxon Signed-Rank</b>",
                        "Cần hạng độ lớn |Dᵢ|",
                        "<span class='mono' style='color:#94A3B8;'>N/A</span>",
                        render_badge("Không áp dụng được", "rose"),
                    ),
                ]
                render_comparison_table(["Phương pháp", "Yêu cầu dữ liệu", "p-value", "Kết luận"], rows)

                pct_clear = (res.n_pos / res.n_effective) * 100
                pct_all = (res.n_pos / res.n_total) * 100
                st.markdown(
                    f"<div style='margin-top:12px;padding:10px 12px;background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;font-size:0.84rem;color:#334155;'>"
                    f"• Loại <b>{res.n_zero}</b> trường hợp ngang nhau → cỡ mẫu hiệu dụng <b>n = {res.n_effective}</b>.<br>"
                    f"• Tỷ lệ chọn Coca trong nhóm có ưu tiên: <b>{pct_clear:.1f}%</b> ({res.n_pos}/{res.n_effective}).<br>"
                    f"• Tính trên tổng {res.n_total} người thử: <b>{pct_all:.1f}%</b> ({res.n_pos}/{res.n_total})."
                    f"</div>",
                    unsafe_allow_html=True,
                )

        with left_col:
            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Cỡ mẫu hiệu dụng", f"n = {res.n_effective}", f"Tổng N = {res.n_total} (loại {res.n_zero} hòa)", "teal")
            with k2:
                render_kpi_card("p-value chính xác", fmt_vn(res.p_value, 5), f"Đuôi phải: {fmt_vn(res.p_right, 5)}", "rose" if res.reject_h0 else "amber")
            with k3:
                render_kpi_card("Miền bác bỏ Wα", fmt_w_alpha(res), f"Mức α thực tế = {fmt_vn(res.actual_alpha, 5)}", "slate")

            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                fig_bin = plot_binomial_distribution(
                    res,
                    title=f"Phân phối K ~ B({res.n_effective}; 0,5) · Kiểm định {'2 phía' if alt_code == 'two-sided' else '1 phía'}",
                    x_label="K = số người chọn Coca-Cola",
                    height=370,
                )
                st.plotly_chart(fig_bin, width="stretch", theme=None, config=PLOTLY_CONFIG)

        render_callout(f"<b>Nhận xét trọng tâm:</b> {ex['highlight']}", variant="teal", icon="🥤")

    # --- VÍ DỤ 3: AI TIẾT KIỆM PIN (ĐÁNH ĐỔI POWER VS PAIRED T-TEST) ---
    elif chosen_key == "ai_battery":
        left_col, right_col = st.columns([1.25, 1.05], gap="medium")

        with right_col:
            with st.container(border=True):
                render_section_header(
                    "Thử nghiệm độ lớn chênh lệch pin",
                    "Nhân độ lớn các máy tăng pin — dấu (+/−) không hề đổi!",
                )
                scale = st.slider(
                    "Hệ số nhân độ lớn mức tăng của 8 máy (+)",
                    min_value=0.5,
                    max_value=2.5,
                    value=1.0,
                    step=0.25,
                    format="%.2fx",
                )
                diffs = [d * scale if d > 0 else float(d) for d in ex["differences"]]
                res_sign = sign_test_from_differences(diffs, "greater", alpha)
                res_t = one_sample_t_test(diffs, 0.0, "greater", alpha)

                pos_sum = sum(d for d in diffs if d > 0)
                neg_sum = sum(d for d in diffs if d < 0)
                st.markdown(
                    f"<div style='font-size:0.84rem;color:#475569;margin-bottom:8px;'>"
                    f"8 máy tăng: <b>+{pos_sum:.0f} phút</b> · 4 máy giảm: <b>{neg_sum:.0f} phút</b> · "
                    f"Trung bình: <b>+{fmt_vn(res_t.mean, 1)} phút/máy</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                rows = [
                    (
                        "<b>Sign Test</b> (Chỉ đếm dấu)",
                        f"<span class='mono'>K = {res_sign.k_observed}/{res_sign.n_effective}</span>",
                        f"<span class='mono'><b>{fmt_vn(res_sign.p_value, 5)}</b></span>",
                        decision_pill(res_sign.reject_h0),
                    ),
                    (
                        "<b>Paired t-Test</b> (Dùng độ lớn)",
                        f"<span class='mono'>t = {fmt_vn(res_t.t_stat, 4)}</span>",
                        f"<span class='mono'><b>{fmt_vn(res_t.p_value, 5)}</b></span>",
                        decision_pill(res_t.reject_h0),
                    ),
                ]
                render_comparison_table(["Phương pháp", "Thống kê", "p-value", "Kết luận"], rows)

                st.plotly_chart(
                    plot_battery_diverging(diffs, height=235),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )

        with left_col:
            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Tỷ lệ tăng pin", f"{res_sign.k_observed} / {res_sign.n_effective}", f"{res_sign.p_hat * 100:.1f}% máy dùng lâu hơn", "teal")
            with k2:
                render_kpi_card("p-value Sign Test", fmt_vn(res_sign.p_value, 5), f"Ngưỡng bác bỏ Wα = {fmt_w_alpha(res_sign)}", "amber")
            with k3:
                render_kpi_card("p-value Paired t-Test", fmt_vn(res_t.p_value, 5), f"t = {fmt_vn(res_t.t_stat, 3)} (df = {res_t.df})", "blue")

            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                fig_bin = plot_binomial_distribution(
                    res_sign,
                    title=f"Phân phối K ~ B({res_sign.n_effective}; 0,5) · k = 8 nằm ngoài Wα = {{10, 11, 12}}",
                    x_label="K = số smartphone tăng thời lượng pin",
                    height=370,
                )
                st.plotly_chart(fig_bin, width="stretch", theme=None, config=PLOTLY_CONFIG)

        render_callout(f"<b>Bài học phản biện:</b> {ex['highlight']}", variant="amber", icon="🔋")

    # --- PHỤ LỤC: ĐỒNG XU (MẪU NHỎ EXACT BINOMIAL VS Z-TEST) ---
    else:
        left_col, right_col = st.columns([1.35, 1.0], gap="medium")
        with right_col:
            with st.container(border=True):
                render_section_header(
                    "Thử nghiệm cỡ mẫu nhỏ vs Xấp xỉ chuẩn",
                    "Điều kiện Z-test đòi hỏi np₀ ≥ 5 và n(1 − p₀) ≥ 5",
                )
                n_toss = st.slider("Số lần tung đồng xu (n)", min_value=6, max_value=30, value=8, step=1)
                k_heads = st.slider("Số lần ra mặt ngửa (k)", min_value=0, max_value=n_toss, value=min(7, n_toss), step=1)

                res_sign = sign_test_from_counts(k_heads, n_toss - k_heads, 0, "two-sided", alpha)
                res_z = proportion_z_test(k_heads, n_toss, 0.5, "two-sided", alpha)

                np0 = n_toss * 0.5
                ok_badge = render_badge(f"np₀ = {np0:g} ≥ 5 (Đạt)", "emerald") if np0 >= 5 else render_badge(f"np₀ = {np0:g} < 5 (Vi phạm!)", "rose")
                st.markdown(f"<div style='margin-bottom:10px;'>Điều kiện xấp xỉ chuẩn: {ok_badge}</div>", unsafe_allow_html=True)

                rows = [
                    (
                        "<b>Exact Binomial</b> (Nhị thức)",
                        f"<span class='mono'>k = {k_heads}/{n_toss}</span>",
                        f"<span class='mono'><b>{fmt_vn(res_sign.p_value, 5)}</b></span>",
                        decision_pill(res_sign.reject_h0),
                    ),
                    (
                        "<b>Z-Test tỷ lệ</b> (Chuẩn)",
                        f"<span class='mono'>z = {fmt_vn(res_z.z_stat, 4)}</span>",
                        f"<span class='mono'><b>{fmt_vn(res_z.p_value, 5)}</b></span>",
                        decision_pill(res_z.reject_h0),
                    ),
                ]
                render_comparison_table(["Phương pháp", "Thống kê", "p-value (2 phía)", "Kết luận"], rows)
                st.plotly_chart(
                    plot_pvalue_comparison(res_sign.p_value, res_z.p_value, "Z-Test", alpha),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )

        with left_col:
            with st.container(border=True):
                fig_bin = plot_binomial_distribution(
                    res_sign,
                    title=f"Nhị thức rời rạc B({n_toss}; 0,5) so với đường cong chuẩn N({n_toss * 0.5:g}; {n_toss * 0.25:g})",
                    x_label="K = số lần ra mặt ngửa",
                    show_normal_overlay=True,
                    height=430,
                )
                st.plotly_chart(fig_bin, width="stretch", theme=None, config=PLOTLY_CONFIG)

        render_callout(f"<b>Ghi chú Phụ lục:</b> {ex['highlight']}", variant="blue", icon="🪙")


# =============================================================================
# TAB 3 — TRỰC QUAN HÓA SPEARMAN (SONG SONG 2 KHÔNG GIAN + ĐỔI ĐƯỢC MỌI VÍ DỤ)
# =============================================================================
def render_tab_spearman() -> None:
    sel_col, alpha_col = st.columns([3.5, 1.0], gap="medium")
    sp_keys = ["vd1_outlier", "vd2_ties", "vd3_large", "wifi_appendix", "u_shape_appendix"]
    with sel_col:
        chosen_key = st.selectbox(
            "Chọn ví dụ Spearman muốn trực quan hóa:",
            options=sp_keys,
            format_func=lambda k: SPEARMAN_EXAMPLES[k]["short_title"],
            key="sp_example_selector",
        )
    with alpha_col:
        alpha = st.selectbox(
            "Mức ý nghĩa α",
            options=[0.05, 0.01, 0.10],
            format_func=lambda a: f"α = {fmt_vn(a, 2)}",
            key="sp_alpha_selector",
        )

    ex = SPEARMAN_EXAMPLES[chosen_key]
    xs = list(ex["x"])
    ys = list(ex["y"])
    highlight_idx: Optional[int] = None

    # Thanh tương tác ngoại lai trực tiếp cho VD1
    if chosen_key == "vd1_outlier":
        if "sp_vd1_hours" not in st.session_state:
            st.session_state["sp_vd1_hours"] = 30
        with st.container(border=True):
            c_txt, c_b1, c_b2, c_b3 = st.columns([2.4, 0.85, 0.85, 0.85])
            c_txt.markdown(
                "<div style='padding-top:4px;font-size:0.9rem;font-weight:600;color:#0F172A;'>"
                "Thử nghiệm ngoại lai: kéo số giờ ôn của Sinh viên #10 (điểm 7,5)</div>",
                unsafe_allow_html=True,
            )
            if c_b1.button("Không ngoại lai (10h)", width="stretch"):
                st.session_state["sp_vd1_hours"] = 10
            if c_b2.button("Slide gốc (30h)", width="stretch"):
                st.session_state["sp_vd1_hours"] = 30
            if c_b3.button("Cực đoan (60h)", width="stretch"):
                st.session_state["sp_vd1_hours"] = 60

            sv10_h = st.slider(
                "Số giờ ôn của SV #10",
                min_value=8,
                max_value=60,
                step=1,
                key="sp_vd1_hours",
                label_visibility="collapsed",
            )
            xs[ex["outlier_idx"]] = float(sv10_h)
            highlight_idx = ex["outlier_idx"]

    # Tính toán hoàn toàn từ core/spearman.py
    res = spearman_rank_test(xs, ys, alpha=alpha)

    # 4 thẻ KPI tổng quan
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        tie_note = (
            f"Rút gọn: {fmt_vn(res.rs_shortcut, 4)} ({len(res.ties_x)} nhóm X, {len(res.ties_y)} nhóm Y)"
            if res.has_ties
            else f"Không đồng hạng · Σd² = {res.sum_d2:g}"
        )
        render_kpi_card("Spearman rₛ (Chính xác)", fmt_vn(res.rs_exact, 4), tie_note, "teal")
    with k2:
        if res.method_branch == "table":
            crit_lbl = f"r_{fmt_vn(alpha, 2)}({res.n}) ≈ {fmt_vn(res.critical_value, 4)}" if res.critical_value else "N/A"
            render_kpi_card("Kiểm định Spearman", res.decision_text, f"Tra bảng (n < 30): {crit_lbl}", "emerald" if res.reject_h0 else "amber")
        else:
            render_kpi_card("Kiểm định z (n ≥ 30)", f"z = {fmt_vn(res.z_stat, 3)}", f"{res.decision_text} · p = {fmt_vn(res.p_value_z, 4)}", "emerald" if res.reject_h0 else "amber")
    with k3:
        p_dec = "Bác bỏ H₀" if res.pearson_reject_h0 else "Chưa bác bỏ H₀"
        render_kpi_card("Đối chiếu Pearson r", fmt_vn(res.pearson_r, 4), f"p = {fmt_vn(res.pearson_p_value, 4)} · {p_dec}", "blue")
    with k4:
        render_kpi_card("Chiều & Độ mạnh", res.strength_label, f"{res.direction_label} (thang Evans 1996)", "slate")

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Hai biểu đồ song song: Không gian gốc vs Không gian thứ hạng
    fig_raw, fig_rank = plot_spearman_dual_space(
        res,
        x_label=ex["x_label"],
        y_label=ex["y_label"],
        highlight_idx=highlight_idx,
        height=395,
    )
    sc1, sc2 = st.columns(2, gap="medium")
    with sc1:
        with st.container(border=True):
            st.plotly_chart(fig_raw, width="stretch", theme=None, config=PLOTLY_CONFIG)
    with sc2:
        with st.container(border=True):
            st.plotly_chart(fig_rank, width="stretch", theme=None, config=PLOTLY_CONFIG)

    # Nếu là VD3 mẫu lớn (n >= 30), hiển thị thêm biểu đồ phân phối chuẩn tắc z
    if res.method_branch == "z_approx":
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.plotly_chart(plot_spearman_z_curve(res, height=235), width="stretch", theme=None, config=PLOTLY_CONFIG)

    # Thông điệp đúc kết
    callout_var = "amber" if chosen_key == "u_shape_appendix" else "teal"
    callout_icon = "⚠️" if chosen_key == "u_shape_appendix" else "📈"
    render_callout(f"<b>Nhận xét trọng tâm:</b> {ex['highlight']}", variant=callout_var, icon=callout_icon)

    # Expander xem bảng xếp hạng & chi tiết hiệu chỉnh đồng hạng (rất hữu ích cho Q&A VD2 / Wi-Fi!)
    with st.expander(f"📋 Xem bảng xếp hạng chi tiết ({res.n} quan sát) & thông số tính toán Pearson trên hạng", expanded=(chosen_key == "vd2_ties")):
        if res.has_ties:
            tx_str = ", ".join(f"{v:g} (t={t} → hạng {r:g})" for v, t, r in res.ties_x) or "Không có"
            ty_str = ", ".join(f"{v:g} (t={t} → hạng {r:g})" for v, t, r in res.ties_y) or "Không có"
            st.markdown(
                f"<div style='font-size:0.85rem;color:#334155;margin-bottom:8px;'>"
                f"<b>Chi tiết công thức Pearson trên hạng:</b> R̄ = {fmt_vn(res.r_bar, 1)} · "
                f"Sₓ = {fmt_vn(res.sx, 2)} · Sᵧ = {fmt_vn(res.sy, 2)} · Sₓᵧ = {fmt_vn(res.sxy, 2)} "
                f"⇒ rₛ = {fmt_vn(res.sxy, 2)} / √({fmt_vn(res.sx, 2)} · {fmt_vn(res.sy, 2)}) = <b>{fmt_vn(res.rs_exact, 4)}</b><br>"
                f"• Đồng hạng X: {tx_str} &nbsp;|&nbsp; • Đồng hạng Y: {ty_str}"
                f"</div>",
                unsafe_allow_html=True,
            )
        df_ranks = pd.DataFrame(
            {
                "#": list(range(1, res.n + 1)),
                ex["x_label"]: res.x,
                ex["y_label"]: res.y,
                "R(x)": res.ranks_x,
                "R(y)": res.ranks_y,
                "d = R(x) − R(y)": res.diffs,
                "d²": [round(d * d, 4) for d in res.diffs],
            }
        )
        st.dataframe(df_ranks, width="stretch", hide_index=True, height=min(390, 42 + 35 * res.n))


# =============================================================================
# TAB 4 — NHẬP NHANH DỮ LIỆU TỰ DO (DỰ PHÒNG Q&A TRÊN LỚP)
# =============================================================================
def render_tab_sandbox() -> None:
    with st.container(border=True):
        mode = st.radio(
            "Chọn phép kiểm định muốn thử nghiệm ngay với dữ liệu mới:",
            options=[
                "Sign Test — 1 mẫu (nhập dãy X & mốc m₀)",
                "Sign Test — Ghép cặp (nhập Trước & Sau)",
                "Sign Test — Nhập nhanh số dấu (+, −, 0)",
                "Spearman — Nhập 2 dãy X, Y (hoặc tải CSV)",
            ],
            horizontal=True,
            key="sb_mode_radio",
        )

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    # 1. Sign Test 1 mẫu
    if mode.startswith("Sign Test — 1 mẫu"):
        c_in, c_out = st.columns([1.0, 1.35], gap="medium")
        with c_in:
            with st.container(border=True):
                raw_x = st.text_area(
                    "Nhập dãy số X (cách nhau bằng dấu phẩy hoặc khoảng trắng):",
                    value="988, 992, 995, 997, 999, 1000, 1004, 991, 993, 989, 1008, 994, 996, 1050",
                    height=110,
                )
                m0 = st.number_input("Trung vị giả thuyết m₀", value=1000.0, step=1.0)
                alt = st.selectbox("Giả thuyết đối H₁", ["two-sided", "less", "greater"],
                                   format_func=lambda a: {"two-sided": "Hai phía (m ≠ m₀)", "less": "Phía trái (m < m₀)", "greater": "Phía phải (m > m₀)"}[a])
                alpha = st.selectbox("Mức α", [0.05, 0.01, 0.10], key="sb_s1_a")
        with c_out:
            try:
                data = parse_number_list(raw_x)
                res = sign_test_one_sample(data, m0, alt, alpha)
                t_res = one_sample_t_test(data, m0, alt, alpha) if len(data) >= 2 else None
                k1, k2, k3 = st.columns(3)
                with k1:
                    render_kpi_card("Dấu (+ / − / 0)", f"{res.n_pos} / {res.n_neg} / {res.n_zero}", f"n hiệu dụng = {res.n_effective}", "teal")
                with k2:
                    render_kpi_card("p-value Sign Test", fmt_vn(res.p_value, 5), f"{res.decision_text} · Wα = {fmt_w_alpha(res)}", "emerald" if res.reject_h0 else "amber")
                with k3:
                    if t_res:
                        render_kpi_card("Đối chiếu t-Test", fmt_vn(t_res.p_value, 5), f"{t_res.decision_text} (t = {fmt_vn(t_res.t_stat, 3)})", "blue")
                st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                with st.container(border=True):
                    st.plotly_chart(plot_binomial_distribution(res, title=f"K ~ B({res.n_effective}; 0,5)", height=330), width="stretch", theme=None, config=PLOTLY_CONFIG)
            except Exception as exc:
                st.error(f"Lỗi dữ liệu đầu vào: {exc}")

    # 2. Sign Test Ghép cặp
    elif mode.startswith("Sign Test — Ghép cặp"):
        c_in, c_out = st.columns([1.0, 1.35], gap="medium")
        with c_in:
            with st.container(border=True):
                raw_bef = st.text_area("Dãy Trước (X):", value="100, 105, 98, 110, 95, 102, 108, 99, 101, 104", height=75)
                raw_aft = st.text_area("Dãy Sau (Y):", value="112, 102, 115, 125, 95, 118, 120, 96, 114, 119", height=75)
                alt = st.selectbox("Giả thuyết đối H₁ (D = Y − X)", ["two-sided", "greater", "less"],
                                   format_func=lambda a: {"two-sided": "Hai phía (m_D ≠ 0)", "greater": "Phía phải (m_D > 0)", "less": "Phía trái (m_D < 0)"}[a])
                alpha = st.selectbox("Mức α", [0.05, 0.01, 0.10], key="sb_sp_a")
        with c_out:
            try:
                bef = parse_number_list(raw_bef)
                aft = parse_number_list(raw_aft)
                res = sign_test_paired(bef, aft, alt, alpha)
                diffs = res.differences or []
                t_res = one_sample_t_test(diffs, 0.0, alt, alpha) if len(diffs) >= 2 else None
                k1, k2, k3 = st.columns(3)
                with k1:
                    render_kpi_card("Dấu (+ / − / 0)", f"{res.n_pos} / {res.n_neg} / {res.n_zero}", f"n hiệu dụng = {res.n_effective}", "teal")
                with k2:
                    render_kpi_card("p-value Sign Test", fmt_vn(res.p_value, 5), f"{res.decision_text} · Wα = {fmt_w_alpha(res)}", "emerald" if res.reject_h0 else "amber")
                with k3:
                    if t_res:
                        render_kpi_card("Paired t-Test", fmt_vn(t_res.p_value, 5), f"{t_res.decision_text} (d̄ = {fmt_vn(t_res.mean, 2)})", "blue")
                st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                with st.container(border=True):
                    st.plotly_chart(plot_binomial_distribution(res, title=f"K ~ B({res.n_effective}; 0,5)", height=330), width="stretch", theme=None, config=PLOTLY_CONFIG)
            except Exception as exc:
                st.error(f"Lỗi dữ liệu đầu vào: {exc}")

    # 3. Sign Test Nhập nhanh số dấu
    elif mode.startswith("Sign Test — Nhập nhanh"):
        c_in, c_out = st.columns([0.9, 1.45], gap="medium")
        with c_in:
            with st.container(border=True):
                n_pos = st.number_input("Số dấu dương (+)", min_value=0, max_value=200, value=14, step=1)
                n_neg = st.number_input("Số dấu âm (−)", min_value=0, max_value=200, value=4, step=1)
                n_zero = st.number_input("Số cặp hòa (0)", min_value=0, max_value=200, value=2, step=1)
                alt = st.selectbox("Giả thuyết đối H₁", ["two-sided", "greater", "less"],
                                   format_func=lambda a: {"two-sided": "Hai phía (p ≠ 0,5)", "greater": "Phía phải (p > 0,5)", "less": "Phía trái (p < 0,5)"}[a])
                alpha = st.selectbox("Mức α", [0.05, 0.01, 0.10], key="sb_sc_a")
        with c_out:
            try:
                res = sign_test_from_counts(int(n_pos), int(n_neg), int(n_zero), alt, alpha)
                k1, k2, k3 = st.columns(3)
                with k1:
                    render_kpi_card("n hiệu dụng", f"{res.n_effective}", f"p̂ = {fmt_vn(res.p_hat, 3)} (loại {res.n_zero} hòa)", "teal")
                with k2:
                    render_kpi_card("p-value chính xác", fmt_vn(res.p_value, 5), res.decision_text, "emerald" if res.reject_h0 else "amber")
                with k3:
                    render_kpi_card("Miền bác bỏ Wα", fmt_w_alpha(res), f"α thực = {fmt_vn(res.actual_alpha, 5)}", "slate")
                st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                with st.container(border=True):
                    st.plotly_chart(plot_binomial_distribution(res, title=f"K ~ B({res.n_effective}; 0,5)", height=330), width="stretch", theme=None, config=PLOTLY_CONFIG)
            except Exception as exc:
                st.error(f"Lỗi dữ liệu đầu vào: {exc}")

    # 4. Spearman tự nhập hoặc upload CSV
    else:
        c_in, c_out = st.columns([0.9, 1.5], gap="medium")
        with c_in:
            with st.container(border=True):
                uploaded = st.file_uploader("Tùy chọn: tải file CSV (2 cột số X, Y)", type=["csv"])
                raw_x = st.text_area("Hoặc nhập dãy X:", value="1, 2, 3, 4, 5, 6, 7, 8, 9, 25", height=75)
                raw_y = st.text_area("Và dãy Y (cùng độ dài):", value="3.5, 4.0, 5.0, 5.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0", height=75)
                alpha = st.selectbox("Mức α", [0.05, 0.01, 0.10], key="sb_spear_a")

        with c_out:
            try:
                if uploaded is not None:
                    content = uploaded.read().decode("utf-8-sig")
                    reader = csv.reader(io.StringIO(content))
                    xs_csv: List[float] = []
                    ys_csv: List[float] = []
                    for row in reader:
                        if len(row) < 2:
                            continue
                        try:
                            xs_csv.append(float(row[0].strip()))
                            ys_csv.append(float(row[1].strip()))
                        except ValueError:
                            continue  # Bỏ qua dòng tiêu đề nếu có
                    xs, ys = xs_csv, ys_csv
                else:
                    xs = parse_number_list(raw_x)
                    ys = parse_number_list(raw_y)

                res = spearman_rank_test(xs, ys, alpha=alpha)
                k1, k2, k3 = st.columns(3)
                with k1:
                    render_kpi_card("Spearman rₛ", fmt_vn(res.rs_exact, 4), f"{res.strength_label} · {res.direction_label}", "teal")
                with k2:
                    sub_b = (
                        f"Bảng rα({res.n}) ≈ {fmt_vn(res.critical_value, 4)}"
                        if res.method_branch == "table" and res.critical_value
                        else (f"z = {fmt_vn(res.z_stat, 3)} (p = {fmt_vn(res.p_value_z, 4)})" if res.z_stat is not None else "n quá nhỏ")
                    )
                    render_kpi_card("Kết luận Spearman", res.decision_text, sub_b, "emerald" if res.reject_h0 else "amber")
                with k3:
                    render_kpi_card("Đối chiếu Pearson r", fmt_vn(res.pearson_r, 4), f"p = {fmt_vn(res.pearson_p_value, 4)}", "blue")

                st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                fig_raw, fig_rank = plot_spearman_dual_space(res, "Biến X", "Biến Y", height=320)
                p1, p2 = st.columns(2)
                with p1:
                    with st.container(border=True):
                        st.plotly_chart(fig_raw, width="stretch", theme=None, config=PLOTLY_CONFIG)
                with p2:
                    with st.container(border=True):
                        st.plotly_chart(fig_rank, width="stretch", theme=None, config=PLOTLY_CONFIG)
            except Exception as exc:
                st.error(f"Lỗi dữ liệu đầu vào: {exc}")


# =============================================================================
# ENTRY POINT
# =============================================================================
def main() -> None:
    st.set_page_config(
        page_title="Sign Test & Spearman · Nhóm 5",
        page_icon="📐",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()
    render_hero_header()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊  Kiểm chứng Slide (6 VD)",
            "⚖️  Trực quan Sign Test",
            "📈  Trực quan Spearman",
            "🧪  Tự nhập dữ liệu (Q&A)",
        ]
    )

    with tab1:
        render_tab_overview()
    with tab2:
        render_tab_sign_test()
    with tab3:
        render_tab_spearman()
    with tab4:
        render_tab_sandbox()


if __name__ == "__main__":
    main()
