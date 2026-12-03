"""
Các hàm vẽ biểu đồ tương tác bằng Plotly.
"""

import math
from typing import List, Optional, Tuple
import plotly.graph_objects as go

from core import SignTestResult, SpearmanResult
from .styles import PALETTE

FONT_FAMILY = "Inter, Segoe UI, sans-serif"


def _base_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 385,
    margin: Optional[dict] = None,
) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=PALETTE["ink"], family=FONT_FAMILY),
            x=0.01,
            xanchor="left",
            y=0.97,
            yanchor="top",
        )
        if title
        else None,
        font=dict(family=FONT_FAMILY, color=PALETTE["ink_secondary"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=margin or dict(l=50, r=20, t=54 if title else 24, b=50),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(color="#FFFFFF", size=12, family=FONT_FAMILY),
        ),
    )
    return fig


def plot_binomial_distribution(
    res: SignTestResult,
    title: str = "",
    x_label: str = "Số dấu dương K",
    show_normal_overlay: bool = False,
    height: int = 400,
) -> go.Figure:
    """
    Vẽ phân phối nhị thức chính xác K ~ B(n; 0.5):
      - Không hiện chữ rối bên trong cột (chỉ hiện tooltip đẹp khi rê chuột).
      - Legend đặt gọn ngay dưới tiêu đề, tách biệt hoàn toàn khỏi trục hoành.
      - Chú thích E(K), k quan sát và k đối xứng tự động né nhau.
    """
    n = res.n_effective
    k_obs = res.k_observed
    w_set = set(res.rejection_region)

    if res.alternative == "less":
        p_tail_set = set(range(0, k_obs + 1))
    elif res.alternative == "greater":
        p_tail_set = set(range(k_obs, n + 1))
    else:
        t = min(k_obs, n - k_obs)
        p_tail_set = set(range(0, t + 1)) | set(range(n - t, n + 1))

    js = [j for j, _ in res.pmf_table]
    probs = [p for _, p in res.pmf_table]

    colors: List[str] = []
    categories: List[str] = []
    for j in js:
        if j in w_set:
            colors.append(PALETTE["rose"])
            categories.append("Miền bác bỏ Wα")
        elif j in p_tail_set:
            colors.append(PALETTE["rose_light"])
            categories.append("Đuôi p-value (ngoài Wα)")
        else:
            colors.append(PALETTE["bar_neutral"])
            categories.append("Vùng chưa bác bỏ")

    hover_texts = [
        f"<b>K = {j}</b><br>"
        f"P(K = {j}) = {p:.5f} ({p * 100:.2f}%)<br>"
        f"Phân loại: {cat}"
        for j, p, cat in zip(js, probs, categories)
    ]

    fig = go.Figure()

    # Dùng customdata thay vì text để tuyệt đối không render chữ bên trong cột
    fig.add_trace(
        go.Bar(
            x=js,
            y=probs,
            marker=dict(
                color=colors,
                line=dict(color="#FFFFFF", width=0.8),
            ),
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
        )
    )

    if show_normal_overlay:
        mu = n * 0.5
        sigma = math.sqrt(n * 0.25)
        xs_curve = [i * (n / 180.0) for i in range(181)]
        ys_curve = [
            (1.0 / (sigma * math.sqrt(2.0 * math.pi)))
            * math.exp(-0.5 * ((x - mu) / sigma) ** 2)
            for x in xs_curve
        ]
        fig.add_trace(
            go.Scatter(
                x=xs_curve,
                y=ys_curve,
                mode="lines",
                name=f"Chuẩn N({mu:g}; {n * 0.25:g})",
                line=dict(color=PALETTE["secondary"], width=2.3, dash="dash"),
                hovertemplate="Xấp xỉ chuẩn: x=%{x:.2f}, f(x)=%{y:.4f}<extra></extra>",
            )
        )

    mean_k = n / 2.0
    max_p = max(probs) if probs else 0.2

    # Đường kỳ vọng E(K) = n/2 đặt cao hẳn lên trên đỉnh cột cao nhất
    fig.add_vline(
        x=mean_k,
        line_width=1.4,
        line_dash="dot",
        line_color="#94A3B8",
    )
    fig.add_annotation(
        x=mean_k,
        y=max_p * 1.16,
        text=f"E(K) = {mean_k:g}",
        showarrow=False,
        font=dict(size=11, color="#475569", family=FONT_FAMILY),
        bgcolor="#F8FAFC",
        bordercolor="#E2E8F0",
        borderwidth=1,
        borderpad=3,
    )

    # Mũi tên chú thích k quan sát trỏ ra phía đuôi trống (né E(K) và mép biên)
    fig.add_vline(
        x=k_obs,
        line_width=2.0,
        line_dash="solid",
        line_color=PALETTE["primary"],
    )
    if k_obs <= 1:
        ax_obs = 48
    elif k_obs >= n - 1:
        ax_obs = -48
    elif k_obs < mean_k:
        ax_obs = -50
    else:
        ax_obs = 50

    fig.add_annotation(
        x=k_obs,
        y=max_p * 0.78,
        text=f"<b>k = {k_obs}</b> (quan sát)",
        showarrow=True,
        arrowhead=2,
        arrowsize=0.9,
        arrowcolor=PALETTE["primary"],
        ax=ax_obs,
        ay=-24,
        font=dict(size=11.5, color=PALETTE["primary"], family=FONT_FAMILY),
        bgcolor="#F0FDFA",
        bordercolor="#99F6E4",
        borderwidth=1,
        borderpad=4,
    )

    # Đánh dấu điểm đối xứng (n - k) khi kiểm định 2 phía và k != n/2
    if res.alternative == "two-sided" and (n - k_obs) != k_obs:
        k_sym = n - k_obs
        if k_sym <= 1:
            ax_sym = 48
        elif k_sym >= n - 1:
            ax_sym = -48
        elif k_sym < mean_k:
            ax_sym = -50
        else:
            ax_sym = 50

        fig.add_vline(
            x=k_sym,
            line_width=1.5,
            line_dash="dash",
            line_color=PALETTE["rose"],
        )
        fig.add_annotation(
            x=k_sym,
            y=max_p * 0.56,
            text=f"k = {k_sym} (đối xứng)",
            showarrow=True,
            arrowhead=2,
            arrowsize=0.85,
            arrowcolor=PALETTE["rose"],
            ax=ax_sym,
            ay=-20,
            font=dict(size=11, color=PALETTE["rose"], family=FONT_FAMILY),
            bgcolor="#FFF1F2",
            bordercolor="#FECDD3",
            borderwidth=1,
            borderpad=3,
        )

    # Legend gọn nằm ngay dưới tiêu đề (trên đỉnh lưới đồ thị), không chạm trục hoành
    for label, clr in [
        ("Miền bác bỏ Wα", PALETTE["rose"]),
        ("Đuôi p-value (ngoài Wα)", PALETTE["rose_light"]),
        ("Vùng chưa bác bỏ", PALETTE["bar_neutral"]),
    ]:
        fig.add_trace(
            go.Bar(
                x=[None],
                y=[None],
                marker_color=clr,
                name=label,
                showlegend=True,
            )
        )

    _base_layout(
        fig,
        title=title,
        height=height,
        margin=dict(l=50, r=20, t=78, b=52),
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#475569"),
        ),
    )
    fig.update_xaxes(
        title_text=x_label,
        title_font=dict(size=12, color="#475569"),
        title_standoff=10,
        dtick=1 if n <= 16 else 2,
        gridcolor="#F1F5F9",
        zeroline=False,
    )
    fig.update_yaxes(
        title_text="P(K = j)",
        title_font=dict(size=12, color="#475569"),
        tickformat=".0%" if max_p >= 0.1 else ".1%",
        range=[0, max_p * 1.28],
        gridcolor="#EEF2F6",
        zeroline=False,
    )
    return fig


def plot_pvalue_comparison(
    sign_p: float,
    other_p: float,
    other_label: str,
    alpha: float = 0.05,
    height: int = 175,
) -> go.Figure:
    """Thanh so sánh trực quan p-value giữa Sign Test và phương pháp đối chứng quanh mốc α."""
    labels = [other_label, "Sign Test"]
    values = [other_p, sign_p]
    bar_colors = [
        PALETTE["secondary"] if other_p <= alpha else "#94A3B8",
        PALETTE["primary"] if sign_p <= alpha else "#94A3B8",
    ]
    text_labels = [
        f"p = {other_p:.5f} · {'Bác bỏ' if other_p <= alpha else 'Chưa bác bỏ'}",
        f"p = {sign_p:.5f} · {'Bác bỏ' if sign_p <= alpha else 'Chưa bác bỏ'}",
    ]

    max_x = max(0.16, max(values) * 1.85, alpha * 2.8)

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=bar_colors, line=dict(width=0)),
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11.5, color=PALETTE["ink"], family=FONT_FAMILY),
            hovertemplate="%{y}: p-value = %{x:.5f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=alpha,
        line_width=2,
        line_dash="dash",
        line_color=PALETTE["rose"],
    )
    fig.add_annotation(
        x=alpha,
        y=1.06,
        yref="paper",
        yanchor="bottom",
        text=f"α = {alpha:g}",
        showarrow=False,
        font=dict(size=11, color=PALETTE["rose"], family=FONT_FAMILY),
    )

    _base_layout(fig, title="", height=height, margin=dict(l=12, r=24, t=36, b=28))
    fig.update_xaxes(
        range=[0, max_x],
        gridcolor="#EEF2F6",
        zeroline=True,
        zerolinecolor="#CBD5E1",
        automargin=True,
    )
    fig.update_yaxes(showgrid=False, automargin=True)
    return fig


def plot_battery_diverging(diffs: List[float], height: int = 240) -> go.Figure:
    """Biểu đồ cột phân kỳ cho 12 smartphone bài AI tiết kiệm pin."""
    labels = [f"Máy {i + 1:02d}" for i in range(len(diffs))]
    colors = [PALETTE["primary"] if d > 0 else PALETTE["rose"] for d in diffs]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=diffs,
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{d:+.0f}" for d in diffs],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10.5, color=PALETTE["ink_secondary"]),
            hovertemplate="<b>%{x}</b><br>Chênh lệch pin: %{y:+.0f} phút<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_width=1.4, line_color="#64748B")
    _base_layout(
        fig,
        title="Độ lớn chênh lệch pin từng máy (phút) — Sign Test chỉ giữ dấu (+/−)",
        height=height,
        margin=dict(l=46, r=16, t=42, b=36),
    )
    min_d, max_d = min(diffs), max(diffs)
    fig.update_yaxes(range=[min(min_d * 1.4, -38), max(max_d * 1.3, 45)], gridcolor="#EEF2F6", automargin=True)
    fig.update_xaxes(showgrid=False, automargin=True)
    return fig


def _ols_line(xs: List[float], ys: List[float]) -> Tuple[List[float], List[float]]:
    """Tính đường hồi quy tuyến tính OLS (a + b*x) bằng Python thuần để vẽ minh họa."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return [min(xs), max(xs)], [my, my]
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    x0, x1 = min(xs), max(xs)
    return [x0, x1], [intercept + slope * x0, intercept + slope * x1]


def plot_spearman_dual_space(
    res: SpearmanResult,
    x_label: str = "Biến X",
    y_label: str = "Biến Y",
    highlight_idx: Optional[int] = None,
    height: int = 400,
) -> Tuple[go.Figure, go.Figure]:
    """
    Tạo cặp biểu đồ đặt song song (legend đặt trên đỉnh, không chạm trục X):
      - fig_raw : Không gian giá trị gốc (X, Y) + đường tuyến tính Pearson
      - fig_rank: Không gian thứ hạng (R(x), R(y)) + đường xu hướng Spearman
    """
    n = res.n
    tie_x_vals = {v for v, _, _ in res.ties_x}
    tie_y_vals = {v for v, _, _ in res.ties_y}

    # --- 1. KHÔNG GIAN GỐC (X, Y) ---
    raw_colors = []
    raw_sizes = []
    raw_hover = []
    for i in range(n):
        is_hl = highlight_idx is not None and i == highlight_idx
        raw_colors.append(PALETTE["rose"] if is_hl else PALETTE["secondary"])
        raw_sizes.append(14 if is_hl else (9 if n <= 25 else 7.5))
        tag = " ★ Ngoại lai" if is_hl else ""
        raw_hover.append(
            f"<b>Quan sát #{i + 1}{tag}</b><br>"
            f"{x_label}: {res.x[i]:g}<br>"
            f"{y_label}: {res.y[i]:g}<br>"
            f"Hạng: R(x) = {res.ranks_x[i]:g}, R(y) = {res.ranks_y[i]:g}"
        )

    fig_raw = go.Figure()
    lx, ly = _ols_line(res.x, res.y)
    fig_raw.add_trace(
        go.Scatter(
            x=lx,
            y=ly,
            mode="lines",
            name=f"Đường Pearson (r = {res.pearson_r:+.3f})",
            line=dict(color=PALETTE["secondary"], width=2.2, dash="dash"),
            hoverinfo="skip",
        )
    )
    fig_raw.add_trace(
        go.Scatter(
            x=res.x,
            y=res.y,
            mode="markers",
            name="Dữ liệu gốc",
            marker=dict(
                color=raw_colors,
                size=raw_sizes,
                opacity=0.88,
                line=dict(color="#FFFFFF", width=1.2),
            ),
            customdata=raw_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )
    if highlight_idx is not None and 0 <= highlight_idx < n:
        fig_raw.add_annotation(
            x=res.x[highlight_idx],
            y=res.y[highlight_idx],
            text=f"<b>SV #{highlight_idx + 1}</b> ({res.x[highlight_idx]:g}h; {res.y[highlight_idx]:g}đ)",
            showarrow=True,
            arrowhead=2,
            arrowcolor=PALETTE["rose"],
            ax=-52,
            ay=-30,
            font=dict(size=11, color=PALETTE["rose"], family=FONT_FAMILY),
            bgcolor="#FFF1F2",
            bordercolor="#FECDD3",
            borderwidth=1,
            borderpad=3,
        )

    _base_layout(
        fig_raw,
        title=f"Không gian giá trị gốc · Pearson r = {res.pearson_r:+.3f} (p = {res.pearson_p_value:.4f})",
        height=height,
        margin=dict(l=52, r=20, t=76, b=50),
    )
    fig_raw.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#475569"),
        ),
    )
    fig_raw.update_xaxes(title_text=x_label, title_standoff=10, gridcolor="#EEF2F6", zeroline=False)
    fig_raw.update_yaxes(title_text=y_label, gridcolor="#EEF2F6", zeroline=False)

    # --- 2. KHÔNG GIAN THỨ HẠNG (R(x), R(y)) ---
    rank_colors = []
    rank_sizes = []
    rank_hover = []
    for i in range(n):
        is_hl = highlight_idx is not None and i == highlight_idx
        is_tie = (res.x[i] in tie_x_vals) or (res.y[i] in tie_y_vals)
        if is_hl:
            rank_colors.append(PALETTE["rose"])
            rank_sizes.append(14)
        elif is_tie and n <= 25:
            rank_colors.append("#D97706")
            rank_sizes.append(10.5)
        else:
            rank_colors.append(PALETTE["primary"])
            rank_sizes.append(9 if n <= 25 else 7.5)
        extra = " ★ Ngoại lai" if is_hl else (" · Có đồng hạng" if is_tie else "")
        rank_hover.append(
            f"<b>Quan sát #{i + 1}{extra}</b><br>"
            f"R(x) = {res.ranks_x[i]:g}  (gốc: {res.x[i]:g})<br>"
            f"R(y) = {res.ranks_y[i]:g}  (gốc: {res.y[i]:g})<br>"
            f"dᵢ = {res.diffs[i]:+g}, dᵢ² = {res.diffs[i] ** 2:g}"
        )

    fig_rank = go.Figure()
    rlx, rly = _ols_line(res.ranks_x, res.ranks_y)
    fig_rank.add_trace(
        go.Scatter(
            x=rlx,
            y=rly,
            mode="lines",
            name=f"Xu hướng hạng (rₛ = {res.rs_exact:+.3f})",
            line=dict(color=PALETTE["primary"], width=2.4),
            hoverinfo="skip",
        )
    )
    fig_rank.add_trace(
        go.Scatter(
            x=res.ranks_x,
            y=res.ranks_y,
            mode="markers",
            name="Điểm thứ hạng" + (" (vàng = đồng hạng)" if res.has_ties and n <= 25 else ""),
            marker=dict(
                color=rank_colors,
                size=rank_sizes,
                opacity=0.9,
                line=dict(color="#FFFFFF", width=1.2),
            ),
            customdata=rank_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )
    if highlight_idx is not None and 0 <= highlight_idx < n:
        fig_rank.add_annotation(
            x=res.ranks_x[highlight_idx],
            y=res.ranks_y[highlight_idx],
            text=f"<b>Chỉ là hạng {res.ranks_x[highlight_idx]:g}</b>",
            showarrow=True,
            arrowhead=2,
            arrowcolor=PALETTE["rose"],
            ax=-48,
            ay=28,
            font=dict(size=11, color=PALETTE["rose"], family=FONT_FAMILY),
            bgcolor="#FFF1F2",
            bordercolor="#FECDD3",
            borderwidth=1,
            borderpad=3,
        )

    _base_layout(
        fig_rank,
        title=f"Không gian thứ hạng · Spearman rₛ = {res.rs_exact:+.4f} ({res.strength_label})",
        height=height,
        margin=dict(l=52, r=20, t=76, b=50),
    )
    fig_rank.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#475569"),
        ),
    )
    fig_rank.update_xaxes(
        title_text="Hạng R(x)",
        title_standoff=10,
        range=[0.3, n + 0.7],
        gridcolor="#EEF2F6",
        zeroline=False,
    )
    fig_rank.update_yaxes(
        title_text="Hạng R(y)",
        range=[0.3, n + 0.7],
        gridcolor="#EEF2F6",
        zeroline=False,
    )

    return fig_raw, fig_rank


def plot_spearman_z_curve(res: SpearmanResult, height: int = 250) -> go.Figure:
    """Biểu đồ phân phối chuẩn tắc N(0, 1) cho nhánh mẫu lớn Spearman (n >= 30)."""
    z_obs = res.z_stat or 0.0
    z_crit = res.critical_value or 1.96
    bound = max(3.6, abs(z_obs) + 0.8)
    xs = [-bound + i * (2 * bound / 240.0) for i in range(241)]
    ys = [(1.0 / math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * x * x) for x in xs]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line=dict(color="#475569", width=2),
            fill="tozeroy",
            fillcolor="rgba(203, 213, 225, 0.35)",
            name="N(0, 1) dưới H₀",
            hoverinfo="skip",
        )
    )
    for tail_xs, tail_ys, label in [
        ([x for x in xs if x <= -z_crit], [y for x, y in zip(xs, ys) if x <= -z_crit], f"Miền bác bỏ |z| > {z_crit:g}"),
        ([x for x in xs if x >= z_crit], [y for x, y in zip(xs, ys) if x >= z_crit], None),
    ]:
        fig.add_trace(
            go.Scatter(
                x=tail_xs,
                y=tail_ys,
                mode="lines",
                line=dict(width=0),
                fill="tozeroy",
                fillcolor="rgba(225, 29, 72, 0.32)",
                name=label or "",
                showlegend=label is not None,
                hoverinfo="skip",
            )
        )

    fig.add_vline(x=z_obs, line_width=2.3, line_color=PALETTE["primary"])
    fig.add_annotation(
        x=z_obs,
        y=0.33,
        text=f"<b>z = {z_obs:+.3f}</b>",
        showarrow=False,
        font=dict(size=11.5, color=PALETTE["primary"], family=FONT_FAMILY),
        bgcolor="#F0FDFA",
        bordercolor="#99F6E4",
        borderwidth=1,
        borderpad=4,
    )

    _base_layout(
        fig,
        title=f"Kiểm định mẫu lớn (n = {res.n} ≥ 30): z = rₛ√(n − 1) = {z_obs:.3f} vs ±{z_crit:g} (p = {res.p_value_z:.4f})",
        height=height,
        margin=dict(l=40, r=20, t=74, b=46),
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#475569"),
        ),
    )
    fig.update_xaxes(title_text="z", title_standoff=8, gridcolor="#EEF2F6")
    fig.update_yaxes(showticklabels=False, showgrid=False)
    return fig
