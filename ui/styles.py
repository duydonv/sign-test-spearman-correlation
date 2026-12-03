from typing import List, Tuple
import streamlit as st

PALETTE = {
    "bg": "#F6F8FB",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
    "ink": "#0F172A",
    "ink_secondary": "#334155",
    "muted": "#64748B",
    "primary": "#0F766E",       # Calm deep teal
    "primary_soft": "#F0FDFA",
    "primary_border": "#99F6E4",
    "secondary": "#2563EB",     # Muted cobalt (Pearson / t-test)
    "secondary_soft": "#EFF6FF",
    "rose": "#E11D48",          # Rejection region W_alpha
    "rose_soft": "#FFF1F2",
    "rose_light": "#FDA4AF",    # p-value tail outside W_alpha
    "emerald": "#047857",       # Verified / Reject H0 badge
    "emerald_soft": "#ECFDF5",
    "emerald_border": "#A7F3D0",
    "amber": "#B45309",         # Fail to reject / Ties highlight
    "amber_soft": "#FFFBEB",
    "amber_border": "#FDE68A",
    "bar_neutral": "#CBD5E1",
}


def inject_custom_css() -> None:
    """Tiêm CSS tùy biến giúp Streamlit có diện mạo sản phẩm chuyên nghiệp, thoáng và gọn."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #0F172A;
        }

        /* Nền trang nhẹ nhàng + tận dụng không gian máy chiếu 16:9 */
        .stApp {
            background-color: #F6F8FB;
        }
        .block-container {
            padding-top: 1.25rem !important;
            padding-bottom: 2rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
            max-width: 1460px !important;
        }

        /* Ẩn hoàn toàn thanh header/toolbar mặc định của Streamlit để không che tiêu đề */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"],
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"],
        div[data-testid="stStatusWidget"] {
            display: none !important;
            height: 0 !important;
        }

        /* Header Hero Card */
        .hero-bar {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F766E;
            border-radius: 14px;
            padding: 15px 22px;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.035);
            margin-bottom: 14px;
        }
        .hero-title {
            font-size: 1.42rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.25;
        }
        .hero-sub {
            font-size: 0.88rem;
            color: #64748B;
            margin: 4px 0 0 0;
        }

        /* Badges / Pills */
        .pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.3;
            white-space: nowrap;
        }
        .pill-teal {
            background: #F0FDFA;
            color: #0F766E;
            border: 1px solid #99F6E4;
        }
        .pill-slate {
            background: #F1F5F9;
            color: #334155;
            border: 1px solid #CBD5E1;
        }
        .pill-emerald {
            background: #ECFDF5;
            color: #047857;
            border: 1px solid #A7F3D0;
        }
        .pill-amber {
            background: #FFFBEB;
            color: #B45309;
            border: 1px solid #FDE68A;
        }
        .pill-rose {
            background: #FFF1F2;
            color: #BE123C;
            border: 1px solid #FECDD3;
        }
        .pill-blue {
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
        }

        /* Styled Navigation Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: #FFFFFF;
            padding: 6px 8px;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.025);
            margin-bottom: 14px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 40px;
            border-radius: 8px;
            padding: 0 18px;
            font-weight: 600;
            font-size: 0.9rem;
            color: #475569;
            background: transparent;
            border: none;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background: #F1F5F9;
            color: #0F172A;
        }
        .stTabs [aria-selected="true"] {
            background: #F0FDFA !important;
            color: #0F766E !important;
            border: 1px solid #CCFBF1 !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }
        .stTabs [data-baseweb="tab-border"] {
            display: none;
        }

        /* KPI Cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
            height: 100%;
        }
        .kpi-card.accent-teal { border-top: 3px solid #0F766E; }
        .kpi-card.accent-blue { border-top: 3px solid #2563EB; }
        .kpi-card.accent-rose { border-top: 3px solid #E11D48; }
        .kpi-card.accent-amber { border-top: 3px solid #D97706; }
        .kpi-card.accent-slate { border-top: 3px solid #64748B; }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            margin-bottom: 5px;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #475569;
            line-height: 1.35;
        }

        /* Surface Panel Card (wraps Streamlit widgets cleanly) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
            padding: 14px 16px !important;
            box-shadow: 0 1px 6px rgba(15, 23, 42, 0.03);
        }

        /* Section Header inside tab */
        .sec-head {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            margin: 4px 0 10px 0;
        }
        .sec-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }
        .sec-caption {
            font-size: 0.82rem;
            color: #64748B;
        }

        /* Takeaway Callout Banner */
        .callout {
            border-radius: 12px;
            padding: 13px 18px;
            margin-top: 10px;
            font-size: 0.9rem;
            line-height: 1.5;
            display: flex;
            gap: 12px;
            align-items: flex-start;
        }
        .callout-teal {
            background: #F0FDFA;
            border: 1px solid #99F6E4;
            color: #134E4A;
        }
        .callout-amber {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            color: #78350F;
        }
        .callout-blue {
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            color: #1E3A8A;
        }
        .callout-icon {
            font-size: 1.15rem;
            line-height: 1.35;
        }

        /* Clean Custom HTML Comparison Table */
        .clean-table {
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            font-size: 0.86rem;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            overflow: hidden;
        }
        .clean-table thead th {
            background: #F8FAFC;
            color: #475569;
            font-weight: 600;
            font-size: 0.77rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            text-align: left;
            padding: 10px 14px;
            border-bottom: 1px solid #E2E8F0;
        }
        .clean-table tbody td {
            padding: 10px 14px;
            border-bottom: 1px solid #F1F5F9;
            color: #1E293B;
            vertical-align: middle;
            font-variant-numeric: tabular-nums;
        }
        .clean-table tbody tr:last-child td {
            border-bottom: none;
        }
        .clean-table tbody tr:hover td {
            background: #FAFBFD;
        }
        .mono {
            font-family: 'JetBrains Mono', 'Consolas', monospace;
            font-size: 0.83rem;
        }

        /* Tighten radio & button aesthetics */
        .stButton > button {
            border-radius: 8px !important;
            border: 1px solid #CBD5E1 !important;
            font-weight: 500 !important;
            font-size: 0.84rem !important;
            padding: 0.35rem 0.75rem !important;
            background: #FFFFFF !important;
            color: #1E293B !important;
            transition: all 0.15s ease;
        }
        .stButton > button:hover {
            border-color: #0F766E !important;
            color: #0F766E !important;
            background: #F0FDFA !important;
        }
        div[data-testid="stRadio"] > div {
            gap: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_badge(text: str, variant: str = "slate") -> str:
    """Trả về HTML pill badge gọn gàng."""
    return f'<span class="pill pill-{variant}">{text}</span>'


def render_hero_header() -> None:
    """Thanh tiêu đề gọn, thanh lịch đặt đầu ứng dụng."""
    st.markdown(
        """
        <div class="hero-bar">
            <div class="hero-title">Sign Test &amp; Spearman’s Rank Correlation</div>
            <div class="hero-sub">
                Thống kê Ứng dụng · Nhóm 5
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    sub: str = "",
    accent: str = "teal",
) -> None:
    """Render 1 thẻ KPI tinh gọn có thanh nhấn màu mảnh phía trên."""
    st.markdown(
        f"""
        <div class="kpi-card accent-{accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, caption: str = "") -> None:
    st.markdown(
        f"""
        <div class="sec-head">
            <div class="sec-title">{title}</div>
            <div class="sec-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_callout(text: str, variant: str = "teal", icon: str = "💡") -> None:
    st.markdown(
        f"""
        <div class="callout callout-{variant}">
            <div class="callout-icon">{icon}</div>
            <div>{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_comparison_table(headers: List[str], rows: List[Tuple[str, ...]]) -> None:
    """Render bảng HTML gọn sạch (hỗ trợ gắn sẵn badge HTML bên trong ô)."""
    th_html = "".join(f"<th>{h}</th>" for h in headers)
    body_rows = []
    for row in rows:
        tds = "".join(f"<td>{cell}</td>" for cell in row)
        body_rows.append(f"<tr>{tds}</tr>")
    st.markdown(
        f"""
        <table class="clean-table">
            <thead><tr>{th_html}</tr></thead>
            <tbody>{"".join(body_rows)}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )
