"""UI components, design tokens, and Plotly chart builders."""

from .styles import (
    PALETTE,
    inject_custom_css,
    render_hero_header,
    render_kpi_card,
    render_badge,
    render_callout,
    render_section_header,
    render_comparison_table,
)
from .charts import (
    plot_binomial_distribution,
    plot_pvalue_comparison,
    plot_battery_diverging,
    plot_spearman_dual_space,
    plot_spearman_z_curve,
)

__all__ = [
    "PALETTE",
    "inject_custom_css",
    "render_hero_header",
    "render_kpi_card",
    "render_badge",
    "render_callout",
    "render_section_header",
    "render_comparison_table",
    "plot_binomial_distribution",
    "plot_pvalue_comparison",
    "plot_battery_diverging",
    "plot_spearman_dual_space",
    "plot_spearman_z_curve",
]
