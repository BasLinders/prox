"""The Business Insights tab."""
import os

import streamlit as st

from prox import format_business_report


def render(results: dict) -> None:
    with st.expander("Terminology used in this tab"):
        st.markdown(
            """
- **Repeat Rate**: the share of buyers who purchased more than once.
- **Median Days Between**: the median time between a buyer's consecutive
  purchases - the typical gap before someone comes back.
- **Value Multiplier**: average revenue from repeat buyers divided by
  average revenue from one-time buyers - how much more a returning
  customer tends to be worth.
- **Average Order Value**: mean revenue per order, from a detected price /
  revenue column.
- **Cart Abandonment Rate**: the share of sessions that added an item to
  cart but never went on to purchase.
            """
        )
    biz = results.get("repeat_purchase_analysis")
    if biz:
        metrics = biz.get("metrics", {})
        rev = metrics.get("revenue_stats", {})
        cart = metrics.get("cart_abandonment")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Buyers", f"{metrics.get('total_buyers', 0):,}")
        c2.metric("Repeat Rate", f"{metrics.get('repeat_rate', 0):.1f}%")
        c3.metric("Median Days Between", f"{metrics.get('median_days_between', 0):.1f}")
        c4.metric(
            "Value Multiplier",
            f"{rev.get('multiplier', 0):.1f}x" if rev else "N/A",
            help="Average revenue: repeat buyers vs. one-time buyers."
        )

        c5, c6 = st.columns(2)
        c5.metric("Average Order Value", f"{metrics.get('average_order_value', 0):,.2f}")
        c6.metric(
            "Cart Abandonment Rate",
            f"{cart['abandonment_rate']:.1f}%" if cart else "N/A",
            help="Share of add-to-cart sessions that didn't go on to purchase."
        )

        charts = {k: v for k, v in biz.get("charts", {}).items() if v and os.path.exists(v)}
        if charts:
            chart_items = list(charts.items())
            for i in range(0, len(chart_items), 3):
                row = chart_items[i:i + 3]
                for col, (name, path) in zip(st.columns(len(row)), row):
                    with col:
                        st.image(path, caption=name.replace("_", " ").title(), width='stretch')

        with st.expander("Full Report"):
            st.text(format_business_report(biz))
    else:
        st.info(
            "No business insight data. "
            "Ensure the log contains purchase activity labels or a revenue column."
        )
