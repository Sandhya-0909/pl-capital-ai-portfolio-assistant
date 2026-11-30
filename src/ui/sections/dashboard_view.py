"""Premium, responsive portfolio analytics dashboard presentation."""

from __future__ import annotations

import sqlite3

import altair as alt
import pandas as pd
import streamlit as st

from src.agent.llm_client import GeminiClient
from src.analytics.exposure import sector_exposure_for_portfolio
from src.config import ConfigError
from src.formatting import money
from src.ui import data_access, theme
from src.ui.insight_service import InsightResult, select_insights
from src.ui.sections.dashboard import _percent_weights

_COMPARE_METRICS = {
    "Stated AUM": ("stated_aum", "USD"),
    "Holdings market value": ("holdings_market_value", "USD"),
    "Holdings count": ("n_holdings", "holdings"),
    "Latest 1M return": ("total_return_1m", "%"),
    "Latest NAV": ("latest_nav", "NAV"),
    "Latest beta": ("beta", "beta"),
}


def _pct(value: float | None) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.2f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:,.{digits}f}"


def _filter_holdings(
    holdings: pd.DataFrame,
    sector: str | None = None,
    asset_type: str | None = None,
) -> pd.DataFrame:
    """Filter the displayed holdings by selected allocation chart segments."""
    filtered = holdings
    if sector:
        aliases = {"Unknown": "—", "—": "Unknown"}
        matches = {sector, aliases.get(sector, sector)}
        filtered = filtered[filtered["Sector"].isin(matches)]
    if asset_type:
        filtered = filtered[filtered["AssetType"] == asset_type]
    return filtered.copy()


def _chart_selection(event, selection_name: str, field: str) -> str | None:
    """Read one selected chart value across Streamlit selection-state shapes."""
    selection = getattr(event, "selection", {}) or {}
    values = selection.get(selection_name, []) if hasattr(selection, "get") else []
    if isinstance(values, dict):
        value = values.get(field)
        if isinstance(value, list):
            return str(value[0]) if value else None
        return str(value) if value is not None else None
    if isinstance(values, list) and values:
        first = values[0]
        if isinstance(first, dict) and first.get(field) is not None:
            return str(first[field])
        if isinstance(first, str):
            return first
    return None


def _csv_download(frame: pd.DataFrame, label: str, filename: str, key: str) -> None:
    st.download_button(
        label=label,
        data=_csv_payload(frame),
        file_name=filename,
        mime="text/csv",
        key=key,
        width="stretch",
        disabled=frame.empty,
    )


def _csv_payload(frame: pd.DataFrame) -> bytes:
    """Serialize visible database rows as a spreadsheet-friendly CSV payload."""
    return frame.to_csv(index=False).encode("utf-8-sig")


def _render_overview(conn: sqlite3.Connection) -> None:
    overview = data_access.portfolio_overview(conn)
    coverage = data_access.performance_risk_coverage(conn)
    dates = data_access.source_date_summary(conn)

    st.markdown("<p class='dashboard-kicker'>PORTFOLIO BOOK</p>", unsafe_allow_html=True)
    theme.section_title("Book overview", "A clear view of recorded assets and source-data coverage.")

    primary, secondary = st.columns([1.5, 1])
    with primary:
        with st.container(border=True):
            st.metric("Stated AUM", money(overview["total_aum"]))
            st.caption("Portfolio-level AUM as recorded in the source data; no valuation date is supplied.")
    with secondary:
        with st.container(border=True):
            st.metric("Portfolios", f"{overview['n_portfolios']}")
            st.caption(f"{overview['n_active']} active · {overview['n_passive']} passive")

    columns = st.columns(3)
    cards = [
        ("Holdings market value", money(overview["total_market_value"])),
        ("Performance coverage", f"{coverage['n_performance']} / {coverage['n_portfolios']}"),
        ("Securities", f"{overview['n_securities']} ({overview['n_stocks']} stocks · {overview['n_bonds']} bonds)"),
    ]
    for column, (label, value) in zip(columns, cards):
        with column:
            with st.container(border=True):
                st.metric(label, value)

    price_period = "unavailable"
    if dates["first_price_date"] and dates["last_price_date"]:
        price_period = f"{dates['first_price_date']} to {dates['last_price_date']}"
    st.caption(
        f"Historical security-price observations: {price_period}. "
        f"Latest recorded performance: {dates['last_performance_date'] or 'unavailable'}; "
        f"latest risk calculation: {dates['last_risk_date'] or 'unavailable'}. "
        "Current security prices and stated AUM do not have individual as-of timestamps in the source."
    )
    st.caption(
        "Holdings market value is quantity × current price for listed holdings. "
        "It is a different measure from stated AUM and should not be read as a reconciliation."
    )


def _render_comparison(conn: sqlite3.Connection, current_id: int) -> None:
    st.markdown("<p class='dashboard-kicker'>COMPARE</p>", unsafe_allow_html=True)
    theme.section_title(
        "Portfolio comparison",
        "Compare one verified measure at a time; missing history remains blank rather than estimated.",
    )
    book = data_access.portfolio_comparison(conn)
    labels = {
        int(row.portfolio_id): f"{row.portfolio_name} · {row.status}"
        for row in book.itertuples()
    }
    by_aum = book.sort_values("stated_aum", ascending=False, na_position="last")
    defaults = [current_id]
    defaults.extend(
        int(pid) for pid in by_aum["portfolio_id"].tolist()
        if int(pid) != current_id and len(defaults) < 3
    )
    chosen = st.multiselect(
        "Portfolios to compare",
        options=[int(pid) for pid in book["portfolio_id"]],
        default=defaults,
        format_func=lambda pid: labels.get(int(pid), str(pid)),
        key="dashboard_compare_portfolios",
    )
    metric_label = st.selectbox(
        "Comparison measure",
        options=list(_COMPARE_METRICS),
        key="dashboard_compare_metric",
    )
    metric, unit = _COMPARE_METRICS[metric_label]
    comparison = data_access.portfolio_comparison(conn, chosen)
    display_columns = ["portfolio_name", "status", metric]
    date_column = None
    if metric in {"latest_nav", "total_return_1m"}:
        display_columns.append("performance_date")
        date_column = "performance_date"
    elif metric == "beta":
        display_columns.append("risk_date")
        date_column = "risk_date"
    display = comparison[display_columns].rename(
        columns={
            "portfolio_name": "Portfolio",
            "status": "Status",
            metric: metric_label,
            **({date_column: "Data date"} if date_column else {}),
        }
    )

    if comparison.empty:
        st.info("Select at least one portfolio to compare.")
    else:
        chart_data = comparison[["portfolio_name", metric]].dropna().copy()
        if chart_data.empty:
            st.info(f"No portfolios in this selection have recorded {metric_label.lower()} data.")
        else:
            chart_data = chart_data.rename(
                columns={"portfolio_name": "Portfolio", metric: "Value"}
            )
            chart = (
                alt.Chart(chart_data)
                .mark_bar(cornerRadiusEnd=4, color=theme.NAVY)
                .encode(
                    x=alt.X("Value:Q", title=f"{metric_label} ({unit})"),
                    y=alt.Y("Portfolio:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("Portfolio:N"),
                        alt.Tooltip("Value:Q", format=",.2f"),
                    ],
                )
                .properties(height=max(150, min(360, len(chart_data) * 34)))
            )
            st.altair_chart(
                chart, use_container_width=True, key="portfolio_comparison_chart"
            )
        st.dataframe(display, width="stretch", hide_index=True)
        _csv_download(
            comparison,
            "Export comparison CSV",
            "portfolio_comparison.csv",
            "portfolio_comparison_csv",
        )
        if comparison[metric].isna().any():
            st.caption(
                "The table retains portfolios with unavailable values as blank; only recorded values appear in the chart."
            )


def _sector_chart(
    frame: pd.DataFrame, key: str, axis_title: str
) -> tuple[object, str | None]:
    selection = alt.selection_point(
        name="sector_click", fields=["Sector"], on="click", clear="dblclick"
    )
    chart = (
        alt.Chart(frame.reset_index())
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Exposure:Q", title=axis_title),
            y=alt.Y("Sector:N", sort="-x", title=None),
            color=alt.condition(selection, alt.value(theme.NAVY), alt.value("#53A6B8")),
            tooltip=[
                alt.Tooltip("Sector:N"),
                alt.Tooltip("Exposure:Q", format=".2f"),
            ],
        )
        .add_params(selection)
        .properties(height=max(180, min(340, len(frame) * 36)))
    )
    event = st.altair_chart(
        chart,
        use_container_width=True,
        key=key,
        on_select="rerun",
        selection_mode="sector_click",
    )
    return event, _chart_selection(event, "sector_click", "Sector")


def _asset_chart(
    allocation: pd.DataFrame, key: str
) -> tuple[object, str | None]:
    selection = alt.selection_point(
        name="asset_click", fields=["AssetType"], on="click", clear="dblclick"
    )
    chart = (
        alt.Chart(allocation)
        .mark_arc(innerRadius=66, outerRadius=112)
        .encode(
            theta=alt.Theta("MarketValue:Q", stack=True),
            color=alt.Color("AssetType:N", scale=alt.Scale(scheme="tealblues")),
            opacity=alt.condition(selection, alt.value(1), alt.value(0.72)),
            tooltip=[
                alt.Tooltip("AssetType:N"),
                alt.Tooltip("MarketValue:Q", format="$,.2f"),
            ],
        )
        .add_params(selection)
        .properties(height=260)
    )
    event = st.altair_chart(
        chart,
        use_container_width=True,
        key=key,
        on_select="rerun",
        selection_mode="asset_click",
    )
    return event, _chart_selection(event, "asset_click", "AssetType")


def _insight_facts(
    portfolio_name: str,
    exposure,
    method: str,
    top: pd.DataFrame,
    holdings_market_value: float,
    latest_perf: dict | None,
) -> list[dict[str, str]]:
    facts: list[dict[str, str]] = []
    if exposure.ok and exposure.has_equity and exposure.breakdown:
        largest = max(exposure.breakdown, key=lambda item: item.percentage)
        basis = (
            "normalized stated holding weights"
            if method == "current_weight"
            else "equity market value"
        )
        facts.append(
            {
                "id": "largest_sector",
                "text": (
                    f"{largest.sector_name} is the largest equity sector in "
                    f"{portfolio_name} at {largest.percentage:.2f}% using {basis}."
                ),
            }
        )
    if not top.empty and holdings_market_value > 0:
        concentration = float(top["MarketValue"].sum()) / holdings_market_value * 100
        facts.append(
            {
                "id": "top_five_concentration",
                "text": (
                    f"The top {len(top)} holdings in {portfolio_name} account for "
                    f"{concentration:.2f}% of listed holdings market value."
                ),
            }
        )
    if latest_perf:
        period_return = latest_perf.get("total_return_1m")
        drawdown = latest_perf.get("max_drawdown")
        if period_return is not None and not pd.isna(period_return):
            facts.append(
                {
                    "id": "latest_performance",
                    "text": (
                        f"{portfolio_name} has a recorded 1M return of "
                        f"{float(period_return):.2f}% as of {latest_perf['performance_date']}."
                    ),
                }
            )
        if drawdown is not None and not pd.isna(drawdown):
            facts.append(
                {
                    "id": "latest_drawdown",
                    "text": (
                        f"{portfolio_name} has a recorded maximum drawdown of "
                        f"{float(drawdown):.2f}% as of {latest_perf['performance_date']}."
                    ),
                }
            )
    return facts


def _render_insights(
    facts: list[dict[str, str]], portfolio_id: int
) -> None:
    with st.container(border=True):
        theme.section_title(
            "Portfolio insights",
            "Observations are restricted to values already returned from the database-backed calculations.",
        )
        mode = st.radio(
            "Insight source",
            options=["Deterministic", "Gemini-curated"],
            horizontal=True,
            key=f"dashboard_insight_mode_{portfolio_id}",
        )
        result = select_insights(facts)
        if mode == "Gemini-curated":
            if st.button(
                "Select verified observations with Gemini",
                key=f"dashboard_insight_generate_{portfolio_id}",
                width="stretch",
            ):
                try:
                    client = GeminiClient()
                except ConfigError:
                    result = InsightResult(
                        facts[:3],
                        "deterministic",
                        "Gemini is not configured; showing deterministic database insights.",
                    )
                else:
                    result = select_insights(facts, client)
                st.session_state[f"dashboard_insights_{portfolio_id}"] = result
            result = st.session_state.get(
                f"dashboard_insights_{portfolio_id}", result
            )
        if result.source == "gemini":
            st.caption("Gemini-curated · Gemini selected from verified database observations.")
        else:
            st.caption("Deterministic · observations are generated directly from database results.")
        if result.message:
            st.info(result.message)
        if not result.insights:
            st.info("No verified observations are available for this portfolio.")
        for fact in result.insights:
            st.markdown(f"- {fact['text']}")


def _render_performance_and_risk(
    history: pd.DataFrame,
    latest_perf: dict | None,
    risk: dict | None,
    coverage: dict[str, int],
    portfolio_id: int,
) -> None:
    performance_col, risk_col = st.columns([1.55, 1])
    with performance_col:
        with st.container(border=True):
            theme.section_title("Performance trend")
            if history.empty:
                st.info(
                    "No performance history is recorded for this portfolio. "
                    f"History is available for {coverage['n_performance']} of "
                    f"{coverage['n_portfolios']} portfolios."
                )
            else:
                chart = (
                    alt.Chart(history)
                    .mark_line(point=True, color=theme.NAVY)
                    .encode(
                        x=alt.X("performance_date:T", title="Recorded date"),
                        y=alt.Y("nav:Q", title="NAV"),
                        tooltip=[
                            alt.Tooltip("performance_date:T", title="Date"),
                            alt.Tooltip("nav:Q", format=",.2f", title="NAV"),
                        ],
                    )
                    .interactive()
                    .properties(height=285)
                )
                st.altair_chart(
                    chart,
                    use_container_width=True,
                    key=f"performance_trend_{portfolio_id}",
                )
                st.caption(
                    f"Recorded observations: {history['performance_date'].min()} to "
                    f"{history['performance_date'].max()}. NAV is shown as supplied; "
                    "the dataset does not provide benchmark return history."
                )
                if latest_perf:
                    metrics = st.columns(3)
                    for column, (label, value) in zip(
                        metrics,
                        [
                            ("1M return", _pct(latest_perf.get("total_return_1m"))),
                            ("1Y return", _pct(latest_perf.get("total_return_1y"))),
                            ("Max drawdown", _pct(latest_perf.get("max_drawdown"))),
                        ],
                    ):
                        column.metric(label, value)

    with risk_col:
        with st.container(border=True):
            theme.section_title("Risk snapshot")
            if risk is None:
                st.info(
                    "No risk snapshot is recorded for this portfolio. "
                    f"Risk history is available for {coverage['n_risk']} of "
                    f"{coverage['n_portfolios']} portfolios."
                )
            else:
                st.caption(f"Latest calculation: {risk['calculation_date']}")
                risk_metrics = [
                    ("VaR 95%", _pct(risk.get("var_95"))),
                    ("VaR 99%", _pct(risk.get("var_99"))),
                    ("CVaR 95%", _pct(risk.get("cvar_95"))),
                    ("Beta", _num(risk.get("beta"))),
                    ("S&P 500 correlation", _num(risk.get("correlation_sp500"))),
                    ("Tracking error", _num(risk.get("tracking_error"))),
                    ("Information ratio", _num(risk.get("information_ratio"))),
                    ("Sortino ratio", _num(risk.get("sortino_ratio"))),
                ]
                for start in range(0, len(risk_metrics), 2):
                    row = st.columns(2)
                    for column, (label, value) in zip(
                        row, risk_metrics[start : start + 2]
                    ):
                        column.metric(label, value)
                st.caption(
                    "Risk values are shown as recorded. The source does not specify "
                    "a VaR horizon, so values are not converted to dollar losses."
                )


def _render_portfolio(conn: sqlite3.Connection, portfolio_id: int) -> None:
    portfolio = data_access.get_portfolio(conn, portfolio_id)
    if portfolio is None:
        st.error("This portfolio is no longer available in the database.")
        return
    holdings = data_access.holdings_detail(conn, portfolio_id)
    history = data_access.performance_history(conn, portfolio_id)
    latest_perf = data_access.latest_performance(conn, portfolio_id)
    risk = data_access.latest_risk(conn, portfolio_id)
    coverage = data_access.performance_risk_coverage(conn)
    holdings_market_value = float(holdings["MarketValue"].sum()) if not holdings.empty else 0.0
    n_equity = int((holdings["AssetType"] == "Stock").sum()) if not holdings.empty else 0
    n_bonds = int((holdings["AssetType"] == "Bond").sum()) if not holdings.empty else 0

    st.markdown("<p class='dashboard-kicker'>SELECTED PORTFOLIO</p>", unsafe_allow_html=True)
    theme.section_title(
        portfolio["portfolio_name"],
        f"{portfolio['status']} · {portfolio['strategy_type']} strategy · "
        f"{portfolio['target_risk_level']} target risk · "
        f"Benchmark reference: {portfolio['benchmark_index'] or 'not supplied'}",
    )
    first_row = st.columns(2)
    for column, (label, value) in zip(
        first_row,
        [
            ("Stated AUM", money(portfolio["total_aum"])),
            ("Holdings market value", money(holdings_market_value)),
        ],
    ):
        with column:
            with st.container(border=True):
                column.metric(label, value)
    second_row = st.columns(3)
    metrics = [
        ("Holdings", str(len(holdings))),
        ("Equities / bonds", f"{n_equity} / {n_bonds}"),
        ("Latest NAV", _num(latest_perf.get("nav")) if latest_perf else "n/a"),
    ]
    for column, (label, value) in zip(second_row, metrics):
        column.metric(label, value)
    st.caption(
        "AUM has no source valuation date. Holdings market value uses the current_price "
        "field, which also has no as-of timestamp."
    )

    top = data_access.top_holdings(conn, portfolio_id, n=5)
    exposure = sector_exposure_for_portfolio(portfolio_id=portfolio_id, conn=conn)
    facts = _insight_facts(
        portfolio["portfolio_name"],
        exposure,
        exposure.method,
        top,
        holdings_market_value,
        latest_perf,
    )
    _render_insights(facts, portfolio_id)

    allocation = data_access.asset_allocation(conn, portfolio_id)
    if exposure.ok and exposure.has_equity and exposure.breakdown:
        sector_col, asset_col = st.columns([1.2, 1])
        with sector_col:
            with st.container(border=True):
                theme.section_title("Sector exposure · equity only")
                basis_labels = {
                    "current_weight": "Normalized stated holding weights",
                    "market_value": "Equity market-value basis",
                }
                bases = [basis_labels.get(exposure.method, "Recorded exposure")]
                sector_frames: dict[str, pd.DataFrame] = {}
                weighted = pd.DataFrame(
                    [(item.sector_name, item.percentage) for item in exposure.breakdown],
                    columns=["Sector", "Exposure"],
                )
                sector_frames[bases[0]] = weighted.set_index("Sector")
                if exposure.method == "current_weight":
                    market = data_access.sector_market_values(conn, portfolio_id)
                    if not market.empty:
                        total_market = float(market["MarketValue"].sum())
                        if total_market > 0:
                            market_frame = market.assign(
                                Exposure=(market["MarketValue"] / total_market * 100).round(2)
                            )[["Sector", "Exposure"]].set_index("Sector")
                            bases.append("Equity market-value basis")
                            sector_frames[bases[-1]] = market_frame
                basis = st.radio(
                    "Exposure basis",
                    options=bases,
                    horizontal=True,
                    key=f"sector_basis_{portfolio_id}",
                )
                epoch_key = f"dashboard_chart_epoch_{portfolio_id}"
                epoch = int(st.session_state.get(epoch_key, 0))
                sector_event, selected_sector = _sector_chart(
                    sector_frames[basis],
                    key=f"sector_chart_{portfolio_id}_{epoch}",
                    axis_title="Share of equity (%)",
                )
                st.caption(
                    "Bonds are excluded. Stated weights are normalized to 100%; "
                    "market-value basis uses quantity × current price."
                )
        with asset_col:
            with st.container(border=True):
                theme.section_title("Asset allocation")
                if allocation.empty:
                    selected_asset = None
                    st.info("No holdings are available for asset allocation.")
                else:
                    asset_event, selected_asset = _asset_chart(
                        allocation, key=f"asset_chart_{portfolio_id}_{epoch}"
                    )
                    st.caption("Market value by asset type; click a segment to filter holdings.")
    else:
        selected_sector = None
        selected_asset = None
        if not exposure.ok:
            st.warning(exposure.error or "Equity sector exposure could not be computed.")
        else:
            st.info(exposure.message or "No equity holdings are available for sector exposure.")
        if not allocation.empty:
            with st.container(border=True):
                theme.section_title("Asset allocation")
                asset_event, selected_asset = _asset_chart(
                    allocation,
                    key=f"asset_chart_{portfolio_id}_{int(st.session_state.get(f'dashboard_chart_epoch_{portfolio_id}', 0))}",
                )

    if st.button("Clear chart filters", key=f"clear_chart_filters_{portfolio_id}"):
        epoch_key = f"dashboard_chart_epoch_{portfolio_id}"
        st.session_state[epoch_key] = int(st.session_state.get(epoch_key, 0)) + 1
        st.rerun()

    st.markdown("<p class='dashboard-kicker'>PERFORMANCE & RISK</p>", unsafe_allow_html=True)
    _render_performance_and_risk(history, latest_perf, risk, coverage, portfolio_id)

    st.markdown("<p class='dashboard-kicker'>POSITIONS</p>", unsafe_allow_html=True)
    top_col, holding_col = st.columns([1, 1.3])
    with top_col:
        with st.container(border=True):
            theme.section_title("Top holdings")
            if top.empty:
                st.info("This portfolio has no holdings to rank.")
            else:
                ranked = _percent_weights(top)[
                    ["Symbol", "Company", "AssetType", "Weight %", "MarketValue"]
                ]
                st.dataframe(ranked, width="stretch", hide_index=True)
                concentration = (
                    float(top["MarketValue"].sum()) / holdings_market_value * 100
                    if holdings_market_value > 0
                    else None
                )
                if concentration is not None:
                    st.metric("Top-five market-value concentration", _pct(concentration))
                    st.caption("Ranked by market value (quantity × current price).")
    with holding_col:
        with st.container(border=True):
            theme.section_title("Holdings detail")
            filtered = _filter_holdings(holdings, selected_sector, selected_asset)
            active_filters = []
            if selected_sector:
                active_filters.append(f"sector: {selected_sector}")
            if selected_asset:
                active_filters.append(f"asset type: {selected_asset}")
            if active_filters:
                st.info(f"Chart filter active ({', '.join(active_filters)}).")
            elif not holdings.empty:
                st.caption("Click a sector or asset-allocation chart to filter this table; double-click to clear a chart selection.")
            if filtered.empty:
                st.info("No holdings match the selected chart filters.")
            else:
                st.dataframe(
                    _percent_weights(filtered),
                    width="stretch",
                    hide_index=True,
                )
            _csv_download(
                _percent_weights(filtered),
                "Export visible holdings CSV",
                f"{portfolio['portfolio_name'].lower().replace(' ', '_')}_holdings.csv",
                f"holdings_csv_{portfolio_id}",
            )

    with st.expander("Definitions and data notes"):
        st.markdown(
            "- **Stated AUM:** value recorded in the portfolio table; its valuation date is not supplied.\n"
            "- **Holdings market value:** quantity multiplied by the security's current-price field.\n"
            "- **Sector exposure:** equity-only allocation; bonds are excluded.\n"
            "- **VaR / CVaR:** risk percentages as stored; the calculation horizon is not included.\n"
            "- **Benchmark:** portfolio reference metadata only; benchmark return history is unavailable."
        )


def render(conn: sqlite3.Connection) -> None:
    """Render the redesigned Portfolio Analytics Dashboard."""
    theme.section_title(
        "Portfolio Analytics Dashboard",
        "A database-backed view of portfolio scale, allocation, performance, risk, and holdings.",
    )
    _render_overview(conn)

    portfolios = data_access.list_portfolio_rows(conn)
    labels = {
        int(row.portfolio_id): f"{row.portfolio_name} · {row.status}"
        for row in portfolios.itertuples()
    }
    selected = st.selectbox(
        "Portfolio detail",
        options=[int(pid) for pid in portfolios["portfolio_id"]],
        format_func=lambda pid: labels.get(int(pid), str(pid)),
        key="dashboard_selected_portfolio",
    )
    _render_comparison(conn, int(selected))
    _render_portfolio(conn, int(selected))
