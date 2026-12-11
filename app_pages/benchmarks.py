"""Page 3: Empirical Benchmarks, MCDA Selection & McNemar Statistical Tests."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.data_loader import (
    load_confused_pairs_df,
    load_mcda_summary,
    load_model_comparison,
    load_performance_metrics_df,
)

comp = load_model_comparison()
mcda = load_mcda_summary()
df_metrics = load_performance_metrics_df()
df_confused = load_confused_pairs_df()

ranked_summary = comp.get("ranked_summary", [])
mcda_ranked = mcda.get("all_candidates_ranked", [])

if ranked_summary:
    df_ranked = pd.DataFrame(ranked_summary)
    st.subheader(":material/leaderboard: Cross-protocol benchmark comparison (6 candidate models)")

    # Altair grouped bar chart across the 3 evaluation protocols
    melted = df_ranked.melt(
        id_vars=["Model Name"],
        value_vars=["Standard Acc (%)", "Signer-Indep Acc (%)", "Background-Indep Acc (%)"],
        var_name="Protocol",
        value_name="Accuracy (%)",
    )
    protocol_chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X("Model Name:N", sort=None, axis=alt.Axis(labelAngle=-18), title=None),
            y=alt.Y("Accuracy (%):Q", scale=alt.Scale(domain=[60, 100.5])),
            xOffset="Protocol:N",
            color=alt.Color(
                "Protocol:N",
                scale=alt.Scale(range=["#38BDF8", "#34D399", "#A78BFA"]),
            ),
            tooltip=["Model Name", "Protocol", "Accuracy (%)"],
        )
        .properties(height=340)
    )
    st.altair_chart(protocol_chart, width="stretch")

    with st.container(border=True):
        st.dataframe(
            df_ranked,
            width="stretch",
            hide_index=True,
            column_config={
                "Standard Acc (%)": st.column_config.ProgressColumn(min_value=60, max_value=100, format="%.2f%%"),
                "Signer-Indep Acc (%)": st.column_config.ProgressColumn(min_value=60, max_value=100, format="%.2f%%"),
                "Background-Indep Acc (%)": st.column_config.ProgressColumn(min_value=60, max_value=100, format="%.2f%%"),
                "Size (MB)": st.column_config.NumberColumn(format="%.2f MB"),
            },
        )

st.space("small")

col_left, col_right = st.columns([1.05, 1.0], gap="large")

with col_left:
    with st.container(border=True):
        st.subheader(":material/workspace_premium: Multi-Criteria Decision Analysis (MCDA)")
        if mcda_ranked:
            df_mcda = pd.DataFrame(mcda_ranked)
            mcda_chart = (
                alt.Chart(df_mcda)
                .mark_bar(cornerRadiusEnd=6)
                .encode(
                    x=alt.X("MCDA Composite Score:Q", scale=alt.Scale(domain=[70, 100])),
                    y=alt.Y("Model Name:N", sort="-x", title=None),
                    color=alt.condition(
                        alt.datum.Rank == "Rank 1",
                        alt.value("#38BDF8"),
                        alt.value("#6366F1"),
                    ),
                    tooltip=["Rank", "Model Name", "MCDA Composite Score", "Size (MB)", "Avg Generalization Gap (%)"],
                )
                .properties(height=250)
            )
            st.altair_chart(mcda_chart, width="stretch")
            st.caption("MCDA combines Standard Acc (25%), Signer F1 (25%), BG F1 (20%), Gap Minimization (15%), and Compactness (15%).")

with col_right:
    with st.container(border=True):
        st.subheader(":material/science: McNemar statistical hypothesis tests")
        mcnemar_std = comp.get("mcnemar_tests", {}).get("standard_split", {})
        if mcnemar_std:
            rows = []
            for pair, stats in mcnemar_std.items():
                rows.append({
                    "Comparison (Standard Split)": pair,
                    "Chi-Square": round(float(stats["statistic"]), 2),
                    "p-value": f"{stats['p_value']:.2e}" if stats["p_value"] < 0.001 else f"{stats['p_value']:.4f}",
                    "Significant (p < 0.05)": "Yes" if stats["significant_at_0_05"] else "No",
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.markdown(
            "Hybrid Late Fusion overwhelmingly outperforms the standalone 42-D Landmark DNN "
            "($\\chi^2 = 121.01, \\; p = 3.81 \\times 10^{-28}$) while matching peak CNN accuracy "
            "and unlocking joint anatomical explainability."
        )

st.space("small")

if not df_confused.empty:
    with st.container(border=True):
        st.subheader(":material/troubleshoot: Top confused sign pairs across protocols")
        proto_filter = st.segmented_control(
            "Filter protocol",
            ["All", "standard", "signer_independent", "background_independent"],
            default="All",
        )
        filtered_conf = df_confused if proto_filter in (None, "All") else df_confused[df_confused["Protocol"] == proto_filter]
        st.dataframe(filtered_conf.head(20), width="stretch", hide_index=True)

st.space("small")

with st.expander("View publication benchmark & radar charts", expanded=False):
    fig_cols = st.columns(2)
    p1 = Path("accuracy_of_the_six_models_under_the_three_evaluation_protocols.png")
    p2 = Path("generalisation_drop_relative_to_the_standard_split.png")
    p3 = Path("model_7_best_model_selection_output/radar_chart_model_comparison.png")
    p4 = Path("model_5_baseline_evaluation_output/accuracy_vs_efficiency_tradeoff.png")
    if p1.exists():
        fig_cols[0].image(str(p1), caption="Accuracy across 3 evaluation protocols", width="stretch")
    if p2.exists():
        fig_cols[1].image(str(p2), caption="Out-of-distribution generalization drop", width="stretch")
    if p3.exists():
        fig_cols[0].image(str(p3), caption="MCDA multi-criteria radar chart", width="stretch")
    if p4.exists():
        fig_cols[1].image(str(p4), caption="Accuracy vs efficiency Pareto frontier", width="stretch")
