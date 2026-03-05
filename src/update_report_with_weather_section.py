"""
Append weather investigation findings to the report document.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.shared import Inches


def fmt_pm(mean: float, std: float) -> str:
    return f"{mean:+.1f} ± {std:.1f}"


def fmt_pct(value: float) -> str:
    return f"{value:+.1f}%"


def add_heading_safe(doc: Document, text: str, level: int) -> None:
    preferred = f"Heading{level}"
    style_names = {s.name for s in doc.styles}
    if preferred in style_names:
        doc.add_paragraph(text, style=preferred)
    else:
        # Fallback without relying on default style names that may be absent.
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.bold = True


def update_report(root: Path) -> Path:
    report_path = root / "report" / "ORIE5570_Boiler_RL_Report.docx"
    baseline_path = root / "results" / "results_baseline_no_weather.json"
    weather_path = root / "results" / "results_weather_features.json"
    investigation_path = root / "results" / "weather_investigation.json"
    figure_path = root / "results" / "weather_investigation_backtest.png"

    baseline = json.loads(baseline_path.read_text())
    weather = json.loads(weather_path.read_text())
    investigation = json.loads(investigation_path.read_text())
    audit = investigation["results_audit_agent"]

    doc = Document(report_path)
    if any("8. Weather Feature Investigation" in p.text for p in doc.paragraphs):
        return report_path

    doc.add_page_break()
    add_heading_safe(doc, "8. Weather Feature Investigation", level=1)
    doc.add_paragraph(
        "This addendum evaluates whether adding internet-sourced hourly weather features "
        "improves policy learning for boiler complaint response."
    )

    add_heading_safe(doc, "8.1 Data Enrichment and Feature Design", level=2)
    doc.add_paragraph(
        "We sourced hourly NYC weather from Open-Meteo Archive API for January 1, 2020 "
        "through March 3, 2026. We added three weather features to the environment state: "
        "(1) current hourly temperature (C), (2) next-24h mean temperature proxy, and "
        "(3) next-48h mean temperature proxy."
    )
    doc.add_paragraph(
        "The 24h and 48h variables are short-horizon forecast proxies computed from realized "
        "future temperatures (an optimistic upper bound for operational forecast quality)."
    )

    add_heading_safe(doc, "8.2 Verification Agents", level=2)
    doc.add_paragraph(
        f"Weather Data Agent: coverage_ok={investigation['weather_data_agent']['coverage_ok']}, "
        f"weather_rows={investigation['weather_data_agent']['weather_rows']}, "
        f"missing temperature values in complaint range="
        f"{investigation['weather_data_agent']['missing_temp_values_in_range']}."
    )
    doc.add_paragraph(
        f"Environment Feature Agent: observation dimension="
        f"{investigation['env_feature_agent']['obs_dim']}, weather NaN count="
        f"{investigation['env_feature_agent']['weather_nan_count']}."
    )
    doc.add_paragraph(
        f"Results Audit Agent: weather_helped_dqn={audit['weather_helped_dqn']}, "
        f"weather_helped_td={audit['weather_helped_td']}."
    )

    add_heading_safe(doc, "8.3 Baseline vs Weather Results", level=2)
    table = doc.add_table(rows=1, cols=5)
    for i, header in enumerate(
        ["Method", "Baseline Backtest", "Weather Backtest", "Delta", "Weather vs Random"]
    ):
        table.rows[0].cells[i].text = header

    rows = [
        (
            "Random",
            baseline["random"]["backtest_mean"],
            baseline["random"]["backtest_std"],
            weather["random"]["backtest_mean"],
            weather["random"]["backtest_std"],
            None,
        ),
        (
            "TD Q-Learning",
            baseline["td"]["backtest_mean"],
            baseline["td"]["backtest_std"],
            weather["td"]["backtest_mean"],
            weather["td"]["backtest_std"],
            weather["summary"]["td_improvement_pct"],
        ),
        (
            "DQN (Priority Replay)",
            baseline["dqn"]["backtest_mean"],
            baseline["dqn"]["backtest_std"],
            weather["dqn"]["backtest_mean"],
            weather["dqn"]["backtest_std"],
            weather["summary"]["dqn_improvement_pct"],
        ),
    ]

    for name, bmean, bstd, wmean, wstd, wvs in rows:
        r = table.add_row().cells
        r[0].text = name
        r[1].text = fmt_pm(bmean, bstd)
        r[2].text = fmt_pm(wmean, wstd)
        r[3].text = f"{(wmean - bmean):+.1f}"
        r[4].text = "—" if wvs is None else fmt_pct(wvs)

    if figure_path.exists():
        doc.add_paragraph("Figure 4: Backtest comparison for baseline vs weather features")
        doc.add_picture(str(figure_path), width=Inches(6.2))

    add_heading_safe(doc, "8.4 Analysis: Does Weather Really Help?", level=2)
    doc.add_paragraph(
        f"DQN improved strongly with weather features in this experiment: backtest reward "
        f"changed from {baseline['dqn']['backtest_mean']:+.1f} to "
        f"{weather['dqn']['backtest_mean']:+.1f} "
        f"(delta {weather['dqn']['backtest_mean'] - baseline['dqn']['backtest_mean']:+.1f}). "
        f"In the weather run, DQN achieved "
        f"{weather['summary']['dqn_improvement_pct']:+.1f}% vs random."
    )
    doc.add_paragraph(
        f"Tabular TD did not improve with weather in this setup: backtest reward changed from "
        f"{baseline['td']['backtest_mean']:+.1f} to {weather['td']['backtest_mean']:+.1f} "
        f"(delta {weather['td']['backtest_mean'] - baseline['td']['backtest_mean']:+.1f}). "
        f"Adding weather bins increases state cardinality and likely worsens sparsity for tabular value estimation."
    )

    add_heading_safe(doc, "8.5 Recommendations", level=2)
    doc.add_paragraph(
        "1) Use weather-enriched state for DQN-style function approximation, especially for winter prioritization."
    )
    doc.add_paragraph(
        "2) Do not rely on direct weather-bin expansion for tabular TD without stronger aggregation or linear approximation."
    )
    doc.add_paragraph(
        "3) Treat forecast-proxy gains as an upper bound; next iteration should use realistic operational forecasts and evaluate sensitivity to forecast errors."
    )
    doc.add_paragraph("4) Run multi-seed experiments to validate robustness of weather gains.")

    doc.save(report_path)
    return report_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = update_report(root)
    print(f"Updated report: {out}")
