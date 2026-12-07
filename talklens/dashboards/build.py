"""Plotly dashboards: participation, interruption patterns and label accuracy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from talklens.config import LABELS

# Reference palette (light mode): fixed categorical order, recessive grid, text inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID, AXIS, PAGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f9f9f9"
VERSION_NAMES = {"v1_zero_shot": "v1 zero-shot", "v2_defs_fewshot": "v2 definitions + few-shot"}
VERSION_COLORS = {"v1_zero_shot": SERIES[1], "v2_defs_fewshot": SERIES[0]}
CORPUS_COLORS = {"AMI": SERIES[0], "ICSI": SERIES[2]}
FONT = "Inter, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"


def _style(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 16, "color": INK}},
        font={"family": FONT, "size": 12, "color": INK2},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", height=height,
        margin={"l": 60, "r": 30, "t": 70, "b": 50},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 1, "xanchor": "right"},
        hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}},
        bargap=0.25, bargroupgap=0.08,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, title_font={"color": INK2})
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, title_font={"color": INK2})
    fig.update_traces(selector={"type": "bar"}, marker_line_color="#ffffff", marker_line_width=1)
    return fig


def _dropdown(buttons: list[dict]) -> dict:
    return {"buttons": buttons, "x": 1, "xanchor": "right", "y": 1.13, "yanchor": "bottom",
            "showactive": True, "bgcolor": "#ffffff", "bordercolor": AXIS, "font": {"color": INK}}


def _freq_line(fig: go.Figure, values, edges, name: str, color: str, hover: str) -> None:
    """Frequency polygon (percent of all values per bin); reads better than overlaid histograms."""
    counts, _ = np.histogram(values, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    pct = counts / max(len(values), 1) * 100
    fig.add_scatter(x=centers, y=pct, mode="lines", name=name, line={"color": color, "width": 2},
                    hovertemplate=hover + "<extra></extra>")


def _page(title: str, intro: str, figs: list[go.Figure], notes: str = "") -> str:
    parts = []
    for i, fig in enumerate(figs):
        parts.append('<div class="card">' + fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False,
                                                         config={"displaylogo": False}) + "</div>")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body {{ background:{PAGE}; color:{INK}; font-family:{FONT}; margin:0; }}
main {{ max-width:1100px; margin:0 auto; padding:24px; }}
h1 {{ font-size:22px; margin:8px 0 4px; }}
p.intro, p.note {{ color:{INK2}; font-size:14px; line-height:1.5; max-width:900px; }}
.card {{ background:#fff; border:1px solid {GRID}; border-radius:8px; padding:8px; margin:16px 0; }}
</style></head><body><main>
<h1>{title}</h1><p class="intro">{intro}</p>
{''.join(parts)}
<p class="note">{notes}</p>
</main></body></html>"""


# --- participation ----------------------------------------------------------------

def participation_figs(speakers: pd.DataFrame, meetings: pd.DataFrame) -> list[go.Figure]:
    figs = []

    # 1. Per-meeting speaking time, split into solo vs overlapped speech; dropdown by meeting.
    mtg_list = sorted(speakers["meeting"].unique(), key=lambda m: (speakers.loc[speakers.meeting == m, "corpus"].iloc[0], m))
    fig = go.Figure()
    buttons = []
    for i, m in enumerate(mtg_list):
        d = speakers[speakers.meeting == m].sort_values("speaking_time_s")
        names = [f"{s} ({r})" if r else str(s) for s, r in zip(d.speaker, d.role.fillna(""))]
        solo = (d.speaking_time_s - d.overlap_time_s) / 60
        ov = d.overlap_time_s / 60
        vis = i == 0
        fig.add_bar(y=names, x=solo, orientation="h", name="Speaking alone", marker_color=SERIES[0], visible=vis,
                    customdata=np.c_[d.speaking_share * 100, d.speaking_time_s / 60],
                    hovertemplate="%{y}<br>alone: %{x:.1f} min<br>total: %{customdata[1]:.1f} min"
                                  " (%{customdata[0]:.0f}% of speech)<extra></extra>")
        fig.add_bar(y=names, x=ov, orientation="h", name="In overlap", marker_color=SERIES[1], visible=vis,
                    hovertemplate="%{y}<br>overlapped: %{x:.1f} min<extra></extra>")
        mask = [False] * (2 * len(mtg_list))
        mask[2 * i] = mask[2 * i + 1] = True
        corpus = d.corpus.iloc[0]
        buttons.append({"label": f"{corpus} {m}", "method": "update", "args": [{"visible": mask}]})
    fig.update_layout(barmode="stack", updatemenus=[_dropdown(buttons)])
    fig.update_xaxes(title="minutes of speech")
    figs.append(_style(fig, "Speaking time per speaker in one meeting (use the menu to switch)", 440))
    fig.update_layout(legend={"x": 0, "xanchor": "left"})

    # 2. Speaking share by AMI scenario role.
    roles = speakers[speakers.role.isin(["PM", "ID", "UI", "ME"])]
    fig = go.Figure()
    order = ["PM", "ID", "ME", "UI"]
    names = {"PM": "Project manager", "ID": "Industrial designer", "ME": "Marketing expert", "UI": "UI designer"}
    for i, r in enumerate(order):
        v = roles[roles.role == r].speaking_share * 100
        fig.add_box(y=v, name=names[r], marker_color=SERIES[0], boxmean=True, showlegend=False,
                    hovertemplate=f"{names[r]}<br>%{{y:.0f}}% of meeting speech<extra></extra>")
    fig.add_hline(y=25, line_dash="dot", line_color=AXIS, annotation_text="equal share (25%)",
                  annotation_font_color=INK2)
    fig.update_yaxes(title="share of meeting speech (%)")
    figs.append(_style(fig, f"AMI scenario meetings: speaking share by role (n={roles.meeting.nunique()} meetings)"))

    # 3. Participation inequality per meeting.
    fig = go.Figure()
    for c in ["AMI", "ICSI"]:
        v = meetings[meetings.corpus == c].participation_gini.dropna()
        _freq_line(fig, v, np.arange(0, 0.82, 0.04), f"{c} (median {v.median():.2f}, n={len(v)})", CORPUS_COLORS[c],
                   "Gini %{x:.2f}<br>%{y:.1f}% of " + c + " meetings")
    fig.update_xaxes(title="Gini coefficient of speaking time (0 = everyone talks equally)")
    fig.update_yaxes(title="% of meetings", rangemode="tozero")
    figs.append(_style(fig, "How unequal is participation?"))
    return figs


# --- interruptions ----------------------------------------------------------------

def interruption_figs(speakers: pd.DataFrame, meetings: pd.DataFrame, interruptions: pd.DataFrame,
                      fto: pd.DataFrame) -> list[go.Figure]:
    figs = []

    # 1. Who interrupts whom, per meeting (dropdown).
    mtgs = sorted(interruptions["meeting"].unique())
    fig = go.Figure()
    buttons = []
    for i, m in enumerate(mtgs):
        d = interruptions[interruptions.meeting == m]
        spk = sorted(set(d.interrupter) | set(d.interrupted))
        mat = pd.crosstab(d.interrupter, d.interrupted).reindex(index=spk, columns=spk, fill_value=0)
        z = mat.to_numpy().astype(float)
        np.fill_diagonal(z, np.nan)
        fig.add_heatmap(z=z, x=spk, y=spk, colorscale=[[k / (len(SEQ) - 1), c] for k, c in enumerate(SEQ)],
                        visible=i == 0, xgap=2, ygap=2, colorbar={"title": "count"},
                        texttemplate="%{z:.0f}",
                        hovertemplate="%{y} interrupted %{x}: %{z:.0f} times<extra></extra>")
        mask = [False] * len(mtgs)
        mask[i] = True
        buttons.append({"label": f"{d.corpus.iloc[0]} {m}", "method": "update", "args": [{"visible": mask}]})
    fig.update_layout(updatemenus=[_dropdown(buttons)])
    fig.update_xaxes(title="interrupted speaker", type="category")
    fig.update_yaxes(title="interrupter", type="category", autorange="reversed")
    figs.append(_style(fig, "Who interrupts whom in one meeting (use the menu to switch)", 480))

    # 2. Interruption rates by AMI role, made vs received.
    roles = speakers[speakers.role.isin(["PM", "ID", "UI", "ME"])].copy()
    hours = roles.meeting.map(meetings.set_index("meeting").duration_s) / 3600
    roles["made_ph"] = roles.interruptions_made / hours
    roles["recv_ph"] = roles.interrupted_by_others / hours
    agg = roles.groupby("role")[["made_ph", "recv_ph"]].median().reindex(["PM", "ID", "ME", "UI"])
    fig = go.Figure()
    fig.add_bar(x=agg.index, y=agg.made_ph, name="interrupts others", marker_color=SERIES[0],
                hovertemplate="%{x}: %{y:.0f} interruptions made per hour<extra></extra>")
    fig.add_bar(x=agg.index, y=agg.recv_ph, name="is interrupted", marker_color=SERIES[1],
                hovertemplate="%{x}: interrupted %{y:.0f} times per hour<extra></extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="per meeting hour (median across meetings)")
    fig.update_xaxes(title="AMI role (PM project manager, ID industrial designer, ME marketing, UI interface)")
    figs.append(_style(fig, "Interruption rates by role"))

    # 3. Floor-transfer offsets.
    fig = go.Figure()
    for c in ["AMI", "ICSI"]:
        v = fto[fto.corpus == c].fto_s
        share_ov = (v < 0).mean() * 100
        _freq_line(fig, v, np.arange(-3, 3.01, 0.1), f"{c} ({share_ov:.0f}% of handovers start in overlap)",
                   CORPUS_COLORS[c], "offset %{x:.2f} s<br>%{y:.1f}% of " + c + " handovers")
    fig.add_vline(x=0, line_color=AXIS)
    fig.update_xaxes(title="gap between turns in seconds (negative = next speaker starts before the previous ends)")
    fig.update_yaxes(title="% of speaker changes")
    figs.append(_style(fig, "Turn-taking: how fast does the next speaker come in?"))

    # 4. Per-meeting interruption rate and share that succeed.
    fig = go.Figure()
    for c in ["AMI", "ICSI"]:
        d = meetings[meetings.corpus == c]
        fig.add_scatter(x=d.interruptions_per_hour, y=d.n_successful_interruptions / d.n_interruptions * 100,
                        mode="markers", name=c, marker={"color": CORPUS_COLORS[c], "size": 8, "opacity": 0.8,
                                                        "line": {"color": "#ffffff", "width": 1}},
                        text=d.meeting, hovertemplate="%{text}<br>%{x:.0f} per hour<br>%{y:.0f}% successful<extra></extra>")
    fig.update_xaxes(title="interruptions per hour")
    fig.update_yaxes(title="% where the interrupter takes the floor")
    figs.append(_style(fig, "Interruption rate vs success rate, one dot per meeting"))
    return figs


# --- label accuracy ---------------------------------------------------------------

def accuracy_figs(summary: dict, curves: dict[str, pd.DataFrame], calib: dict[str, pd.DataFrame]) -> list[go.Figure]:
    figs = []
    versions = list(summary["versions"])

    # 1. Per-label precision / recall / F1 with 95% bootstrap CIs.
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Precision", "Recall", "F1"], shared_yaxes=True)
    for v in versions:
        pl = pd.DataFrame(summary["versions"][v]["per_label"]).set_index("label").loc[LABELS]
        for col, m in enumerate(["precision", "recall", "f1"], start=1):
            fig.add_bar(x=pl.index, y=pl[m], name=VERSION_NAMES.get(v, v), marker_color=VERSION_COLORS.get(v),
                        showlegend=col == 1, legendgroup=v,
                        error_y={"type": "data", "symmetric": False, "array": pl[f"{m}_ci_high"] - pl[m],
                                 "arrayminus": pl[m] - pl[f"{m}_ci_low"], "color": INK2, "thickness": 1},
                        customdata=np.c_[pl[f"{m}_ci_low"], pl[f"{m}_ci_high"], pl["support"]],
                        hovertemplate="%{x}<br>" + m + " %{y:.2f} (95% CI %{customdata[0]:.2f}-%{customdata[1]:.2f})"
                                      "<br>n human = %{customdata[2]:.0f}<extra></extra>", row=1, col=col)
    fig.update_yaxes(range=[0, 1])
    fig.update_layout(barmode="group")
    figs.append(_style(fig, "Per-label agreement with human annotation (stratified sample, 95% bootstrap CI)", 450))
    fig.update_layout(legend={"y": -0.18, "yanchor": "top", "x": 0.5, "xanchor": "center"}, margin={"b": 80})

    # 2. Row-normalised confusion matrices.
    fig = make_subplots(rows=1, cols=len(versions), subplot_titles=[VERSION_NAMES.get(v, v) for v in versions],
                        horizontal_spacing=0.12)
    for i, v in enumerate(versions, start=1):
        # Stored as {llm_label: {human_label: n}}, so rows are human labels.
        cm = pd.DataFrame(summary["versions"][v]["confusion"]).loc[LABELS, LABELS]
        rowpct = cm.div(cm.sum(axis=1), axis=0) * 100
        fig.add_heatmap(z=rowpct.to_numpy(), x=LABELS, y=LABELS, zmin=0, zmax=100, xgap=2, ygap=2,
                        colorscale=[[k / (len(SEQ) - 1), c] for k, c in enumerate(SEQ)], showscale=i == len(versions),
                        customdata=cm.to_numpy(), texttemplate="%{z:.0f}%",
                        colorbar={"title": "% of row"},
                        hovertemplate="human %{y} -> LLM %{x}<br>%{customdata} items (%{z:.0f}% of row)<extra></extra>",
                        row=1, col=i)
        fig.update_xaxes(title="LLM label", row=1, col=i)
        fig.update_yaxes(title="human label" if i == 1 else None, autorange="reversed", row=1, col=i)
    figs.append(_style(fig, "Confusion matrices (rows sum to 100%)", 440))

    # 3. Coverage vs accuracy.
    fig = go.Figure()
    for v in versions:
        c = curves[v]
        fig.add_scatter(x=c.coverage * 100, y=c.accuracy * 100, mode="lines", name=VERSION_NAMES.get(v, v),
                        line={"color": VERSION_COLORS.get(v), "width": 2, "shape": "hv"},
                        customdata=np.c_[c.threshold, c.n_review],
                        hovertemplate="threshold %{customdata[0]:.2f}<br>auto-labelled %{x:.0f}%"
                                      "<br>accuracy %{y:.1f}%<br>%{customdata[1]} sent to review<extra></extra>")
        op = summary["versions"][v]["operating_points"].get("0.8")
        if op:
            fig.add_scatter(x=[op["coverage"] * 100], y=[op["accuracy"] * 100], mode="markers", showlegend=False,
                            marker={"color": VERSION_COLORS.get(v), "size": 10, "line": {"color": "#fff", "width": 2}},
                            hovertemplate=f"{VERSION_NAMES.get(v, v)}: 80% accuracy target<br>threshold "
                                          f"{op['threshold']:.2f}, coverage %{{x:.0f}}%<extra></extra>")
    fig.update_xaxes(title="coverage: % of utterances labelled automatically", range=[0, 101])
    fig.update_yaxes(title="accuracy on auto-labelled utterances (%)")
    figs.append(_style(fig, "Human-review routing: coverage vs accuracy as the confidence threshold rises"))

    # 4. Calibration.
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line={"color": AXIS, "dash": "dot"}, name="perfect calibration",
                    hoverinfo="skip")
    for v in versions:
        c = calib[v][calib[v].n >= 10]  # bins with very few items are noise
        fig.add_scatter(x=c.mean_confidence, y=c.accuracy, mode="lines+markers", name=VERSION_NAMES.get(v, v),
                        line={"color": VERSION_COLORS.get(v), "width": 2}, marker={"size": 8},
                        customdata=c.n, hovertemplate="stated confidence %{x:.2f}<br>actual accuracy %{y:.2f}"
                                                      "<br>n = %{customdata}<extra></extra>")
    fig.update_xaxes(title="model's stated confidence", range=[0, 1.02])
    fig.update_yaxes(title="observed accuracy", range=[0, 1.02])
    eces = ", ".join(f"{VERSION_NAMES.get(v, v)} ECE {summary['versions'][v]['ece']:.3f}" for v in versions)
    figs.append(_style(fig, f"Is the confidence score calibrated? ({eces}; bins with n >= 10)"))

    # 5. Paired comparison.
    comp = summary["comparison"]
    fig = go.Figure()
    rows = [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("cohen_kappa", "Cohen's kappa"),
            ("accuracy_population_weighted", "Accuracy (re-weighted to natural label mix)")]
    for key, name in rows:
        r = comp[key]
        fig.add_scatter(x=[r["diff"]], y=[name], mode="markers", showlegend=False,
                        marker={"color": SERIES[0], "size": 10},
                        error_x={"type": "data", "symmetric": False, "array": [r["ci_high"] - r["diff"]],
                                 "arrayminus": [r["diff"] - r["ci_low"]], "color": SERIES[0], "thickness": 2},
                        hovertemplate=f"{name}<br>v1 {r['metric_a']:.3f} -> v2 {r['metric_b']:.3f}<br>"
                                      f"difference {r['diff']:+.3f} (95% CI {r['ci_low']:+.3f} to {r['ci_high']:+.3f})"
                                      "<extra></extra>")
    fig.add_vline(x=0, line_color=AXIS)
    mc = comp["mcnemar"]
    fig.update_xaxes(title="v2 minus v1 (paired bootstrap 95% CI)")
    figs.append(_style(fig, f"Prompt v2 vs v1 on the same {comp['n_items']} utterances: McNemar p = {mc['p_value']:.2g} "
                            f"(v1-only correct {mc['b']}, v2-only correct {mc['c']})", 360))
    return figs


def build_all(out: Path) -> list[Path]:
    feat = out / "features"
    dash = out / "dashboards"
    dash.mkdir(parents=True, exist_ok=True)
    written = []

    speakers = pd.read_csv(feat / "speakers.csv", keep_default_na=False, na_values=[""])
    speakers["role"] = speakers["role"].fillna("")
    meetings = pd.read_csv(feat / "meetings.csv")
    interruptions = pd.read_csv(feat / "interruptions.csv")
    fto = pd.read_csv(feat / "floor_transfer_offsets.csv")

    path = dash / "participation.html"
    path.write_text(_page(
        "TalkLens: participation by speaker",
        f"Speaking time from word-level timestamps across {meetings.meeting.nunique()} meetings "
        f"({meetings.duration_s.sum() / 3600:.0f} hours) of the AMI and ICSI corpora. No LLM involved.",
        participation_figs(speakers, meetings),
        "Speech = union of a speaker's talk spurts (words merged across pauses under 0.5 s). "
        "Overlap = time when two or more people talk at once."))
    written.append(path)

    path = dash / "interruptions.html"
    path.write_text(_page(
        "TalkLens: interruption and turn-taking patterns",
        "Rule-based measures from timestamps. An interruption is a non-backchannel spurt that starts while another "
        "speaker is mid-spurt; it is successful when the interrupted speaker stops first.",
        interruption_figs(speakers, meetings, interruptions, fto),
        "Backchannels (under 1 s and at most 2 words) never count as interruptions or turns."))
    written.append(path)

    summ_path = out / "evaluation" / "summary.json"
    if summ_path.exists():
        summary = json.loads(summ_path.read_text())
        versions = list(summary["versions"])
        curves = {v: pd.read_csv(out / "evaluation" / v / "coverage_curve.csv") for v in versions}
        calib = {v: pd.read_csv(out / "evaluation" / v / "calibration.csv") for v in versions}
        path = dash / "label_accuracy.html"
        path.write_text(_page(
            "TalkLens: how accurate are the LLM's reads?",
            f"LLM labels (AGREE / DISAGREE / DECISION / NONE) compared with labels derived from human dialogue-act "
            f"annotation on {summary['n_items']} utterances (stratified: 1,000 AMI + 1,000 ICSI).",
            accuracy_figs(summary, curves, calib),
            "Per-label metrics are on the stratified sample, where rare labels are over-sampled. "
            "Re-weighted figures are in results/evaluation/summary.json."))
        written.append(path)
    for p in written:
        print(f"wrote {p}")
    return written
