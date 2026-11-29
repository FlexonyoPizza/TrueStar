"""Plotly figures for the dashboard.

Color carries meaning, not decoration: sentiment is a polarity, so it uses a
diverging pair (blue = positive, red = negative) with a neutral gray between.
Every chart has hover tooltips, and charts with several series have a legend,
so color is never the only way to read a value.
"""

import pandas as pd
import plotly.graph_objects as go

from truestar.schemas import AspectStats

POSITIVE_COLOR = "#2a78d6"
NEUTRAL_COLOR = "#9a9993"
NEGATIVE_COLOR = "#e34948"
SENTIMENT_COLORS = {
    "positive": POSITIVE_COLOR,
    "neutral": NEUTRAL_COLOR,
    "negative": NEGATIVE_COLOR,
}
# 1 star (strong red) to 5 stars (strong blue), gray in the middle.
STAR_COLORS = {1: "#e34948", 2: "#f0a3a2", 3: "#b9b8b2", 4: "#86b6ef", 5: "#2a78d6"}


def _base_layout(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        bargap=0.35,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"align": "left"},
    )
    figure.update_xaxes(showgrid=False, zeroline=False)
    figure.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return figure


def sentiment_distribution(sentiment_counts: dict[str, int]) -> go.Figure:
    """Bar per overall sentiment (one series, so no legend; the axis names it)."""
    labels = ["positive", "neutral", "negative"]
    counts = []
    colors = []
    for label in labels:
        counts.append(sentiment_counts.get(label, 0))
        colors.append(SENTIMENT_COLORS[label])
    total = max(sum(counts), 1)
    hover_text = []
    for count in counts:
        hover_text.append(f"{count} reviews ({count / total:.0%})")

    figure = go.Figure(
        go.Bar(
            x=[label.capitalize() for label in labels],
            y=counts,
            marker={"color": colors, "cornerradius": 4},
            text=counts,
            textposition="outside",
            hovertext=hover_text,
            hoverinfo="text",
        )
    )
    figure.update_yaxes(title_text="Reviews")
    return _base_layout(figure, height=300)


def rating_distribution(ratings: pd.Series) -> go.Figure:
    """Count of reviews per star rating."""
    stars = [1, 2, 3, 4, 5]
    counts = []
    colors = []
    rounded = ratings.dropna().round().astype(int)
    for star in stars:
        counts.append(int((rounded == star).sum()))
        colors.append(STAR_COLORS[star])

    figure = go.Figure(
        go.Bar(
            x=[f"{star}★" for star in stars],
            y=counts,
            marker={"color": colors, "cornerradius": 4},
            text=counts,
            textposition="outside",
            hovertemplate="%{x}: %{y} reviews<extra></extra>",
        )
    )
    figure.update_yaxes(title_text="Reviews")
    return _base_layout(figure, height=300)


def symmetric_ticks(max_value: int) -> tuple[list[int], list[str]]:
    """Ticks on both sides of zero, labelled without minus signs (counts are never negative)."""
    step = 1
    for candidate in [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000]:
        step = candidate
        if max_value / candidate <= 4:
            break
    values = []
    labels = []
    tick = -step * (max_value // step + 1)
    while tick <= max_value + step:
        values.append(tick)
        labels.append(str(abs(tick)))
        tick += step
    return values, labels


def aspect_sentiment_chart(aspects: list[AspectStats], max_aspects: int = 15) -> go.Figure:
    """Diverging bars: negative mentions to the left, positive to the right.

    Aspects are ordered by total mentions, most discussed at the top.
    """
    shown = aspects[:max_aspects]
    shown = list(reversed(shown))  # Plotly draws the first category at the bottom

    names = []
    positives = []
    negatives = []
    neutrals = []
    for aspect in shown:
        names.append(aspect.name)
        positives.append(aspect.positive)
        negatives.append(-aspect.negative)
        neutrals.append(aspect.neutral)

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            y=names,
            x=negatives,
            orientation="h",
            name="Negative",
            marker={"color": NEGATIVE_COLOR, "cornerradius": 4},
            customdata=[-value for value in negatives],
            hovertemplate="%{y}: %{customdata} negative<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            y=names,
            x=positives,
            orientation="h",
            name="Positive",
            marker={"color": POSITIVE_COLOR, "cornerradius": 4},
            customdata=neutrals,
            hovertemplate="%{y}: %{x} positive (%{customdata} neutral)<extra></extra>",
        )
    )
    figure.update_layout(barmode="relative")
    largest_count = 1
    for value in positives:
        largest_count = max(largest_count, value)
    for value in negatives:
        largest_count = max(largest_count, -value)
    tick_values, tick_labels = symmetric_ticks(largest_count)
    figure.update_xaxes(
        title_text="← negative mentions · positive mentions →",
        tickvals=tick_values,
        ticktext=tick_labels,
        zeroline=True,
        zerolinecolor="rgba(128,128,128,0.6)",
        zerolinewidth=1,
    )
    figure.update_yaxes(gridcolor="rgba(0,0,0,0)")
    height = 80 + 28 * len(shown)
    return _base_layout(figure, height=height)
