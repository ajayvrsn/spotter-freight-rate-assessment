"""Turn the recorded validation results and scorer chart into a PDF report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


ROOT = Path(__file__).resolve().parent
INK = colors.HexColor("#172D35")
TEAL = colors.HexColor("#07515C")
MUTED = colors.HexColor("#45616A")
LINE = colors.HexColor("#D7E2E5")
PALE = colors.HexColor("#EFF5F6")
HIGHLIGHT = colors.HexColor("#DCEBEC")
MODEL_LABELS = {
    "baseline": "Mileage baseline",
    "huber_core": "Huber regression",
    "huber_market": "Huber + market index",
    "catboost_core": "CatBoost with shipment inputs",
    "catboost_market": "CatBoost + market index",
    "catboost_quote": "CatBoost + market index + quote",
}


def text_style(name: str, size: float, leading: float, **kwargs) -> ParagraphStyle:
    return ParagraphStyle(name, fontSize=size, leading=leading, textColor=INK, **kwargs)


BODY = text_style("Body", 10.5, 15, spaceAfter=8)
SMALL = ParagraphStyle("Small", fontSize=9, leading=13, textColor=MUTED, spaceAfter=7)
SECTION = text_style("Section", 13, 17, fontName="Helvetica-Bold", spaceBefore=9, spaceAfter=5)
TITLE = text_style("Title", 28, 33, fontName="Helvetica-Bold", spaceAfter=9)
LEAD = text_style("Lead", 12, 17, spaceAfter=10)
TABLE_HEAD = ParagraphStyle("Table head", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=colors.white)
TABLE_HEAD_NUM = ParagraphStyle("Right table head", parent=TABLE_HEAD, alignment=TA_RIGHT)


def report_table(
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    numeric_columns: tuple[int, ...],
    highlighted_row: int | None = None,
) -> Table:
    head = [
        Paragraph(name, TABLE_HEAD_NUM if i in numeric_columns else TABLE_HEAD)
        for i, name in enumerate(headers)
    ]
    table = Table([head, *rows], colWidths=widths, hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 9.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, LINE),
    ]
    commands.extend(("ALIGN", (column, 1), (column, -1), "RIGHT") for column in numeric_columns)
    if highlighted_row is not None:
        row = highlighted_row + 1
        commands.extend([
            ("BACKGROUND", (0, row), (-1, row), HIGHLIGHT),
            ("FONTNAME", (0, row), (-1, row), "Helvetica-Bold"),
        ])
    table.setStyle(TableStyle(commands))
    return table


def dollars(value: float) -> str:
    return f"${value:,.2f}"


def footer(canvas, document) -> None:
    canvas.setStrokeColor(LINE)
    canvas.line(48, 38, 564, 38)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(48, 24, "Spotter AI  /  Machine Learning Engineer Assessment")
    canvas.drawRightString(564, 24, str(document.page))


def write_report(metrics: dict, chart_path: Path, output_path: Path) -> None:
    data = metrics["data"]
    development = metrics["development"]
    development_fit = metrics["development_fit_rows"]
    holdout = metrics["holdout"]["models"]
    unseen = metrics["unseen_city"]["models"]
    selected = metrics["selected"]
    december_model = metrics["december_model"]
    baseline = holdout["baseline"]
    final_score = holdout[selected]
    relative_gain = (baseline["mae"] - final_score["mae"]) / baseline["mae"] * 100
    comparison = "lower" if relative_gain >= 0 else "higher"
    missing_train_weights = data["train_missing_weight"] + data["train_nonpositive_weight"]
    missing_final_weights = data["final_missing_weight"] + data["final_nonpositive_weight"]
    august = development["2025-08"]
    september = development["2025-09"]
    model_names = list(august)
    split_rows = [
        [f"January-July ({development_fit['2025-08']:,})", "August", f"{august['baseline']['rows']:,}", "Choose the model"],
        [f"January-August ({development_fit['2025-09']:,})", "September",
         f"{september['baseline']['rows']:,}", "Choose the model"],
        [f"January-September ({metrics['holdout']['fit_rows']:,})", "October",
         f"{baseline['rows']:,}", "Check the chosen model"],
    ]
    development_rows = []
    for name in model_names:
        aug, sep = august[name], september[name]
        combined_mae = (aug["mae"] * aug["rows"] + sep["mae"] * sep["rows"]) / (aug["rows"] + sep["rows"])
        development_rows.append([MODEL_LABELS[name], dollars(aug["mae"]), dollars(sep["mae"]), dollars(combined_mae)])

    chart = Image(str(chart_path), width=504, height=260, kind="proportional")
    chart.hAlign = "LEFT"
    story = [
        Paragraph("Freight rate prediction", TITLE),
        Paragraph(
            f"On <b>{baseline['rows']:,} October loads</b>, {MODEL_LABELS[selected]} missed the posted rate by "
            f"<b>{dollars(final_score['mae'])} per load on average</b>. That is {abs(relative_gain):.1f}% "
            f"{comparison} than the {dollars(baseline['mae'])} error from a simple mileage estimate.",
            LEAD,
        ),
        Paragraph("What went into a prediction", SECTION),
        Paragraph(
            "The goal was to estimate the total price for a load. The training file contains "
            f"{data['train_rows']:,} loads with known rates from January through October 2025. "
            "The model estimates a price per mile using trip distance, trailer type, weight, pickup and delivery "
            "locations, and the shipment date. It multiplies that estimate by the trip distance to get the total.",
            BODY,
        ),
        Paragraph(
            f"A weight was blank, zero, or negative for {missing_train_weights:,} historical loads and "
            f"{missing_final_weights:,} submission loads. Those loads stayed in the data. Invalid weights "
            "were treated as missing, which CatBoost can handle. The model uses coordinates and direction of "
            "travel alongside city names, so it still has geographic information when a city is new.",
            BODY,
        ),
        Paragraph("How the model was tested", SECTION),
        Paragraph(
            "Since the task was to price future loads, each test used only the months before it to train. "
            "August and September were used to choose the model. October was reserved for a separate check "
            "after that choice had been made.",
            BODY,
        ),
        report_table(
            ["Training months (loads)", "Month predicted", "Loads tested", "Purpose"],
            split_rows, [173, 94, 82, 155], numeric_columns=(2,),
        ),
        Paragraph("Large errors and unfamiliar cities", SECTION),
        Paragraph(
            f"Root mean squared error (RMSE) gives large misses more weight. It moved from "
            f"{dollars(baseline['rmse'])} for the baseline to {dollars(final_score['rmse'])} for the selected model. "
            "The gain was much smaller on this measure, so large errors remain a limitation.",
            BODY,
        ),
        Paragraph(
            f"<b>Loads involving new cities.</b> {data['final_unseen_city_rows']:,} submission loads have a pickup "
            "or delivery city that never appears in the labeled data. To see how the model copes, eight cities "
            f"were removed from training in a separate test. On the {unseen[selected]['rows']:,} September "
            f"loads involving those cities, average error was {dollars(unseen[selected]['mae'])}, compared with "
            f"{dollars(unseen['baseline']['mae'])} for the mileage baseline.",
            BODY,
        ),
        PageBreak(),
        Paragraph("Model choice and December forecast", TITLE),
        Paragraph(
            "The baseline takes the median price per mile for loads with similar distances and the same trailer "
            "type. Huber regression offers a model that is less sensitive to unusual prices. CatBoost uses "
            "decision trees to learn combinations of factors, such as how the same trailer type is priced "
            "on short and long hauls.",
            BODY,
        ),
        Paragraph(
            "The table shows mean absolute error (MAE), the average dollar difference between the predicted "
            f"and actual price. The combined score averages errors across all "
            f"{august['baseline']['rows'] + september['baseline']['rows']:,} loads in the two test months.",
            BODY,
        ),
        report_table(
            ["Model", "August", "September", "Combined"],
            development_rows, [234, 90, 90, 90], numeric_columns=(1, 2, 3),
            highlighted_row=model_names.index(selected),
        ),
        Spacer(1, 8),
        Paragraph(
            "The market index helped CatBoost in August and raised its error in September. The quote signal's "
            "relationship with rates per mile changed across months, and adding it raised error in both tests. "
            f"<b>{MODEL_LABELS[selected]}</b> had the lowest combined error. It was fitted again using all "
            f"labeled loads, then used to predict the {data['final_rows']:,} November and December loads. "
            "Each estimate was matched to its load ID in the submission CSV.",
            BODY,
        ),
        Paragraph("One route across December", SECTION),
        Paragraph(
            f"The chart uses {MODEL_LABELS[december_model]} to price the same 360-mile Dry Van load from "
            "Lexington to Fort Wayne at 32,000 lb. Coordinates come from historical loads for those cities. "
            "Only the date changes, so the line shows how the model's price estimate varies by day. "
            f"The {data['december_rows']} estimates range from {dollars(data['december_min'])} to "
            f"{dollars(data['december_max'])}.",
            BODY,
        ),
        chart,
        Spacer(1, 6),
        Paragraph(
            "Chart generated by Spotter's scorer. The training history ends in October, so the December pattern "
            "is a forecast beyond the months used for fitting. Spotter holds the actual November and December rates.",
            SMALL,
        ),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(output_path), pagesize=letter, leftMargin=48, rightMargin=48,
        topMargin=43, bottomMargin=52, title="Freight Rate Prediction", subject="Spotter AI assessment",
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=ROOT / "validation_metrics.json")
    parser.add_argument("--chart", type=Path, default=ROOT / "scorer_results" / "candidate_december.png")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "pdf" / "freight_rate_report.pdf")
    args = parser.parse_args()
    write_report(json.loads(args.metrics.read_text(encoding="utf-8")), args.chart, args.output)
    print(f"Created report: {args.output}")


if __name__ == "__main__":
    main()
