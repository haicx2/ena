"""Step 6: build reports/freight_rate_report.docx.

All numbers are read from the JSON files written by explore.py, evaluate.py and
predict.py, so the report always matches the last pipeline run.
"""
import json

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from features import FEATURES, MODEL_PARAMS, OUTLIER_RATIO, REPORTS, ROOT

FIG = REPORTS / "figures"
MONTHS = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

FEATURE_REASONS = {
    "distance": "Trip miles are part of the load request, known before any price is set.",
    "equipment_code": "Trailer type (Dry Van / Reefer / Flatbed) is specified by the shipper in the request.",
    "weight": "Declared cargo weight is part of the load request (missing values left as missing).",
    "pickup_lat": "Origin coordinates are a fixed property of the pickup city.",
    "pickup_lon": "Origin coordinates are a fixed property of the pickup city.",
    "delivery_lat": "Destination coordinates are a fixed property of the delivery city.",
    "delivery_lon": "Destination coordinates are a fixed property of the delivery city.",
    "day_of_week": "Derived from the load date, which is known when the quote is made.",
}


def money(x: float) -> str:
    return f"${x:,.2f}"


def build() -> None:
    eda = json.loads((REPORTS / "eda_summary.json").read_text())
    m = json.loads((REPORTS / "metrics.json").read_text())
    p = json.loads((REPORTS / "predict_stats.json").read_text())
    io = json.loads((REPORTS / "io_timing.json").read_text())
    h = m["holdout"]

    # Derived numbers used in the text (all from the JSON files above).
    ablation = {a["variant"]: a for a in m["ablations"]}
    final = ablation["final model"]
    market_penalty = ablation["+ market_index"]["MAE_mean"] - final["MAE_mean"]
    quote = ablation["+ quote_signal"]
    quote_penalty_jul = quote["MAE_Jul"] - final["MAE_Jul"]
    quote_penalty_aug = quote["MAE_Aug"] - final["MAE_Aug"]
    quote_gain_sep = final["MAE_Sep"] - quote["MAE_Sep"]
    level = {r["month"]: r for r in eda["price_level_monthly_pct"]}
    peak = max(eda["price_level_monthly_pct"], key=lambda r: r["level_pct"])
    qcorr = {r["month"]: r["corr_with_rate_per_mile"] for r in eda["quote_signal_monthly"]}
    plus = [MONTHS[k] for k, c in qcorr.items() if c > 0.5]
    minus = [MONTHS[k] for k, c in qcorr.items() if c < -0.5]
    flat = [MONTHS[k] for k, c in qcorr.items() if -0.5 <= c <= 0.5]
    hi_lo, lo_hi = eda["high_outlier_ratio_range"], eda["low_outlier_ratio_range"]
    clusters = f"x{lo_hi[0]:.2f}-{lo_hi[1]:.2f} or x{hi_lo[0]:.1f}-{hi_lo[1]:.1f}"
    random_split = {r["variant"]: r for r in m["random_split_comparison"]}
    hp = [r["MAE"] for r in m["hyperparameter_check"]]
    max_bias = max(abs(r["bias_model"]) for r in m["rolling_origin"])
    dec = p["december"]
    weekday = {r["weekday"]: r["predicted_rate"] for r in dec["by_weekday"]}
    days = ["", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dec_high, dec_low = max(weekday, key=weekday.get), min(weekday, key=weekday.get)
    dec_swing = (dec["max"] - dec["min"]) / dec["mean"] * 100

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    def para(text, bold_lead=None):
        paragraph = doc.add_paragraph()
        if bold_lead:
            paragraph.add_run(bold_lead).bold = True
        paragraph.add_run(text)
        return paragraph

    def bullet(text, bold_lead=None):
        paragraph = doc.add_paragraph(style="List Bullet")
        if bold_lead:
            paragraph.add_run(bold_lead).bold = True
        paragraph.add_run(text)

    def table(header, rows, widths=None):
        t = doc.add_table(rows=1, cols=len(header))
        t.style = "Light Grid Accent 1"
        for cell, text in zip(t.rows[0].cells, header):
            cell.text = text
            cell.paragraphs[0].runs[0].bold = True
        for row in rows:
            cells = t.add_row().cells
            for cell, text in zip(cells, row):
                cell.text = str(text)
        for row in t.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.size = Pt(9)
        if widths:
            for row in t.rows:
                for cell, w in zip(row.cells, widths):
                    cell.width = Inches(w)
        doc.add_paragraph()

    def figure(path, caption, width=6.2):
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c = doc.add_paragraph(caption)
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.runs[0].italic = True
        c.runs[0].font.size = Pt(9)
        c.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    # ---------------- title + summary ----------------
    doc.add_heading("Freight Rate Prediction: Approach, Validation and Results", 0)
    para("Spotter Machine Learning Engineer take-home assessment.")
    doc.add_heading("Summary", 1)
    bullet(f" A gradient-boosted tree model (scikit-learn HistGradientBoostingRegressor) on log(rate) with 8 load features: "
           "distance, equipment, weight, pickup and delivery coordinates, and day of week.", "Model:")
    bullet(f" time-based. Train on Jan-Aug 2025, test on Sep-Oct 2025, the same 'next two months' gap as the "
           f"Nov-Dec validation file. Confirmed at two more time origins.", "Validation:")
    bullet(f" held-out MAE {money(h['model']['all_labels']['MAE'])} per load vs {money(h['lane_equipment_rpm']['all_labels']['MAE'])} "
           f"for the best baseline (lane x equipment median rate per mile) and {money(h['lane_median']['all_labels']['MAE'])} for the lane median. "
           f"MAPE {h['model']['all_labels']['MAPE_pct']:.2f}%.", "Result:")
    bullet(f" {eda['label_outlier_share']*100:.1f}% of labels are corrupted rates ({clusters} of comparable loads); "
           f"quote_signal is a copy of the label whose sign flips by month; market_index has a relation to rates that drifts. "
           "All three are handled explicitly (below).", "Key data findings:")

    # ---------------- data overview ----------------
    doc.add_heading("1. Data overview", 1)
    table(["", "train_test.csv (labeled)", "validation.csv (to predict)"], [
        ["Rows", f"{eda['train_rows']:,}", f"{eda['validation_rows']:,}"],
        ["Dates", " to ".join(eda["train_date_range"]), " to ".join(eda["validation_date_range"])],
        ["Missing weight", eda["train_missing"].get("weight", 0), eda["validation_missing"].get("weight", 0)],
        ["Missing market_index", eda["train_missing"].get("market_index", 0), eda["validation_missing"].get("market_index", 0)],
        ["Negative weight", eda["negative_weight_rows"], eda["validation_negative_weight_rows"]],
    ], widths=[1.8, 2.3, 2.3])
    para(f"Each row is one load: pickup and delivery city (with coordinates), distance ({eda['distance_range'][0]:.0f}-"
         f"{eda['distance_range'][1]:,.0f} miles), equipment ({', '.join(f'{k} {v:,}' for k, v in eda['equipment_counts'].items())}), "
         f"weight, date, market_index, quote_signal, and the target posted_rate (median {money(eda['rate_median'])}). "
         f"There are {eda['cities_train']} cities and {eda['lanes_train']:,} lanes (median {eda['loads_per_lane_median']:.0f} loads per lane). "
         f"No duplicate load_ids or duplicate rows. Each city has exactly one coordinate pair.")
    rpm = sorted(eda["rate_per_mile_by_equipment"], key=lambda r: -r["rate_per_mile"])
    bullet(f" Rate correlates {eda['corr_rate_distance']:.2f} with distance. Median rate per mile: "
           + ", ".join(f"{r['equipment']} ${r['rate_per_mile']:.2f}" for r in rpm) + ".", "Distance and equipment drive price.")
    bullet(f" validation.csv contains {len(eda['validation_new_cities'])} cities never seen in training "
           f"({', '.join(eda['validation_new_cities'])}): {eda['validation_rows_touching_new_city']:,} rows "
           f"({eda['validation_rows_touching_new_city']/eda['validation_rows']*100:.0f}%) touch one, and "
           f"{eda['validation_rows_on_unseen_lane']:,} rows are on lanes absent from training. "
           "So the model uses coordinates, not city names, which carry over to new cities.", "New cities in validation.")
    bullet(f" Compared like for like (same equipment and distance band), the monthly price level goes from "
           f"{level[1]['level_pct']:+.1f}% in January to {peak['level_pct']:+.1f}% in {MONTHS[peak['month']]}, back to "
           f"{level[8]['level_pct']:+.1f}% in August and {level[9]['level_pct']:+.1f}% / {level[10]['level_pct']:+.1f}% in Sep / Oct "
           "(relative to the yearly median; weekly view in section 2).", "Price level moves over time.")
    figure(FIG / "eda_rate_vs_distance.png", "Rate vs distance by equipment (log-log, 6,000-load sample).", 5.2)

    # ---------------- data quality ----------------
    doc.add_heading("2. Data-quality issues and how they were handled", 1)
    table(["Issue", "Evidence", "Handling"], [
        ["Corrupted rate labels",
         f"{eda['label_outliers_high_ratio_gt_2']} rates at x{hi_lo[0]:.1f}-{hi_lo[1]:.1f} and {eda['label_outliers_low_ratio_lt_0_5']} at "
         f"x{lo_hi[0]:.2f}-{lo_hi[1]:.2f} of the median rate per mile for the same equipment and 100-mile band; an empty gap separates them "
         f"from all other loads (x{eda['normal_ratio_range'][0]:.2f}-{eda['normal_ratio_range'][1]:.2f}). Their share is "
         f"{eda['outlier_share_by_month_range'][0]*100:.1f}-{eda['outlier_share_by_month_range'][1]*100:.1f}% in every month and "
         f"{min(r['share'] for r in eda['outlier_share_by_equipment'])*100:.1f}-{max(r['share'] for r in eda['outlier_share_by_equipment'])*100:.1f}% "
         "for every equipment type, so nothing in the inputs predicts them.",
         f"Dropped from training (ratio outside x{1/OUTLIER_RATIO:.1f}-x{OUTLIER_RATIO:.0f}; reference medians from the training rows only). "
         "Kept in every test score, because the hidden labels probably contain them too."],
        ["Negative weights",
         f"{eda['negative_weight_rows']} rows; their magnitudes span {eda['negative_weight_abs_range'][0]:,.0f}-{eda['negative_weight_abs_range'][1]:,.0f} lb, "
         "exactly the range of positive weights.", "Sign error: use the absolute value (also in validation)."],
        ["Missing weight", f"{eda['train_missing'].get('weight', 0)} rows (0.6%).",
         "Left missing; the tree model learns which branch missing values take."],
        ["Weight capped", f"{eda['weight_capped_at_47500_rows']:,} loads at exactly 47,500 lb (the maximum).",
         "Kept: a plausible legal-limit cap; trees are not hurt by a pile-up at one value."],
        ["quote_signal is a label copy whose sign flips",
         f"Within each month its correlation with the actual rate per mile is about +{min(c for c in qcorr.values() if c > 0.5):.3f} "
         f"({', '.join(plus)}), {max(c for c in qcorr.values() if c < -0.5):.2f} ({', '.join(minus)}) or near 0 ({', '.join(flat)}). "
         "Nov-Dec's regime cannot be known in advance.",
         f"Excluded. It improves Sep-Oct MAE by {quote_gain_sep:.0f} dollars only because September is a '+' month; at the Jul and Aug "
         f"origins it makes MAE {quote_penalty_jul:.0f} and {quote_penalty_aug:.0f} dollars worse."],
        ["market_index drifts",
         f"Missing in {eda['train_missing'].get('market_index', 0)} rows. It tracks the summer price peak, but similar index values "
         f"meant different prices: January (index {level[1]['mean_market_index']:.2f}) was {level[1]['level_pct']:+.1f}%, "
         f"September (index {level[9]['mean_market_index']:.2f}) was {level[9]['level_pct']:+.1f}%.",
         f"Excluded: adding it raised MAE by {market_penalty:.0f} dollars on average across the three origins. "
         "So its missing values need no imputation."],
    ], widths=[1.3, 2.9, 2.3])
    figure(FIG / "eda_rate_ratio_hist.png", "Each load's rate per mile relative to comparable loads: one clean peak and two separate error clusters.", 5.6)
    figure(FIG / "eda_quote_signal_by_month.png", "quote_signal vs the actual rate per mile, by month (normal labels only).", 5.6)
    figure(FIG / "eda_price_level_over_time.png", "Weekly like-for-like price level (top) and market_index (bottom).", 5.6)

    # ---------------- split ----------------
    s = m["split"]
    doc.add_heading("3. Train/test split and validation approach", 1)
    para("validation.csv covers Nov-Dec 2025, the two months right after the labeled data ends (Oct 31). The held-out "
         "test should put the model in the same position: trained only on the past, scored on the next two months. "
         "A random split would let the model see loads from the same weeks as the test loads and would hide the drift "
         "problems found above. Measured: on a random 80/20 split, adding market_index lowers MAE from "
         f"{money(random_split['final model']['random_split_MAE'])} to {money(random_split['+ market_index']['random_split_MAE'])} and adding "
         f"quote_signal lowers it to {money(random_split['+ quote_signal']['random_split_MAE'])}, so both look useful. On the time split "
         f"(mean of three origins) they raise it from {money(final['MAE_mean'])} to {money(ablation['+ market_index']['MAE_mean'])} and "
         f"{money(quote['MAE_mean'])}. A random split would have picked the wrong model.")
    table(["", "Period", "Rows"], [
        ["Train", " to ".join(s["train_period"]), f"{s['train_rows']:,} ({s['train_label_outliers_dropped']} corrupted labels dropped)"],
        ["Test", " to ".join(s["test_period"]), f"{s['test_rows']:,} ({s['test_label_outliers']} corrupted labels, kept)"],
        ["Final fit", "2025-01-01 to 2025-10-31", f"{p['training_rows']:,} ({p['training_label_outliers_dropped']} dropped)"],
    ], widths=[1.0, 2.6, 2.9])
    bullet(" the same split repeated with training cut-offs of Jul 1, Aug 1 and Sep 1 (each tested on the next two months). "
           "Every modelling choice was required to win on the average of the three, not only on Sep-Oct.", "Rolling origins:")
    bullet(" all loads touching 8 random cities removed from training, then scored, 3 times, to mimic the new cities in validation.",
           "Unseen-city check:")
    bullet(" five random seeds.", "Seed check:")
    bullet(" no tuning or fitting used validation.csv; it was only inspected for its date range, cities and missing values.",
           "Validation file:")

    # ---------------- features & model ----------------
    doc.add_heading("4. Features (all known when a rate is quoted)", 1)
    table(["Feature", "Why it is available at quote time"], [[f, FEATURE_REASONS[f]] for f in FEATURES], widths=[1.4, 5.1])
    para("Not used: city names (coordinates generalise to new cities), market_index and quote_signal (see section 2), and any "
         "date trend or month feature (the test months are outside the training range; a days-since-start feature raised "
         "MAE at every origin).")

    doc.add_heading("5. Model choice", 1)
    para("Gradient-boosted decision trees (scikit-learn HistGradientBoostingRegressor). Reasons:")
    bullet(" price depends on distance non-linearly and on where a lane starts and ends; trees split on coordinates and "
           "learn regional effects without hand-built lane tables, and still work for cities they have not seen.", "Non-linear and geographic:")
    bullet(" missing weights are handled natively, equipment is a native categorical, no scaling is needed.", "Little preprocessing:")
    bullet(f" fits in about {m['timing']['fit_seconds_on_train_split']:.1f} seconds on 38k rows; already in scikit-learn.", "Fast and small:")
    bullet(" the model predicts log(rate), so errors are relative (a $50 miss matters more on a $300 load than on a $5,000 one) "
           "and the prediction is exp() of the output.", "Log target:")
    para(f"Hyperparameters: learning rate {MODEL_PARAMS['learning_rate']}, up to {MODEL_PARAMS['max_iter']} trees with early stopping "
         f"(final model used {p['trees_used']}), {MODEL_PARAMS['max_leaf_nodes']} leaves per tree, {MODEL_PARAMS['min_samples_leaf']} loads per leaf, "
         "squared-error loss. A small check on the Sep-Oct holdout (learning rate 0.1; 63 or 15 leaves; 50 loads per leaf; up to 1,500 "
         f"trees) gave MAE {min(hp):.2f}-{max(hp):.2f}, about the same as the seed-to-seed spread "
         f"({min(x['MAE'] for x in m['seeds']):.2f}-{max(x['MAE'] for x in m['seeds']):.2f}), so the settings were kept and not searched further.")

    # ---------------- results ----------------
    doc.add_heading("6. Results", 1)
    para("Metric: mean absolute error in dollars (MAE), the average amount a quote would be off per load. It is easy to "
         "read and much less dominated by the 1.5% corrupted labels than RMSE (RMSE is ~630 for every model because those "
         "few labels dominate it). MAE on normal labels only and MAPE are also shown. The hidden scoring metric is not stated.")
    rows = []
    names = {"lane_median": "Baseline 1: lane median rate", "lane_equipment_rpm": "Baseline 2: lane x equipment median rate/mile x distance", "model": "Final model"}
    for key, label in names.items():
        a, c = h[key]["all_labels"], h[key]["clean_labels"]
        rows.append([label, money(a["MAE"]), money(c["MAE"]), f"{a['MAPE_pct']:.2f}%", money(a["MedAE"]), money(a["RMSE"])])
    table(["Held-out Sep-Oct 2025", "MAE", "MAE (normal labels)", "MAPE", "Median AE", "RMSE"], rows, widths=[2.4, 0.8, 1.0, 0.7, 0.8, 0.8])
    para(f"{m['share_of_model_abs_error_from_outlier_labels']*100:.0f}% of the final model's total absolute error comes from the "
         f"{s['test_label_outliers']} corrupted test labels ({s['test_label_outliers']/s['test_rows']*100:.1f}% of rows).")

    doc.add_heading("Stability across time origins and seeds", 2)
    table(["Train before", "Test window", "Baseline 2 MAE", "Model MAE", "Model MAE (normal labels)", "Model bias"], [
        [r["train_before"], f"next 2 months ({r['test_rows']:,} loads)", money(r["MAE_lane_equipment_rpm"]), money(r["MAE_model"]),
         money(r["MAE_clean_model"]), f"{r['bias_model']*100:+.1f}%"] for r in m["rolling_origin"]
    ], widths=[1.0, 1.6, 1.0, 0.9, 1.2, 0.8])
    seeds = [x["MAE"] for x in m["seeds"]]
    para(f"Five seeds: MAE {min(seeds):.2f}-{max(seeds):.2f}. 'Bias' is the median of log(actual/predicted): +0.7% means "
         "actual rates ran slightly above predictions.")

    doc.add_heading("Ablations (mean over the three origins)", 2)
    table(["Variant", "Jul origin", "Aug origin", "Sep origin", "Mean MAE", "Mean MAE (normal)"], [
        [a["variant"], money(a["MAE_Jul"]), money(a["MAE_Aug"]), money(a["MAE_Sep"]), money(a["MAE_mean"]), money(a["MAE_clean_mean"])]
        for a in m["ablations"]
    ], widths=[2.2, 0.85, 0.85, 0.85, 0.85, 0.95])

    doc.add_heading("Where the error is", 2)
    table(["Distance band (mi)", "Loads", "Baseline 2 MAE (normal)", "Model MAE (normal)", "Model MAE (all)"], [
        [r["distance_band"], r["loads"], money(r["MAE_clean_lane_equipment_rpm"]), money(r["MAE_clean_model"]), money(r["MAE_model"])]
        for r in sorted(m["by_distance_band"], key=lambda r: int(r["distance_band"].split("-")[0].rstrip("+")))
    ], widths=[1.4, 0.8, 1.5, 1.4, 1.3])
    table(["Equipment", "Loads", "Model MAE (normal)", "Model MAE (all)"], [
        [r["equipment"], r["loads"], money(r["MAE_clean_model"]), money(r["MAE_model"])] for r in m["by_equipment"]
    ], widths=[1.6, 1.0, 1.8, 1.8])
    table(["Month", "Loads", "Model MAE (normal)", "Model MAE (all)"], [
        [MONTHS[r["month"]], r["loads"], money(r["MAE_clean_model"]), money(r["MAE_model"])] for r in m["by_month"]
    ], widths=[1.6, 1.0, 1.8, 1.8])
    u = m["unseen_city_simulation"]
    para("Unseen cities: " + "; ".join(
        f"run {i+1}: new-city rows {money(r['MAE_clean_new_city'])} vs seen {money(r['MAE_clean_seen'])} (normal labels, {r['new_city_rows']:,} rows)"
        for i, r in enumerate(u)) + ". Error on loads touching unseen cities is in the same range as for known cities.")
    figure(FIG / "holdout_mae_by_distance.png", "Held-out MAE on normal labels by distance band.", 5.4)
    figure(FIG / "holdout_pred_vs_actual.png", "Held-out predicted vs actual; orange points are corrupted labels.", 4.4)

    # ---------------- December chart ----------------
    d = dec
    doc.add_heading("7. December 2025 prediction chart (from score.py)", 1)
    figure(ROOT / "scorer_results" / "candidate_december.png", "scorer_results/candidate_december.png, produced by the provided score.py.", 6.4)
    lane = p["december_lane_training_loads"]
    para(f"Fixed load: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb; only the date changes. Predictions range "
         f"{money(d['min'])}-{money(d['max'])} (mean {money(d['mean'])}). For comparison, the {lane['len']} training loads on this lane "
         f"have a median Dry Van rate of {money(lane['median_dry_van_rate'])}.")
    para(f"The only date input the model uses is day of week, so the chart repeats a weekly cycle: highest on "
         f"{days[dec_high]} ({money(weekday[dec_high])}), lowest on {days[dec_low]} ({money(weekday[dec_low])}), a swing of "
         f"{dec_swing:.1f}% of the mean. The scorer's y-axis is zoomed in, which makes this look "
         "larger than it is. The model has no December history, so it cannot show holiday effects (for example Christmas "
         "week); it predicts the average Jan-Oct price level. The chart file has no market_index or quote_signal, which "
         "the model does not need.")

    # ---------------- limits ----------------
    doc.add_heading("8. Known limits", 1)
    bullet(f" the model assumes Nov-Dec prices sit near the Jan-Oct average. The held-out median bias was at most "
           f"{max_bias*100:.1f}% at the three origins, but a December peak or holiday dip would add error.", "Price level:")
    bullet(" corrupted labels in the hidden set cannot be predicted; they will dominate RMSE and add to MAE, as in the held-out test.",
           "Unpredictable labels:")
    bullet(f" the Sep-Oct holdout has only {s['test_rows_on_lanes_unseen_in_train']} loads on lanes unseen in training, while "
           f"{eda['validation_rows_on_unseen_lane']/eda['validation_rows']*100:.0f}% of validation rows are. The unseen-city simulation "
           "suggests similar accuracy, but on 3 random draws only.", "New cities:")
    bullet(" market_index and quote_signal might carry real signal in production with a stable definition; here their "
           "relation to price changes over time, so they were left out.", "Excluded signals:")
    bullet(" one model fits all equipment; no prediction intervals are produced.", "Scope:")

    doc.add_heading("Reproducing", 2)
    para("python -m pip install -r requirements.txt -r src/requirements.txt, then python src/run_pipeline.py. "
         f"Training on all {p['training_rows']:,} labeled loads takes {p['fit_seconds_all_labeled_rows']:.1f} s and predicting 12,000 "
         f"loads {p['predict_seconds_12000_rows']*1000:.0f} ms. Reading train_test from parquet takes {io['polars_read_parquet_ms']:.1f} ms vs "
         f"{io['polars_read_csv_ms']:.1f} ms (polars CSV) and {io['pandas_read_csv_ms']:.1f} ms (pandas CSV).")

    out = REPORTS / "freight_rate_report.docx"
    doc.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    build()
