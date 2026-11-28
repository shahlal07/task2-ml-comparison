import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, KeepTogether
)

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
audit = json.loads((REPORTS / "dataset_audit.json").read_text(encoding="utf-8"))
results = pd.read_csv(REPORTS / "model_comparison.csv", index_col=0)
results = results.sort_values("F1 Score", ascending=False)
qualitative_path = REPORTS / "model_qualitative_comparison.csv"
qualitative = pd.read_csv(qualitative_path, index_col=0) if qualitative_path.exists() else pd.DataFrame()
tuning_path = REPORTS / "grid_search_results.json"
tuning = json.loads(tuning_path.read_text(encoding="utf-8")) if tuning_path.exists() else None

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="MainTitle", parent=styles["Title"], fontSize=22, leading=27,
    textColor=colors.HexColor("#17324D"), spaceAfter=8
))
styles.add(ParagraphStyle(
    name="SectionTitle", parent=styles["Heading1"], fontSize=14,
    textColor=colors.HexColor("#17324D"), spaceBefore=8, spaceAfter=6
))
styles.add(ParagraphStyle(
    name="SmallBody", parent=styles["BodyText"], fontSize=8.5,
    leading=12, spaceAfter=6
))
styles.add(ParagraphStyle(
    name="SmallCell", parent=styles["BodyText"], fontSize=7.5, leading=9
))

def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D7E0E7"))
    canvas.line(18*mm, 15*mm, A4[0]-18*mm, 15*mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#657783"))
    canvas.drawString(18*mm, 10*mm, "DEVIXO SOLUTIONS | AI/ML INTERNSHIP | TASK 02")
    canvas.drawRightString(A4[0]-18*mm, 10*mm, f"Page {doc.page}")
    canvas.restoreState()

story = [
    Spacer(1, 15*mm),
    Paragraph("DEVIXO SOLUTIONS", styles["Heading2"]),
    Paragraph("Task 02: Build and Compare Machine Learning Models", styles["MainTitle"]),
    Paragraph("AI/ML Internship Program | Submission Report", styles["BodyText"]),
    Spacer(1, 5*mm),
    Paragraph("<b>Student:</b> Shahlal Jaffir", styles["SmallBody"]),
    Paragraph("<b>Dataset:</b> Personal Key Indicators of Heart Disease (2022), Kaggle", styles["SmallBody"]),
    Paragraph("<b>Target:</b> HadHeartAttack (Yes/No)", styles["SmallBody"]),
    Paragraph("<b>Dataset license:</b> CC0 public domain", styles["SmallBody"]),
    Paragraph("1. Objective and Dataset", styles["SectionTitle"]),
    Paragraph(
        "This project compares machine-learning approaches for classifying survey respondents "
        "according to their self-reported history of heart attack. The dataset is based on CDC "
        "Behavioral Risk Factor Surveillance System survey data and is distributed through Kaggle. "
        "It is an educational classification dataset, not a clinical diagnostic dataset.",
        styles["SmallBody"]
    ),
    Paragraph("2. Data Quality and Preprocessing", styles["SectionTitle"]),
    Paragraph(
        f"Rows loaded: {audit['rows_before_cleaning']:,}. Exact duplicates detected before cleaning: "
        f"{audit['exact_duplicate_rows_detected_before_cleaning']:,}. Missing cells before cleaning: "
        f"{audit['missing_cells_before_cleaning']:,}. Unique usable rows after target validation and "
        f"duplicate removal: {audit['rows_after_target_validation_and_duplicate_removal']:,}. "
        f"Feature columns: {audit['feature_columns']}.",
        styles["SmallBody"]
    ),
    Paragraph(
        "Rows with missing or invalid target values are excluded. Exact duplicate records are removed "
        "before splitting. Missing numerical values are median-imputed; missing categorical values are "
        "imputed using the most frequent category. Numerical features are standardized and categorical "
        "features are one-hot encoded. All preprocessing is fitted within each model pipeline using "
        "training data only.",
        styles["SmallBody"]
    ),
    Paragraph("3. Experimental Design", styles["SectionTitle"]),
    Paragraph(
        f"A reproducible stratified sample of {audit['sample_rows_used_for_modeling']:,} records was "
        f"selected from the cleaned dataset for computational practicality. The split used "
        f"{audit['training_rows']:,} training records and {audit['testing_rows']:,} test records "
        f"(80/20), with random seed {audit['random_state']}. The full cleaned dataset size is recorded "
        "separately in the dataset audit.",
        styles["SmallBody"]
    ),
    Paragraph(
        "Models evaluated: Linear Regression baseline (continuous outputs thresholded at 0.5), "
        "Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors, and Linear Support "
        "Vector Machine. Class-weight balancing is applied to supported estimators.",
        styles["SmallBody"]
    ),
    Paragraph("4. Model Evaluation", styles["SectionTitle"]),
]

table = [[
    Paragraph("<b>Model</b>", styles["SmallCell"]),
    Paragraph("<b>Train (s)</b>", styles["SmallCell"]),
    Paragraph("<b>Accuracy</b>", styles["SmallCell"]),
    Paragraph("<b>Precision</b>", styles["SmallCell"]),
    Paragraph("<b>Recall</b>", styles["SmallCell"]),
    Paragraph("<b>F1-score</b>", styles["SmallCell"]),
]]
for model_name, row in results.iterrows():
    table.append([
        Paragraph(str(model_name), styles["SmallCell"]),
        Paragraph(f"{row['Training Time (s)']:.3f}" if "Training Time (s)" in row else "N/A", styles["SmallCell"]),
        *[Paragraph(f"{row[col]:.4f}", styles["SmallCell"])
          for col in ["Accuracy", "Precision", "Recall", "F1 Score"]]
    ])

tbl = Table(table, colWidths=[52*mm, 22*mm, 22*mm, 22*mm, 22*mm, 22*mm], repeatRows=1)
tbl.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17324D")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#CFD9E0")),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F4F7F9")]),
    ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ("LEFTPADDING", (0,0), (-1,-1), 6),
    ("RIGHTPADDING", (0,0), (-1,-1), 6),
    ("TOPPADDING", (0,0), (-1,-1), 6),
    ("BOTTOMPADDING", (0,0), (-1,-1), 6),
]))
story.append(tbl)

best = results["F1 Score"].idxmax()
story += [
    Spacer(1, 3*mm),
    Paragraph(
        f"<b>Best model by F1-score in this run:</b> {best}. This is a metric-based comparison "
        "on the held-out test sample; it does not establish clinical usefulness or causal relationships.",
        styles["SmallBody"]
    ),
    Paragraph("5. Model Advantages and Limitations", styles["SectionTitle"])
]
if not qualitative.empty:
    q_table = [[Paragraph("<b>Model</b>", styles["SmallCell"]), Paragraph("<b>Advantages</b>", styles["SmallCell"]), Paragraph("<b>Limitations</b>", styles["SmallCell"])]]
    for model_name, row in qualitative.iterrows():
        q_table.append([Paragraph(str(model_name), styles["SmallCell"]), Paragraph(str(row["Advantages"]), styles["SmallCell"]), Paragraph(str(row["Limitations"]), styles["SmallCell"])])
    q_tbl = Table(q_table, colWidths=[42*mm, 64*mm, 64*mm], repeatRows=1)
    q_tbl.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#17324D")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#CFD9E0")),("VALIGN",(0,0),(-1,-1),"TOP"),("FONTSIZE",(0,0),(-1,-1),7)]))
    story.append(q_tbl)
if tuning:
    story += [Paragraph("6. Bonus: Hyperparameter Tuning (GridSearchCV)", styles["SectionTitle"]), Paragraph(f"Random Forest was tuned using 3-fold cross-validation on the training split only. Best parameters: {tuning['best_parameters']}. Best mean CV F1-score: {tuning['best_mean_cv_f1']:.4f}. Held-out test F1-score after tuning: {tuning['test_f1_score']:.4f}. Grid-search time: {tuning['grid_search_training_time_seconds']:.2f} seconds.", styles["SmallBody"])]
story.append(Paragraph("7. Confusion Matrices", styles["SectionTitle"]))

for index, model_name in enumerate(results.index):
    safe = str(model_name).lower().replace(" ", "_").replace("(", "").replace(")", "")
    image_path = REPORTS / f"{safe}_confusion_matrix.png"
    if image_path.exists():
        story.append(KeepTogether([
            Paragraph(str(model_name), styles["Heading2"]),
            Image(str(image_path), width=125*mm, height=92*mm),
            Spacer(1, 2*mm)
        ]))
    if index in (1, 3):
        story.append(PageBreak())

story += [
    PageBreak(),
    Paragraph("8. Limitations and Responsible Use", styles["SectionTitle"]),
    Paragraph(
        "The target is based on survey self-report and is not a clinical diagnosis. The modeling sample "
        "is a fixed stratified subset of the cleaned dataset to keep KNN and SVM training feasible in a "
        "standard Colab runtime. Linear Regression is included because it is explicitly listed as a "
        "baseline in the assignment brief; it is a regressor adapted to binary evaluation by thresholding "
        "its output at 0.5, rather than a standard classification algorithm.",
        styles["SmallBody"]
    ),
    Paragraph("9. Conclusion", styles["SectionTitle"]),
    Paragraph(
        f"The pipeline completed preprocessing, trained six model variants, and evaluated them using "
        f"accuracy, precision, recall, and F1-score. {best} achieved the highest F1-score in this run. "
        "The accompanying CSV, classification reports, confusion matrices, and dataset audit provide "
        "the supporting evidence.",
        styles["SmallBody"]
    ),
    Paragraph(
        "Dataset source: https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease",
        styles["SmallBody"]
    )
]

output = REPORTS / "Task_02_Submission_Report.pdf"
doc = SimpleDocTemplate(
    str(output), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
    topMargin=17*mm, bottomMargin=22*mm,
    title="Devixo Task 02 — Machine Learning Model Comparison",
    author="Shahlal Jaffir"
)
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(f"PDF report created: {output}")
