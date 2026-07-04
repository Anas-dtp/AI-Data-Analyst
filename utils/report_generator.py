import tempfile
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
import pandas as pd
from typing import List, Dict, Any

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus.tableofcontents import TableOfContents


def _save_figs_to_images(figs: Dict[str, Any], tmpdir: str) -> Dict[str, str]:
    paths = {}
    for title, fig in (figs or {}).items():
        safe_name = title.replace(" ", "_")[:80]
        img_path = os.path.join(tmpdir, f"{safe_name}.png")
        try:
            fig.write_image(img_path, engine="kaleido")
            paths[title] = img_path
        except Exception:
            # skip if cannot render
            continue
    return paths


def _extract_feature_importances_from_pipeline(pipeline, X_full):
    """Attempt to extract feature importance array and feature names from a trained pipeline.

    Returns (feature_names_list, importances_array) or (None, None) if not available.
    """
    try:
        # try named step 'estimator' first, else last step
        estimator = None
        if hasattr(pipeline, 'named_steps') and 'estimator' in pipeline.named_steps:
            estimator = pipeline.named_steps['estimator']
        elif hasattr(pipeline, 'steps') and len(pipeline.steps) > 0:
            estimator = pipeline.steps[-1][1]

        fi = None
        import numpy as _np
        if estimator is not None and hasattr(estimator, 'feature_importances_'):
            fi = _np.array(estimator.feature_importances_)
        elif estimator is not None and hasattr(estimator, 'coef_'):
            coef = estimator.coef_
            if getattr(coef, 'ndim', 1) > 1:
                fi = _np.mean(_np.abs(coef), axis=0)
            else:
                fi = _np.abs(coef)

        if fi is None:
            return None, None

        # attempt to get feature names from the preprocessor
        feature_names = None
        try:
            pre = None
            if hasattr(pipeline, 'named_steps'):
                pre = pipeline.named_steps.get('preprocessor') or pipeline.named_steps.get('preprocessor')
            if pre is not None and hasattr(pre, 'get_feature_names_out'):
                try:
                    feature_names = list(pre.get_feature_names_out(X_full.columns))
                except Exception:
                    try:
                        feature_names = list(pre.get_feature_names_out())
                    except Exception:
                        feature_names = None
        except Exception:
            feature_names = None

        # fallback to dataframe columns if lengths match
        if feature_names is None:
            try:
                if len(fi) == X_full.shape[1]:
                    feature_names = list(X_full.columns)
            except Exception:
                feature_names = None

        if feature_names is None or len(feature_names) != len(fi):
            return None, None

        return feature_names, list(map(float, fi))
    except Exception:
        return None, None


def extract_feature_importances(pipeline, X_full):
    """Public wrapper around internal feature importances extractor.

    Returns (feature_names_list, importances_list) or (None, None).
    """
    return _extract_feature_importances_from_pipeline(pipeline, X_full)


def generate_report(path: str, df: pd.DataFrame, summary: str = "", cleaning_log: List[str] = None, figs: Dict[str, Any] = None, ai_insights: str = None, ml_results: Dict[str, Any] = None, fi_sort_desc: bool = True, include_fi_table_images: bool = False) -> str:
    """Create a polished PDF report using Platypus with TOC and sections.

    figs: mapping title -> plotly Figure
    """
    cleaning_log = cleaning_log or []
    figs = figs or {}
    tmpdir = tempfile.mkdtemp()
    chart_paths = _save_figs_to_images(figs, tmpdir)

    def _save_table_image(df_table: pd.DataFrame, img_path: str) -> bool:
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, max(1, 0.25 * len(df_table))))
            ax.axis('off')
            # build table
            table = ax.table(cellText=df_table.values, colLabels=df_table.columns, loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.2)
            plt.tight_layout()
            fig.savefig(img_path, bbox_inches='tight', dpi=150)
            plt.close(fig)
            return True
        except Exception:
            return False

    doc = SimpleDocTemplate(path, pagesize=A4, rightMargin=20 * mm, leftMargin=20 * mm, topMargin=20 * mm, bottomMargin=20 * mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CenterTitle", parent=styles["Title"], alignment=1, fontSize=28))
    styles.add(ParagraphStyle(name="TOCHeading", parent=styles["Heading1"], spaceAfter=12))

    story = []

    # Cover with a branded band
    story.append(Spacer(1, 30 * mm))
    # colored band as table
    band = Table([[Paragraph("InsightIQ", styles["CenterTitle"]) ]], colWidths=[170 * mm])
    band.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#3B82F6')), ('ALIGN', (0,0), (-1,-1), 'CENTER'), ('VALIGN', (0,0), (-1,-1), 'MIDDLE')]))
    story.append(band)
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph("AI Data Analyst — Executive Report", styles["Normal"]))
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph(f"Rows: {df.shape[0]} &nbsp;&nbsp;&nbsp; Columns: {df.shape[1]}", styles["Normal"]))
    from datetime import datetime
    story.append(Paragraph(f"Generated: {datetime.utcnow().isoformat()} UTC", styles["Normal"]))
    story.append(PageBreak())

    # Table of Contents
    story.append(Paragraph("Table of Contents", styles["TOCHeading"]))
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle(fontSize=12, name='TOCLevel1', leftIndent=20, firstLineIndent=-20, spaceBefore=5)]
    story.append(toc)
    story.append(PageBreak())

    # Executive Summary
    story.append(Paragraph("Executive Summary", styles["Heading1"]))
    story.append(Paragraph(summary or "No summary provided.", styles["Normal"]))
    story.append(PageBreak())

    # AI Insights
    if ai_insights:
        story.append(Paragraph("AI Insights", styles["Heading1"]))
        story.append(Paragraph(ai_insights, styles["Normal"]))
        story.append(PageBreak())

    # Dataset Overview
    story.append(Paragraph("Dataset Overview", styles["Heading1"]))
    story.append(Paragraph(f"Rows: {df.shape[0]}", styles["Normal"]))
    story.append(Paragraph(f"Columns: {df.shape[1]}", styles["Normal"]))
    story.append(PageBreak())

    # ML Results
    if ml_results:
        story.append(Paragraph("ML Results", styles["Heading1"]))
        best = ml_results.get("best_model") if isinstance(ml_results, dict) else None
        story.append(Paragraph(f"Best model: {best}", styles["Normal"]))
        # build table of model metrics
        results = ml_results.get("results") if isinstance(ml_results, dict) else None
        if results:
            table_data = [["Model", "Metric", "Value"]]
            for name, info in results.items():
                for k, v in info.items():
                    if k == "model":
                        continue
                    if isinstance(v, (int, float, str)):
                        table_data.append([name, k, str(v)])
            t = Table(table_data, hAlign='LEFT')
            t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3B82F6')), ('TEXTCOLOR', (0, 0), (-1, 0), colors.white), ('GRID', (0,0), (-1,-1), 0.5, colors.grey), ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold')]))
            story.append(t)
        story.append(PageBreak())

    # Feature importances: create separate pages with plot image and a sorted table per model
    try:
        results = ml_results.get("results") if isinstance(ml_results, dict) else None
        if results:
            story.append(Paragraph("Feature Importances", styles["Heading1"]))
            from reportlab.lib import colors as _colors
            import pandas as _pd
            for name, info in results.items():
                # attempt to extract from pipeline
                pipeline = info.get("model")
                feature_names, importances = _extract_feature_importances_from_pipeline(pipeline, df.drop(columns=[ml_results.get('target')]) if isinstance(df, _pd.DataFrame) and ml_results.get('target') in df.columns else df)
                if feature_names is None or importances is None:
                    # skip if we can't extract
                    continue

                story.append(Paragraph(f"Feature Importance — {name}", styles["Heading2"]))
                # include image if available
                key = f"Feature Importance — {name}"
                img_path = chart_paths.get(key)
                if img_path:
                    try:
                        story.append(Image(img_path, width=160 * mm, height=90 * mm))
                    except Exception:
                        pass

                # build sorted table (descending/ascending based on fi_sort_desc)
                try:
                    df_fi = _pd.DataFrame({"feature": feature_names, "importance": importances})
                    df_fi = df_fi.sort_values("importance", ascending=not fi_sort_desc).reset_index(drop=True)
                    # add rank
                    df_fi.insert(0, "rank", df_fi.index + 1)
                    table_data = [list(df_fi.columns)] + df_fi.values.tolist()
                    t = Table(table_data, hAlign='LEFT', colWidths=[15 * mm, 80 * mm, 40 * mm])
                    t.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3B82F6')),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                        ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
                        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
                        ('ALIGN', (0,0), (0,-1), 'CENTER')
                    ]))
                    story.append(Spacer(1, 4 * mm))
                    story.append(t)
                    # optionally create and include a rendered table image (full table)
                    if include_fi_table_images:
                        try:
                            safe_name = f"FI_table_{name}".replace(" ", "_")[:80]
                            img_path = os.path.join(tmpdir, f"{safe_name}.png")
                            ok = _save_table_image(df_fi, img_path)
                            if ok:
                                story.append(Spacer(1, 4 * mm))
                                story.append(Paragraph("Full feature-importance table", styles["Normal"]))
                                story.append(Image(img_path, width=160 * mm))
                        except Exception:
                            pass
                except Exception:
                    story.append(Paragraph("[Could not build feature importance table]", styles["Normal"]))

                story.append(PageBreak())
    except Exception:
        # be resilient: don't fail the whole report if FI pages break
        pass

    # Cleaning Log
    if cleaning_log:
        story.append(Paragraph("Cleaning Log", styles["Heading1"]))
        for item in cleaning_log:
            story.append(Paragraph(f"- {item}", styles["Normal"]))
        story.append(PageBreak())

    # Charts
    if chart_paths:
        story.append(Paragraph("Charts", styles["Heading1"]))
        for title, img_path in chart_paths.items():
            story.append(Paragraph(title, styles["Heading2"]))
            try:
                story.append(Image(img_path, width=160 * mm, height=90 * mm))
            except Exception:
                story.append(Paragraph("[Could not render chart image]", styles["Normal"]))
            story.append(Spacer(1, 6 * mm))
        story.append(PageBreak())

    doc.build(story)
    return path
