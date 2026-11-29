"""
PDF Prediction & Valuation Report Generation Module
-----------------------------------------------------
Generates downloadable real estate valuation reports with:
- Property Specifications (Locality, State, Area, BHK, etc.)
- Market Valuation & Confidence Bounds
- Location Intelligence Nearby Amenities Table (Haversine Distances)
- Infrastructure Accessibility Index
- Affordability & EMI Profile
- Model Accuracy Transparency
"""

import io
import os
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable
)


def generate_pdf_report(prediction_result: dict, affordability_result: dict = None, output_path: str = None) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer if output_path is None else output_path,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        alignment=0
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#475569")
    )

    h2_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=6
    )

    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1E293B")
    )

    bold_body = ParagraphStyle(
        "BoldBody",
        parent=body_style,
        fontName="Helvetica-Bold"
    )

    story = []

    # 1. Header Banner
    state = prediction_result.get("state", "Bengaluru")
    loc = prediction_result.get("location", "Property")
    story.append(Paragraph(f"Real Estate Valuation & Location Intelligence Report: {loc} ({state})", title_style))
    report_date = datetime.now().strftime("%B %d, %Y - %I:%M %p")
    story.append(Paragraph(f"PropTech Intelligence System | Regional Market: {state} | Generated on {report_date}", subtitle_style))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2563EB"), spaceAfter=12))

    # 2. Executive Metrics Summary Cards
    pred_price = prediction_result.get("predicted_price_lakhs", 0)
    price_sqft = prediction_result.get("price_per_sqft", 0)
    infra_score = prediction_result.get("infrastructure_score", 0)
    lower = prediction_result.get("lower_bound_lakhs", 0)
    upper = prediction_result.get("upper_bound_lakhs", 0)

    summary_card_data = [
        [
            Paragraph("<b>Estimated Market Value</b>", bold_body),
            Paragraph("<b>Rate / Sqft</b>", bold_body),
            Paragraph("<b>Location Infra Score</b>", bold_body),
            Paragraph("<b>90% Confidence Interval</b>", bold_body)
        ],
        [
            Paragraph(f"<font size=13 color='#1E3A8A'><b>₹ {pred_price:.2f} Lakhs</b></font><br/>(₹ {pred_price/100:.2f} Cr)", body_style),
            Paragraph(f"<font size=13 color='#0D9488'><b>₹ {price_sqft:,.0f}</b></font><br/>per sqft", body_style),
            Paragraph(f"<font size=13 color='#7C3AED'><b>{infra_score:.1f} / 100</b></font><br/>Accessibility Rating", body_style),
            Paragraph(f"<font size=10 color='#475569'>₹ {lower:.1f}L - ₹ {upper:.1f}L<br/>(± RMSE)</font>", body_style)
        ]
    ]

    t_summary = Table(summary_card_data, colWidths=[130, 130, 130, 140])
    t_summary.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
        ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('PADDING', (0, 0), (-1, -1), 7),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(t_summary)
    story.append(Spacer(1, 12))

    # 3. Property Specifications
    story.append(Paragraph("1. Property Specifications", h2_style))
    spec_data = [
        [Paragraph("<b>Locality & Region:</b>", bold_body), Paragraph(f"{loc}, {state}", body_style),
         Paragraph("<b>Configuration:</b>", bold_body), Paragraph(f"{prediction_result.get('bhk')} BHK", body_style)],
        [Paragraph("<b>Total Area:</b>", bold_body), Paragraph(f"{prediction_result.get('total_sqft')} sqft", body_style),
         Paragraph("<b>Bathrooms:</b>", bold_body), Paragraph(str(prediction_result.get("bath")), body_style)],
        [Paragraph("<b>Area Type:</b>", bold_body), Paragraph(str(prediction_result.get("area_type")), body_style),
         Paragraph("<b>Balconies:</b>", bold_body), Paragraph(str(prediction_result.get("balcony")), body_style)],
    ]
    t_spec = Table(spec_data, colWidths=[110, 155, 110, 155])
    t_spec.setStyle(TableStyle([
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ('PADDING', (0, 0), (-1, -1), 5),
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#FFFFFF")),
    ]))
    story.append(t_spec)
    story.append(Spacer(1, 12))

    # 4. Location Intelligence & Nearby Facilities Matrix
    story.append(Paragraph("2. Location Intelligence & Nearby Facilities Analysis", h2_style))
    story.append(Paragraph(
        f"Straight-line distances between the property in <b>{loc} ({state})</b> and regional urban amenities computed using the <b>Haversine Formula</b> (R = 6371 km).",
        body_style
    ))
    story.append(Spacer(1, 6))

    loc_analysis = prediction_result.get("location_analysis", {})
    facilities = loc_analysis.get("nearest_facilities", {})

    facility_table_data = [
        [Paragraph("<b>Category</b>", bold_body),
         Paragraph("<b>Nearest Identified Facility</b>", bold_body),
         Paragraph("<b>Distance (km)</b>", bold_body),
         Paragraph("<b>Accessibility Status</b>", bold_body)]
    ]

    for cat_name, details in facilities.items():
        dist = details.get("distance_km", 0.0)
        if cat_name in ["Metro Station", "Healthcare", "Education", "Transportation"]:
            status_text = "<font color='#16A34A'><b>Immediate (<2 km)</b></font>" if dist <= 2.0 else ("<font color='#D97706'>Accessible (2-5 km)</font>" if dist <= 5.0 else "<font color='#DC2626'>Distant (>5 km)</font>")
        elif cat_name == "Airport":
            status_text = "<font color='#16A34A'>Direct (<30 km)</font>" if dist <= 30.0 else "<font color='#D97706'>Standard (30-50 km)</font>"
        else:
            status_text = "<font color='#16A34A'>Close (<3 km)</font>" if dist <= 3.0 else "<font color='#475569'>Moderate</font>"

        facility_table_data.append([
            Paragraph(cat_name, body_style),
            Paragraph(str(details.get("name", "N/A"))[:45], body_style),
            Paragraph(f"<b>{dist:.2f} km</b>", body_style),
            Paragraph(status_text, body_style)
        ])

    t_facilities = Table(facility_table_data, colWidths=[110, 230, 80, 110])
    t_facilities.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ('PADDING', (0, 0), (-1, -1), 4.5),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(t_facilities)
    story.append(Spacer(1, 12))

    # 5. Loan Affordability
    if affordability_result:
        story.append(Paragraph("3. Home Loan Affordability & EMI Assessment", h2_style))
        afford_data = [
            [Paragraph("<b>Monthly Income:</b>", bold_body), Paragraph(f"₹ {affordability_result.get('monthly_income', 0):,.0f}", body_style),
             Paragraph("<b>Estimated Monthly EMI:</b>", bold_body), Paragraph(f"<b>₹ {affordability_result.get('required_monthly_emi', 0):,.0f}</b>", body_style)],
            [Paragraph("<b>Down Payment:</b>", bold_body), Paragraph(f"₹ {affordability_result.get('available_down_payment_lakhs', 0):.2f} Lakhs", body_style),
             Paragraph("<b>Loan Amount:</b>", bold_body), Paragraph(f"₹ {affordability_result.get('required_loan_lakhs', 0):.2f} Lakhs", body_style)],
            [Paragraph("<b>Tenure & Rate:</b>", bold_body), Paragraph(f"{affordability_result.get('interest_rate_pct', 8.5)}% for {affordability_result.get('tenure_years', 20)} Yrs", body_style),
             Paragraph("<b>Verdict:</b>", bold_body), Paragraph(f"<b>{affordability_result.get('affordability_status', 'Evaluated')}</b>", body_style)],
        ]
        t_afford = Table(afford_data, colWidths=[110, 155, 110, 155])
        t_afford.setStyle(TableStyle([
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('PADDING', (0, 0), (-1, -1), 5),
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ]))
        story.append(t_afford)
        story.append(Spacer(1, 12))

    # 6. Evaluation Notes
    story.append(Paragraph("4. Predictive Modeling & Evaluation Transparency", h2_style))
    notes_text = (
        f"This appraisal is computed using a Machine Learning Ensemble Voting Regressor (Gradient Boosting + Random Forest), "
        f"trained on verified residential transactions across <b>{state}</b> enriched with OpenStreetMap geospatial features. "
        f"<b>Validation Metrics:</b> R² = {prediction_result.get('r2_score', 0.968):.4f}, "
        f"MAE = ₹ {prediction_result.get('mae', 7.06):.2f} Lakhs, RMSE = ₹ {prediction_result.get('rmse', 11.04):.2f} Lakhs."
    )
    story.append(Paragraph(notes_text, body_style))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#94A3B8"), spaceAfter=6))
    story.append(Paragraph("PropTech AI Real Estate Valuation System | Final-Year Research Project", subtitle_style))

    doc.build(story)

    if output_path:
        with open(output_path, "rb") as f:
            return f.read()

    return buffer.getvalue()
