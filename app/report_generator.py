
import streamlit as st
import pandas as pd
import sys
import hashlib
import html
from pathlib import Path
from io import BytesIO
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_manager import get_dataset, get_dataset_name

# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("📄 Professional Analytics Report Generator")
st.caption(
    "Generate downloadable PDF reports with business performance "
    "metrics, analysis and actionable insights."
)

# --------------------------------------------------
# SHARED DATASET
# --------------------------------------------------

df = get_dataset()

if df is None:
    st.warning(
        "No dataset available. Upload a CSV or Excel file "
        "on the Home page first."
    )
    st.stop()

st.success(f"Connected Dataset: {get_dataset_name()}")

# --------------------------------------------------
# DATASET IDENTIFICATION
# --------------------------------------------------

file_id = hashlib.sha256(
    pd.util.hash_pandas_object(df, index=True).values.tobytes()
).hexdigest()

if st.session_state.get("report_file_id") != file_id:
    st.session_state.report_file_id = file_id
    st.session_state.generated_pdf = None

# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

report_df = df.copy()

for column in ["Sales", "Profit", "Quantity", "Discount"]:
    if column in report_df.columns:
        report_df[column] = pd.to_numeric(
            report_df[column], errors="coerce"
        )

if "Order Date" in report_df.columns:
    report_df["Order Date"] = pd.to_datetime(
        report_df["Order Date"], errors="coerce"
    )

# --------------------------------------------------
# REPORT METRICS
# --------------------------------------------------

total_records = len(report_df)
total_columns = len(report_df.columns)
missing_values = int(report_df.isnull().sum().sum())
duplicate_rows = int(report_df.duplicated().sum())

total_sales = (
    report_df["Sales"].sum()
    if "Sales" in report_df.columns else 0
)

total_profit = (
    report_df["Profit"].sum()
    if "Profit" in report_df.columns else 0
)

total_orders = (
    report_df["Order ID"].nunique()
    if "Order ID" in report_df.columns else total_records
)

total_customers = (
    report_df["Customer ID"].nunique()
    if "Customer ID" in report_df.columns else 0
)

profit_margin = (
    total_profit / total_sales * 100
    if total_sales != 0 else 0
)

# --------------------------------------------------
# REPORT PREVIEW
# --------------------------------------------------

st.subheader("📊 Report Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"${total_sales:,.2f}")
col2.metric("Total Profit", f"${total_profit:,.2f}")
col3.metric("Total Orders", f"{total_orders:,}")
col4.metric("Profit Margin", f"{profit_margin:.2f}%")

col5, col6, col7 = st.columns(3)

col5.metric("Customers", f"{total_customers:,}")
col6.metric("Missing Values", f"{missing_values:,}")
col7.metric("Duplicate Rows", f"{duplicate_rows:,}")

st.divider()

# --------------------------------------------------
# REPORT CONFIGURATION
# --------------------------------------------------

st.subheader("⚙️ Report Configuration")

report_title = st.text_input(
    "Report Title",
    value="Business Analytics Report"
)

include_dataset = st.checkbox(
    "Include Dataset Overview",
    value=True
)

include_financial = st.checkbox(
    "Include Financial Analysis",
    value=True
)

include_category = st.checkbox(
    "Include Category Analysis",
    value=True
)

include_region = st.checkbox(
    "Include Regional Analysis",
    value=True
)

include_insights = st.checkbox(
    "Include Business Insights",
    value=True
)

# --------------------------------------------------
# PDF GENERATION FUNCTION
# --------------------------------------------------

def create_pdf_report(data, title, sections):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=48,
        bottomMargin=48
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontSize=23,
        leading=29,
        textColor=colors.HexColor("#312E81"),
        alignment=TA_CENTER,
        spaceAfter=12
    ))

    styles.add(ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#4338CA"),
        spaceBefore=14,
        spaceAfter=9
    ))

    styles.add(ParagraphStyle(
        name="ReportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        spaceAfter=7
    ))

    elements = []

    # --------------------------------------------------
    # COVER / TITLE
    # --------------------------------------------------

    safe_title = html.escape(title)

    elements.append(
        Paragraph(safe_title, styles["ReportTitle"])
    )

    elements.append(
        Paragraph(
            "AI-Powered Data Analytics Platform",
            styles["Heading3"]
        )
    )

    elements.append(
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            styles["ReportBody"]
        )
    )

    elements.append(Spacer(1, 0.2 * inch))

    elements.append(
        Paragraph(
            f"Dataset: {html.escape(str(get_dataset_name()))}",
            styles["ReportBody"]
        )
    )

    # --------------------------------------------------
    # REUSABLE TABLE FUNCTION
    # --------------------------------------------------

    def make_table(table_data, widths=None):

        table = Table(
            table_data,
            colWidths=widths,
            repeatRows=1
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#312E81")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.4,
             colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white,
                colors.HexColor("#F1F5F9")
            ]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
        ]))

        return table

    # --------------------------------------------------
    # DATASET OVERVIEW
    # --------------------------------------------------

    if sections["dataset"]:

        elements.append(
            Paragraph(
                "1. Dataset Overview",
                styles["SectionHeading"]
            )
        )

        overview_data = [
            ["Metric", "Value"],
            ["Total Records", f"{len(data):,}"],
            ["Total Columns", f"{len(data.columns):,}"],
            ["Missing Values", f"{int(data.isnull().sum().sum()):,}"],
            ["Duplicate Rows", f"{int(data.duplicated().sum()):,}"]
        ]

        elements.append(
            make_table(overview_data, [245, 245])
        )

    # --------------------------------------------------
    # FINANCIAL ANALYSIS
    # --------------------------------------------------

    if sections["financial"]:

        elements.append(
            Paragraph(
                "2. Financial Performance",
                styles["SectionHeading"]
            )
        )

        financial_data = [["Metric", "Value"]]

        if "Sales" in data.columns:
            sales = pd.to_numeric(
                data["Sales"], errors="coerce"
            ).sum()

            financial_data.append([
                "Total Sales", f"${sales:,.2f}"
            ])

        if "Profit" in data.columns:
            profit = pd.to_numeric(
                data["Profit"], errors="coerce"
            ).sum()

            financial_data.append([
                "Total Profit", f"${profit:,.2f}"
            ])

        if "Sales" in data.columns and "Profit" in data.columns:
            margin = profit / sales * 100 if sales != 0 else 0

            financial_data.append([
                "Profit Margin", f"{margin:.2f}%"
            ])

        if "Order ID" in data.columns:
            financial_data.append([
                "Unique Orders",
                f"{data['Order ID'].nunique():,}"
            ])

        elements.append(
            make_table(financial_data, [245, 245])
        )

    # --------------------------------------------------
    # CATEGORY ANALYSIS
    # --------------------------------------------------

    if sections["category"] and (
        "Category" in data.columns and "Sales" in data.columns
    ):

        elements.append(
            Paragraph(
                "3. Category Performance",
                styles["SectionHeading"]
            )
        )

        category_data = data.copy()

        category_data["Sales"] = pd.to_numeric(
            category_data["Sales"], errors="coerce"
        )

        aggregation = {
            "Sales": ("Sales", "sum")
        }

        if "Profit" in data.columns:
            category_data["Profit"] = pd.to_numeric(
                category_data["Profit"], errors="coerce"
            )
            aggregation["Profit"] = ("Profit", "sum")

        category_summary = (
            category_data.groupby("Category")
            .agg(**aggregation)
            .reset_index()
            .sort_values("Sales", ascending=False)
        )

        category_table = [["Category", "Sales", "Profit"]]

        for _, row in category_summary.iterrows():
            category_table.append([
                html.escape(str(row["Category"])),
                f"${row['Sales']:,.2f}",
                f"${row['Profit']:,.2f}"
                if "Profit" in category_summary.columns else "N/A"
            ])

        elements.append(
            make_table(category_table, [145, 170, 170])
        )

        if not category_summary.empty:
            best_category = html.escape(
                str(category_summary.iloc[0]["Category"])
            )

            elements.append(Spacer(1, 8))

            elements.append(
                Paragraph(
                    f"Top sales category: <b>{best_category}</b>.",
                    styles["ReportBody"]
                )
            )

    # --------------------------------------------------
    # REGIONAL ANALYSIS
    # --------------------------------------------------

    if sections["region"] and (
        "Region" in data.columns and "Sales" in data.columns
    ):

        elements.append(
            Paragraph(
                "4. Regional Performance",
                styles["SectionHeading"]
            )
        )

        region_data = data.copy()

        region_data["Sales"] = pd.to_numeric(
            region_data["Sales"], errors="coerce"
        )

        region_aggregation = {
            "Sales": ("Sales", "sum")
        }

        if "Profit" in data.columns:
            region_data["Profit"] = pd.to_numeric(
                region_data["Profit"], errors="coerce"
            )
            region_aggregation["Profit"] = ("Profit", "sum")

        region_summary = (
            region_data.groupby("Region")
            .agg(**region_aggregation)
            .reset_index()
            .sort_values("Sales", ascending=False)
        )

        region_table = [["Region", "Sales", "Profit"]]

        for _, row in region_summary.iterrows():
            region_table.append([
                html.escape(str(row["Region"])),
                f"${row['Sales']:,.2f}",
                f"${row['Profit']:,.2f}"
                if "Profit" in region_summary.columns else "N/A"
            ])

        elements.append(
            make_table(region_table, [145, 170, 170])
        )

    # --------------------------------------------------
    # BUSINESS INSIGHTS
    # --------------------------------------------------

    if sections["insights"]:

        elements.append(
            Paragraph(
                "5. Business Insights",
                styles["SectionHeading"]
            )
        )

        insights = []

        if "Category" in data.columns and "Sales" in data.columns:
            category_sales = (
                data.groupby("Category")["Sales"].sum()
            )

            if not category_sales.empty:
                insights.append(
                    f"Highest-selling category: "
                    f"{html.escape(str(category_sales.idxmax()))}."
                )

        if "Region" in data.columns and "Sales" in data.columns:
            region_sales = (
                data.groupby("Region")["Sales"].sum()
            )

            if not region_sales.empty:
                insights.append(
                    f"Highest-performing region by sales: "
                    f"{html.escape(str(region_sales.idxmax()))}."
                )

        if "Sales" in data.columns and "Profit" in data.columns:
            sales = pd.to_numeric(
                data["Sales"], errors="coerce"
            ).sum()

            profit = pd.to_numeric(
                data["Profit"], errors="coerce"
            ).sum()

            margin = profit / sales * 100 if sales != 0 else 0

            insights.append(
                f"Overall profit margin: {margin:.2f}%."
            )

        if insights:
            for insight in insights:
                elements.append(
                    Paragraph(
                        f"• {insight}",
                        styles["ReportBody"]
                    )
                )
        else:
            elements.append(
                Paragraph(
                    "Insufficient data to generate business insights.",
                    styles["ReportBody"]
                )
            )

    # --------------------------------------------------
    # REPORT FOOTER
    # --------------------------------------------------

    elements.append(Spacer(1, 0.3 * inch))

    elements.append(
        Paragraph("End of Report", styles["Heading2"])
    )

    elements.append(
        Paragraph(
            "Generated by AI-Powered Data Analytics Platform.",
            styles["ReportBody"]
        )
    )

    document.build(elements)

    buffer.seek(0)

    return buffer.getvalue()


# --------------------------------------------------
# REPORT PREVIEW
# --------------------------------------------------

st.divider()
st.subheader("📋 Dataset Preview")

st.dataframe(
    report_df.head(10),
    use_container_width=True,
    hide_index=True
)

st.caption(
    f"Your report will be generated from {len(report_df):,} dataset records."
)

# --------------------------------------------------
# GENERATE REPORT
# --------------------------------------------------

st.divider()
st.subheader("📄 Generate PDF Report")

if st.button(
    "📄 Generate Professional PDF",
    type="primary",
    use_container_width=True
):

    if not report_title.strip():
        st.warning("Please enter a report title.")

    else:
        sections = {
            "dataset": include_dataset,
            "financial": include_financial,
            "category": include_category,
            "region": include_region,
            "insights": include_insights
        }

        try:
            with st.spinner("Creating your professional PDF report..."):

                pdf_file = create_pdf_report(
                    report_df,
                    report_title,
                    sections
                )

            st.session_state.generated_pdf = pdf_file

            st.success("Your professional PDF report is ready!")

        except Exception as e:
            st.error(f"Unable to generate report: {e}")

# --------------------------------------------------
# DOWNLOAD REPORT
# --------------------------------------------------

if st.session_state.get("generated_pdf"):

    st.download_button(
        label="⬇️ Download Professional PDF Report",
        data=st.session_state.generated_pdf,
        file_name="Business_Analytics_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Powered Data Analytics Platform | "
    "PDF Reporting · ReportLab · Pandas · Streamlit"
)
