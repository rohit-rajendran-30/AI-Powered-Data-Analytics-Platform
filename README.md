# AI-Powered Data Analytics Platform

An interactive data analytics platform built with **Python and Streamlit**, combining business intelligence, data preparation, machine learning, anomaly detection, and Google Gemini AI in one workspace.

Users can upload datasets, explore business performance, clean data, train machine learning models, generate predictions, detect anomalies, and create professional PDF reports.

## 🚀 Project Overview

The AI-Powered Data Analytics Platform is designed for beginners, data analysts, and business users who want to perform data analysis and machine learning without switching between multiple tools.

The application brings eight major capabilities together in a single interface, using a shared dataset workspace.

## ✨ Key Features

### 1. 🏠 Home
- Application landing page.
- Dataset upload and overview.
- Key dataset information and summary.

### 2. 📊 Data Workspace
- Dataset overview and exploration.
- Data preview and statistical summaries.
- Interactive visualizations.
- Bar, line, scatter, histogram, box, pie, and heatmap charts.
- Data filtering and export options.

### 3. 🧹 Data Preparation
- Automated data quality analysis.
- Missing-value handling.
- Duplicate record removal.
- Date conversion.
- Feature selection.
- Train/test splitting.
- Missing-value imputation, encoding, scaling, and outlier handling.

### 4. 📈 Business Analytics
- Business performance dashboard.
- Sales forecasting.
- Customer segmentation using K-Means clustering.
- AI-powered business recommendations.
- Category, regional, and sales trend analysis.

### 5. 🤖 AI Assistant
- Ask questions about data using natural language.
- Chat with uploaded datasets.
- Generate AI-powered business insights.
- Gemini-powered analysis and recommendations.

### 6. 🧠 ML Studio
- Automated machine learning model training.
- Classification and regression workflows.
- Model comparison and evaluation.
- Feature importance analysis.
- Prediction playground.
- Prediction history and CSV export.

### 7. 🔍 Anomaly Detection
- Detect unusual data patterns using Isolation Forest.
- Select numerical features.
- Configure anomaly detection sensitivity.
- Visualize detected anomalies.
- Export anomaly results.
- Generate AI explanations.

### 8. 📄 Report Generator
- Dataset and business KPI summaries.
- Configurable report sections.
- Category and regional analysis.
- Business insights.
- Professional PDF report generation and download.

## 🖥️ Application Screenshots

### Home
![Home](screenshots/Home.png)

### Data Workspace
![Data Workspace](screenshots/Data_Workspace.png)

### Data Preparation
![Data Preparation](screenshots/Data_Preparation.png)

### Business Analytics
![Business Analytics](screenshots/Business_Analytics.png)

### AI Assistant
![AI Assistant](screenshots/AI_Assistant.png)

### ML Studio
![ML Studio](screenshots/Model_Comparison.png)

### Anomaly Detection
![Anomaly Detection](screenshots/Anomaly_Detection.png)

### Report Generator
![Report Generator](screenshots/Report_Generator.png)

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning and preprocessing |
| Plotly | Interactive visualizations |
| Google Gemini AI | AI-powered insights and recommendations |
| ReportLab | PDF report generation |
| OpenPyXL | Excel export support |

## 🧠 Machine Learning Capabilities

The platform supports:

- Classification and regression model training.
- Model performance comparison.
- Accuracy and other evaluation metrics, depending on the task.
- Feature importance analysis.
- Prediction using trained models.
- Customer segmentation with K-Means.
- Sales forecasting using Linear Regression.
- Anomaly detection using Isolation Forest.

## 📂 Project Structure

```text
AI-Powered-Data-Analytics-Platform/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── Home.py
│   ├── data_workspace.py
│   ├── data_preparation.py
│   ├── business_analytics.py
│   ├── ai_assistant.py
│   ├── ml_studio.py
│   ├── anomaly_detection.py
│   ├── report_generator.py
│   └── pages/
│       └── 0_Dashboard.py
│
├── src/
│   ├── dataset_manager.py
│   └── ui.py
│
├── screenshots/
│   ├── Home.png
│   ├── Data_Workspace.png
│   ├── Data_Preparation.png
│   ├── Business_Analytics.png
│   ├── AI_Assistant.png
│   ├── Model_Comparison.png
│   ├── Anomaly_Detection.png
│   └── Report_Generator.png
│
├── .gitignore
└── README.md
```

Original feature pages and local backup files are retained separately and are not part of the main eight-page navigation.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rohit-rajendran-30/AI-Powered-Data-Analytics-Platform.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Powered-Data-Analytics-Platform
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install streamlit pandas numpy scikit-learn plotly google-genai reportlab openpyxl
```

### 6. Configure Gemini API

Create a `.streamlit` folder if it does not already exist.

Inside it, create a file named `secrets.toml`:

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

Get an API key from [Google AI Studio](https://aistudio.google.com/).

**Important:** Never upload your API key or `secrets.toml` file to GitHub.

### 7. Run the Application

```bash
streamlit run app/Home.py
```

Open the local URL displayed in your terminal.

## 📊 Sample Dataset

The platform has been tested using the **Sample Superstore** dataset.

- Records: 9,994
- Period: 2014–2017
- Format: CSV

Users can upload their own datasets for analysis.

## 🎯 Project Objectives

- Make data analytics accessible through an interactive application.
- Combine business intelligence with artificial intelligence.
- Simplify machine learning workflows.
- Generate meaningful insights from uploaded datasets.
- Provide a unified workspace for data analysis and reporting.

## 👨‍💻 Author

**Rohit R**

B.E. Computer Science and Engineering

Aspiring Data Analyst | Python | SQL | Machine Learning | Power BI | AI

## 🔗 GitHub Repository

[AI-Powered Data Analytics Platform](https://github.com/rohit-rajendran-30/AI-Powered-Data-Analytics-Platform)
