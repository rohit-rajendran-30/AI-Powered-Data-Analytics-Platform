# AI-Powered Data Analytics Platform

An intelligent, interactive data analytics platform built with **Python and Streamlit**, combining business intelligence, machine learning, predictive analytics, and Google Gemini AI to help users explore datasets and generate actionable insights.

## 🚀 Project Overview

The AI-Powered Data Analytics Platform is designed to simplify data analysis for beginners, analysts, and business users.

Users can upload datasets, explore data, clean and preprocess information, train machine learning models, make predictions, detect anomalies, and interact with their datasets using AI.

The platform brings multiple data analytics and AI capabilities together in one workspace.

## ✨ Key Features

### 📊 Business Intelligence & Data Analytics
- Dataset Explorer
- Overview Dashboard
- AI-Powered Data Insights
- AI Data Visualization
- Automated Data Cleaning
- Report Generator

### 🤖 Artificial Intelligence
- AI Data Assistant
- AI Business Recommendations
- AI-Powered Anomaly Detection
- AI Dataset Chat

### 🧠 Machine Learning
- AutoML Model Training
- ML Model Comparison
- Model Prediction Playground
- Customer Segmentation
- Sales Forecasting
- Smart Data Preprocessing

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning |
| Plotly | Interactive visualizations |
| Google Gemini AI | AI-powered analysis and recommendations |
| PostgreSQL | Database and SQL analytics |
| Power BI | Business intelligence dashboards |
| ReportLab | PDF report generation |

## 🧠 Machine Learning Models

The platform supports classification and regression tasks using:

- Logistic Regression
- Linear Regression
- Decision Tree
- Random Forest
- Gradient Boosting

It also provides model evaluation metrics, training time comparisons, feature importance, and prediction capabilities.

## 📈 Project Capabilities

- Upload and explore datasets.
- Identify missing values and duplicate records.
- Perform automated data cleaning.
- Prepare data for machine learning.
- Generate interactive charts and visualizations.
- Forecast future sales trends.
- Segment customers using clustering.
- Train and compare machine learning models.
- Detect unusual data patterns.
- Generate AI-powered business insights.
- Ask natural-language questions about datasets.
- Export analytical reports.

## 🖥️ Application Screenshots

### Dashboard
![Superstore Dashboard](screenshots/Dashboard/Superstore_Dashboard.png)

*Power BI dashboard included in the project.*

## 📂 Project Structure

```text
AI-Powered-Data-Analytics-Platform/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── Home.py
│   └── pages/
│       ├── 0_Dashboard.py
│       ├── 1_Dataset_Explorer.py
│       ├── 2_Sales_Forecasting.py
│       ├── 3_Customer_Segmentation.py
│       ├── 4_AI_Data_Assistant.py
│       ├── 5_Overview_Dashboard.py
│       ├── 6_Report_Generator.py
│       ├── 7_AI_Business_Recommendations.py
│       ├── 8_AI_Anomaly_Detection.py
│       ├── 9_ML_Model_Comparison.py
│       ├── 10_Model_Prediction_Playground.py
│       ├── 11_Automated_Data_Cleaning.py
│       ├── 12_AI_Data_Visualization.py
│       ├── 13_AI_Data_Insights.py
│       ├── 14_AI_Dataset_Chat.py
│       ├── 15_Smart_Data_Preprocessing.py
│       └── 16_AutoML_Model_Training.py
│
├── src/
│   ├── dataset_manager.py
│   └── ui.py
│
├── sql/
│   └── 01_sales_performance_analysis.sql
│
├── powerbi/
│   └── Superstore_Sales_Analytics_Dashboard.pbix
│
├── screenshots/
│   └── Dashboard/
│       └── Superstore_Dashboard.png
│
├── .gitignore
├── README.md
├── apply_ui_to_pages.py
└── setup_navigation.py
```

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

Create a file named `secrets.toml` inside the `.streamlit` folder.

Add your Gemini API key:

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

Get an API key from [Google AI Studio](https://aistudio.google.com/).

**Important:** Never upload your API key or `secrets.toml` file to GitHub.

### 7. Run the Application

```bash
streamlit run app/Home.py
```

Open the local URL displayed in your terminal to access the application.

## 📊 Sample Dataset

The project has been tested using the **Sample Superstore** dataset.

- Records: 9,994
- Period: 2014–2017
- Format: CSV

Users can also upload their own datasets for analysis.

## 🎯 Project Objectives

- Make data analytics more accessible.
- Combine traditional business intelligence with AI.
- Simplify machine learning workflows.
- Generate meaningful insights from datasets.
- Provide an interactive analytics workspace.

## 👨‍💻 Author

**Rohit R**

B.E. Computer Science and Engineering

Aspiring Data Analyst | Python | SQL | Machine Learning | Power BI | AI

## 🔗 GitHub Repository

[AI-Powered Data Analytics Platform](https://github.com/rohit-rajendran-30/AI-Powered-Data-Analytics-Platform)
