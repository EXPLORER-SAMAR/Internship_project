# 🦠 COVID-19 Early Case Trend Analysis & Recovery Insights

A complete, production-ready data analysis system for understanding COVID-19 infection patterns, demographics, and recovery trends.

---

## 📁 Project Structure

```
samarjit project/
│
├── generate_dataset.py      # Generates synthetic COVID-19 patient data
├── covid_analysis.py         # Full analysis pipeline (7 steps)
├── dashboard.py              # Interactive Streamlit dashboard
├── requirements.txt          # Python dependencies
├── README.md                 # This file
│
├── covid19_patient_data.csv  # Generated dataset (after running step 1)
└── plots/                    # Saved visualizations (after running step 2)
    ├── summary_dashboard.png
    ├── recovery_comparison.png
    ├── correlation_heatmap.png
    └── ml_predictions.png
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the Dataset
```bash
python generate_dataset.py
```

### 3. Run the Full Analysis
```bash
python covid_analysis.py
```

### 4. Launch the Interactive Dashboard
```bash
streamlit run dashboard.py
```

---

## 📊 Features

| Module | Description |
|--------|-------------|
| **Data Preprocessing** | Missing value handling, date conversion, feature engineering |
| **Exploratory Data Analysis** | Age, gender, region, infection reason statistics |
| **Visualization** | 6 chart types: bar, histogram, pie, box, line, heatmap |
| **Recovery Analysis** | Recovery time by age group, gender, and region |
| **Correlation Analysis** | Heatmap of age, contacts, infection order vs recovery |
| **Machine Learning** | Linear Regression to predict recovery days (R² score) |
| **Streamlit Dashboard** | Interactive filters, live charts, ML predictor |

---

## 🧰 Tech Stack

- **Python 3.x**
- **Pandas & NumPy** — data manipulation
- **Matplotlib & Seaborn** — visualization
- **Scikit-learn** — Linear Regression
- **Streamlit** — interactive dashboard

---

## 📄 Dataset Columns

| Column | Description |
|--------|-------------|
| `id` | Unique patient identifier |
| `sex` | Gender (male/female) |
| `birth_year` | Year of birth |
| `country` | Patient's country |
| `region` | Region / city |
| `group` | Cluster / group info |
| `infection_reason` | Cause of infection |
| `infection_order` | Order of infection chain |
| `infected_by` | ID of infecting patient |
| `contact_number` | Number of contacts |
| `confirmed_date` | Date of case confirmation |
| `released_date` | Date of recovery |
| `deceased_date` | Date of death |
| `state` | Current status (released / isolated / deceased) |

---

*Built for health authorities to understand infection patterns and recovery behavior.*
