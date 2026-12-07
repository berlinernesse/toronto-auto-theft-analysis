# Toronto Auto Theft Analysis

### Exploratory Data Analysis | Python | Data Visualization

An exploratory data analysis (EDA) project examining auto theft incidents in Toronto using publicly available Toronto Police Service crime data.

The project aims to identify patterns, explore distributions, and communicate insights through statistical analysis and data visualizations.

## Project Overview

Auto theft is a public safety concern in Toronto. Understanding how reported incidents vary over time and across geographic areas can help reveal meaningful patterns in crime data.

This project uses Python to explore Toronto auto theft statistics and present the findings through visualizations and descriptive analysis.

### Objectives

- Explore the structure and characteristics of the dataset.
- Identify patterns in reported auto theft incidents.
- Analyze relevant numerical and categorical variables.
- Create visualizations to communicate trends and distributions.
- Interpret the results and document key observations.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data exploration and statistical analysis |
| Pandas | Data manipulation and exploration |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| Spyder | Python development environment |

## Project Structure

```text
toronto-auto-theft-analysis/
├── data_exploration/Auto_Theft_Exploration.py
├── reports/Auto_Theft_Exploration_Report.docx
├── charts/
├── datasets/
├── results/
├── .gitignore
└── README.md
```

**Directory descriptions**

- `data_exploration/Auto_Theft_Exploration.py` — Main Python analysis script.
- `reports/Auto_Theft_Exploration_Report.docx` — Written project report.
- `charts/` — Generated data visualizations.
- `datasets/` — Data files used in the analysis.
- `results/` — Additional analysis outputs.

## Methodology

### 1. Data Exploration

Inspect the dataset's structure, variable types, descriptive statistics, and overall data quality.

### 2. Data Preparation

Review the dataset for missing values, inconsistencies, and any transformations needed before analysis.

### 3. Exploratory Data Analysis

Analyze relevant variables using descriptive statistics, frequency distributions, and comparisons.

### 4. Data Visualization

Create charts to communicate patterns and relationships within the dataset.

### 5. Interpretation

Discuss what the results reveal, acknowledge analytical limitations, and identify opportunities for further investigation.

## Key Findings

*To be completed using the verified findings in `reports/Auto_Theft_Exploration_Report.docx`.*

## Data Source

Toronto Police Service — Public Safety Data Portal

https://data.torontopolice.on.ca/

The exact dataset name, reporting period, and download or access date should be documented here.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/berlinernesse/toronto-auto-theft-analysis.git
cd toronto-auto-theft-analysis
```

Install the Python dependencies:

```bash
pip install pandas numpy matplotlib seaborn
```

Run the analysis:

```bash
python data_exploration/Auto_Theft_Exploration.py
```

The script may require local dataset paths to be configured, depending on how the data files are loaded.

## Limitations

- The analysis describes patterns in reported incidents and does not establish causation.
- Results depend on the completeness and accuracy of the source data.
- Findings should be interpreted in the context of the dataset's reporting period and geographic coverage.

## Contributors

This project was developed collaboratively as part of a Data Warehousing course assignment.

**Team members:** To be added.

Individual responsibilities and contributions can be documented here.

## Future Improvements

Potential extensions include:

- An interactive React dashboard using Chart.js.
- Year-based filtering and geographic visualizations.
- Additional comparisons across time periods.
- Improved accessibility and interactive exploration of the findings.

## Acknowledgements

Toronto Police Service for making public safety data available for analysis.

---

*Academic group project — Data Warehousing*