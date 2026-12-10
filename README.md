
# HydroWatch SA
### AI-Powered Municipal Water Management and Leak Detection Platform

[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_HydroWatch_SA-success?style=for-the-badge)](https://hydrowatchsa.streamlit.app)

[![GitHub Repository](https://img.shields.io/badge/GitHub-View_Source-black?style=for-the-badge)](https://github.com/buildwithntiyiso/HydroWatchSA)

HydroWatch SA is a Python-based prototype designed to demonstrate how artificial intelligence and data analytics can support municipal water management in South Africa.

The platform analyses water-monitoring data, identifies unusual flow patterns, forecasts water demand and helps prioritise potential water infrastructure incidents.

The project explores how data-driven decision support can contribute to more efficient water resource management and support **Sustainable Development Goal 6: Clean Water and Sanitation**.

> **Project status:** Portfolio prototype — Version 1.0  
> **Data notice:** This prototype uses synthetic data. It is not connected to live municipal infrastructure and has not been validated in real-world municipal operations.

---

## Key Features

- **Executive Dashboard:** Overview of water monitoring activity, key performance indicators and system insights.
- **Water Monitoring:** Explore water-flow, pressure and temperature readings across monitoring zones.
- **AI Leak Detection:** Uses an Isolation Forest anomaly-detection model to identify unusual water-monitoring patterns.
- **Demand Forecasting:** Uses machine learning to estimate future aggregate water demand.
- **Incident Management:** Displays detected anomalies, prioritises incidents and supports human review.
- **Reports and Analytics:** Explore monitoring results and export relevant data as CSV files.

## Application Screenshots

### 1. Executive Dashboard
![Executive Dashboard](screenshots/01-executive-dashboard.jpeg)

### 2. Water Monitoring
![Water Monitoring](screenshots/02-water-monitoring.jpeg)

### 3. AI Leak Detection
![AI Leak Detection](screenshots/03-ai-leak-detection.jpeg)

### 4. Demand Forecasting
![Demand Forecasting](screenshots/04-demand-forecasting.jpeg)

### 5. Incident Management
![Incident Management](screenshots/05-Incident-Management.jpeg)


## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Interactive web dashboard |
| Pandas | Data processing and analysis |
| NumPy | Numerical operations and synthetic data generation |
| Scikit-learn | Machine learning models |
| Matplotlib | Data visualisation |
| Joblib | Model persistence |

## Artificial Intelligence Approach

### 1. Anomaly Detection

The prototype uses the **Isolation Forest** algorithm to identify unusual patterns in water-flow, pressure and temperature readings.

Potential anomalies are assigned alert levels to support further investigation.

### 2. Water Demand Forecasting

A machine-learning regression model uses historical aggregate demand and time-based features to estimate future demand.

The forecasting workflow includes lag features and rolling averages.

### 3. Incident Prioritisation

Detected anomalies are organised by priority to help users identify incidents that may require attention.

The system is intended to support human decision-making. It does not automatically shut off water supplies or dispatch repair teams.

## Project Structure

```text
HydroWatchSA/
│
├── app.py
│
├── data/
│   └── Generated datasets (not tracked by Git)
│
├── models/
│   ├── demand_forecaster.py
│   └── leak_detector.py
│
├── utils/
│   ├── data_generator.py
│   └── incident_manager.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12 or a compatible Python version
- Git
- Visual Studio Code (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/buildwithntiyiso/HydroWatchSA.git
```

### 2. Navigate into the project

```bash
cd HydroWatchSA
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
.venv\Scripts\activate.bat
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Launch the application

```bash
python -m streamlit run app.py
```

The dashboard should open in your web browser.

## Data and Model Limitations

This version uses programmatically generated synthetic water-monitoring readings to demonstrate the platform's functionality.

- Synthetic anomalies are not confirmed real-world leaks.
- Anomaly detection results are experimental and depend on the generated dataset.
- Forecasting performance on synthetic data does not establish accuracy on actual municipal demand.
- The prototype does not connect to municipal databases, smart meters or live sensor networks.
- All alerts should be treated as decision-support information requiring human review.

## Project Background

HydroWatch SA originated from a university AI for Social Impact Innovation Challenge project.

The concept explores how AI could help municipalities identify potential water losses, anticipate demand and improve maintenance prioritisation.

**Primary development objective:** Demonstrate a practical Python-based AI and analytics prototype for a South African water-management challenge.

## Future Development

Potential future directions include:

- Integration with authorised municipal water-monitoring datasets.
- Testing with real-world sensor readings.
- Further model evaluation using verified leak and demand records.
- Deployment for controlled pilot testing with municipal stakeholders.

## Author

**Ntiyiso Mlambo**

BCom Information Systems Student | Aspiring Software Developer

- GitHub: [@buildwithntiyiso](https://github.com/buildwithntiyiso)
- LinkedIn: [Ntiyiso Mlambo](https://www.linkedin.com/in/ntiyiso-mlambo-76a302454/)

---

*HydroWatch SA — Exploring AI for smarter water management in South Africa.*
