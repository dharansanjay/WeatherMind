# WeatherMind
### Intelligent Weather Pattern Analysis Using Hidden Markov Models

<p align="center">
  <strong>Discover historical weather trends. Analyse hidden patterns. Explore probability-based outlooks.</strong>
</p>

---

## Project Overview

WeatherMind is an interactive weather analytics application developed using Python and Streamlit. The platform enables users to explore historical weather observations across multiple cities, analyse meteorological trends, compare locations, and examine weather-state probability estimates generated using a Hidden Markov Model (HMM).

By combining data preparation, feature scaling, probabilistic modelling, and interactive visualisation, WeatherMind provides an accessible environment for understanding patterns in historical weather data and exploring how weather states may evolve.

**Forecast interpretation:** Future outputs produced by WeatherMind are HMM-based weather-state probability estimates derived from historical observations and learned state-transition probabilities. They are not live meteorological forecasts and do not represent guaranteed future measurements of temperature, precipitation, humidity, or wind speed.

## Core Capabilities

- **Multi-city weather exploration** — select supported cities and examine their historical weather observations.
- **Historical trend analysis** — visualise temperature and precipitation patterns over time.
- **HMM-based state analysis** — inspect inferred hidden states and learned transition probabilities.
- **Future weather-state estimation** — explore probability distributions for the weather categories supported by the trained model.
- **Comparative analytics** — compare historical weather characteristics across selected cities.
- **Model transparency** — review model input features, state-category mapping, and the transition matrix.
- **Dataset exploration** — inspect and filter the available weather records through the dashboard.

## Model Input Features

The application is designed to use the following meteorological variables. These must correspond to the feature list used when the city-specific models were trained.

| Feature | Dataset field | Description |
|---|---|---|
| Mean temperature | `temperature_2m_mean` | Average air temperature measured at 2 metres |
| Total precipitation | `precipitation_sum` | Total precipitation recorded over the day |
| Mean relative humidity | `relative_humidity_2m_mean` | Average relative humidity |
| Maximum wind speed | `wind_speed_10m_max` | Maximum wind speed measured at 10 metres |

The application uses the fitted scaler saved with the corresponding trained model to prepare model inputs.

## Methodology

WeatherMind applies a Hidden Markov Model to identify latent patterns in historical weather observations.

1. **Data loading** — retrieve the historical observations for the selected city.
2. **Data preparation** — select the required model features and prepare the observation sequence.
3. **Feature scaling** — transform the observations using the fitted scaler associated with the trained model.
4. **Hidden-state inference** — infer the hidden-state sequence or state probabilities using the HMM.
5. **Transition modelling** — use the learned transition matrix to propagate state probabilities across subsequent steps.
6. **Category interpretation** — map hidden states to the application’s weather categories.
7. **Visual analytics** — present historical measurements, model insights, and probability estimates through interactive charts.

### Weather-State Categories

WeatherMind presents model states using the following descriptive categories:

- **Dry**
- **Low Rain**
- **Rainy**

The mapping between numerical hidden-state identifiers and these categories is determined by the mapping implemented for the trained model.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Application framework | Streamlit |
| Data processing | Pandas, NumPy |
| Data visualisation | Plotly |
| Machine-learning utilities | scikit-learn |
| Probabilistic modelling | Hidden Markov Model (`hmmlearn`) |
| Model persistence | Joblib |

## Repository Structure

The main deployment files are expected to be organised as follows:

```text
WeatherMind/
├── app.py
├── requirements.txt
├── README.md
├── weather_cleaned.csv
└── weather_hmm_models.pkl
```

Additional Python scripts and supporting datasets may be included where required. Ensure that the dataset and model file locations match the paths configured in `app.py`.

## Installation and Local Execution

### Prerequisites

- Python installed on your system
- Git
- The WeatherMind source code, dataset, and trained model files

### 1. Clone the repository

```bash
git clone https://github.com/dharansanjay/WeatherMind.git
cd WeatherMind
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
.env\Scripts\Activate.ps1
```

If PowerShell prevents script activation, run the following command in the current terminal session and activate the environment again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.env\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the application

```bash
python -m streamlit run app.py
```

Once the application starts, open the local URL displayed in the terminal. The default address is usually `http://localhost:8501`.

## Deployment

WeatherMind can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/).

1. Push the application code and required project files to GitHub.
2. Sign in to Streamlit Community Cloud using your GitHub account.
3. Create a new application.
4. Select the WeatherMind repository and the branch containing the application.
5. Set the application entry point to `app.py`.
6. Deploy the application.

Before deployment, confirm that `requirements.txt`, `weather_cleaned.csv`, and `weather_hmm_models.pkl` are present in the repository and that their filenames and locations match the application configuration.

## Data and Model Requirements

WeatherMind relies on the following project assets:

- **`weather_cleaned.csv`** — historical weather observations used for analysis.
- **`weather_hmm_models.pkl`** — saved city-specific model bundles containing the trained HMM and its associated preprocessing information.

The model bundle must follow the structure expected by the application, including the trained model, fitted scaler, and feature list for each supported city. The Python and library versions used to load a saved model should be compatible with the versions used during model training.

Do not commit passwords, API keys, access tokens, or other confidential information to a public repository.

## Understanding the Results

- Historical charts represent observations contained in the supplied dataset.
- Hidden states are statistical patterns inferred by the trained HMM; they are not direct meteorological measurements.
- Transition-matrix entries represent learned probabilities of moving between hidden states.
- Future outputs are probability-based model estimates derived from historical patterns.
- Results depend on dataset coverage, data quality, feature consistency, and the trained model.

## Scope and Limitations

- Analysis is limited to the cities and variables available in the dataset and trained model bundle.
- Model performance depends on the quality and representativeness of historical observations.
- HMM-based estimates should not be used as official weather alerts or as a substitute for forecasts issued by meteorological authorities.
- The current HMM workflow does not guarantee exact future temperature, precipitation, humidity, or wind-speed values.

## Potential Future Improvements

- Integrate a trusted meteorological data service for current conditions and official forecast information.
- Expand historical data coverage and supported locations.
- Introduce additional model evaluation metrics and validation reports.
- Improve uncertainty communication and model interpretability.
- Extend the dashboard with additional weather variables and analytical views.

## Author

**Dharan Sanjay M**  
M.Sc. Data Science

**Project:** WeatherMind — Intelligent Weather Pattern Analysis Using Hidden Markov Models

---

<p align="center">
  <strong>WeatherMind</strong><br>
  <em>A data-driven perspective on weather patterns.</em>
</p>
