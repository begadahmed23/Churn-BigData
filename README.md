# Churn-BigData

Standalone academic project for large-scale customer churn prediction and loyalty analytics. Inspired by BeLoyal's data structures; uses synthetic data only and does not access production systems.

## Phase One — batch ML
Open `Loyalty_Churn_Phase1.ipynb` in Google Colab. Restart the session before running the Java/Spark setup. The notebook generates a dataset exceeding 3 GB in full mode, performs EDA and Spark optimization experiments, compares Logistic Regression, Random Forest and XGBoost, evaluates classification metrics, benchmarks GPU where available, and explains predictions using SHAP.

The target is no recorded purchase visit in the future business-specific horizon. Features are calculated from the prior 90-day history; customer identifiers and future outcomes are not features. Cafes, barbershops and restaurants have separate horizons.

The last executable cell exports `phase1_results.zip` containing saved Spark pipelines, `feature_contract.json`, and evaluation artifacts. Retain that ZIP for Phase Two.

**Status:** Phase One source notebook is uploaded. The student's executed notebook, full-scale evaluation outputs and trained model artifacts have not yet been added to this repository.

## Phase Two — streaming
Synthetic loyalty events → Kafka → Spark Structured Streaming + saved Phase One model → MongoDB → live dashboard.

Required deliverables: Docker Compose setup, Kafka producer, Spark consumer and inference, MongoDB storage, dashboard with insights and corrective actions, and reproducible code demo. The live dashboard is the bonus objective. Phase Two source is implemented under phase2/. Docker integration verification remains pending until the actual trained Phase One artifacts are supplied.

## Data safety
Do not commit the full generated dataset, real customer records, credentials or production database exports.

### Quick start
Extract your trained Phase One results ZIP into `models/`, then run `docker compose up --build` and open http://localhost:8501. See [Phase Two instructions](phase2/README.md) for exact steps, verification and limitations.
