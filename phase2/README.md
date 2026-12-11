# Phase Two — real-time churn analytics

## Architecture
Synthetic replay → Apache Kafka (one ordered topic) → Spark Structured Streaming (foreachBatch) → fitted Phase One PipelineModel → MongoDB → Streamlit live dashboard.

The producer uses the Phase One generator with a distinct deterministic seed. It sends business/customer metadata, historical transactions and a simulated clock tick. Later daily transactions and ticks enter Kafka continuously. Spark stores incoming event history with idempotent MongoDB upserts, recomputes the original 22 features at each logical clock, and applies the exact saved validation-selected model. The dashboard reads completed snapshots and refreshes every two seconds.

## Run on macOS / Linux with Docker Desktop or Docker Engine
From repository root, place your **actual** Phase One artifact archive in a convenient folder. Extract it so models/feature_contract.json and models/pipeline_<winner>/metadata exist directly beneath models/. Do not commit these artifacts or the 3 GB dataset.

    mkdir -p models
    unzip ~/Downloads/phase1_results.zip -d models
    ls models
    docker compose up --build

Open http://localhost:8501. Docker needs internet on the first build for Python packages and the Spark Kafka Maven dependency. Allow at least 6–8 GB Docker memory. In another terminal:

    docker compose ps
    docker compose logs -f spark producer

After two or more processed simulated dates, verify:

    docker compose exec spark python /app/verify.py

For a smaller or slower classroom demo, set DEMO_CUSTOMERS=500 DEMO_DAY_SECONDS=20 DEMO_DAYS=15 before starting. Do not restart the producer repeatedly unless resetting the synthetic demo. To stop, use Ctrl+C or docker compose down. To start a clean demo, **docker compose down -v** deletes only this Compose project's Kafka, MongoDB, checkpoint and Maven-cache volumes (not models/); then rerun. The replay is deterministic and bounded.

## Demo sequence
1. Show producer logs and the Kafka topic.
2. Show Spark micro-batch logs and Phase One winner loaded.
3. Open dashboard and show a changing simulated date, event counts and risk counts.
4. Filter by sector, inspect churn horizons and download suggested actions.
5. Run the verification script and show MongoDB persisted results.

## Scope and limitations
- Phase One full training uses a generated 3+ GiB dataset. Phase Two replays a smaller synthetic cohort for the classroom demonstration; it does not claim a 3 GiB streaming benchmark.
- Data contract exactly preserves 90-day historical features and 30/45/60-day future churn horizons. Only ADD/PURCHASE events count as visits; no future events are used as features. Customers with no purchase in the preceding 90 days are excluded as in Phase One.
- Spark consumes Kafka with a checkpoint and micro-batch semantics, not per-event retraining. Multiple clock ticks in one batch may be consolidated to the latest. Mongo event and prediction upserts are idempotent under single-consumer replay; this is not a general distributed exactly-once guarantee.
- The demo stores raw state in MongoDB and uses bounded driver reads (200,000 rows maximum per collection read) before distributed Spark feature calculations. A production-scale deployment should use distributed storage/connector and incremental window state. One Kafka partition ensures clock ordering in this demo.
- MongoDB and Kafka are isolated inside the local Docker network; only the local dashboard port is exposed. No real customer data, no BeLoyal connections and no actual outreach.
- High/elevated risk bands are illustrative; the model estimates absence of recorded purchase, not necessarily permanent churn. Validate on real temporal data before use.
- Source implementation is provided; Docker end-to-end testing requires the actual saved Phase One model and a Docker runtime. Do not claim measured live performance until the verification script passes.
