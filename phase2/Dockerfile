FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless libgomp1 procps ca-certificates && rm -rf /var/lib/apt/lists/*
RUN ln -s "$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")" /opt/java
ENV JAVA_HOME=/opt/java PYTHONUNBUFFERED=1 PYSPARK_PYTHON=python JAVA_TOOL_OPTIONS="-Dio.netty.tryReflectionSetAccessible=true --add-opens=java.base/java.nio=ALL-UNNAMED --add-opens=java.base/sun.nio.ch=ALL-UNNAMED"
WORKDIR /app
COPY phase2/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m pip check \
    && python -c "import sklearn; from xgboost.spark import SparkXGBClassifier, SparkXGBClassifierModel; print('XGBoost Spark imports OK')"
COPY phase2/*.py ./
