FROM python:3.13.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp

WORKDIR /app

# CPU inference libraries used by CatBoost and XGBoost.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 fraudlens \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp \
        --shell /usr/sbin/nologin fraudlens \
    && mkdir -p /app/artifacts /app/data

COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check

# Explicit copies: no credentials, notebooks, databases or model binaries.
COPY app.py ./app.py
COPY src/*.py ./src/
COPY configs/feature_sets.json ./configs/feature_sets.json
COPY templates/index.html ./templates/index.html

USER 10001:10001
EXPOSE 5000

# Availability is not the same as meeting the model's operational recall target.
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request; r=urllib.request.urlopen('http://127.0.0.1:5000/api/health', timeout=3); d=json.load(r); r.close(); assert d['status']=='healthy' and d['model_loaded'] and d['explainer_loaded']"]

# Local research prototype: Flask development server, not public production WSGI.
CMD ["python", "app.py", "--host", "0.0.0.0"]
