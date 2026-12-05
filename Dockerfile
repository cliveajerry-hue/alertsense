# Public demo container: replay service and dashboard, saved triage verdicts, no LLM and no API key.
FROM python:3.12-slim
WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# Public NAB data is downloaded at build time (data/ is not in git).
COPY src/ src/
RUN python src/download_data.py

COPY docs/rag_sources.csv docs/
COPY results/triage/cpu_claude-sonnet-5-5_v2.csv results/triage/

ENV ALERTSENSE_DEMO=1
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "service:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
