FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY packcheck ./packcheck
COPY tests ./tests
COPY data ./data
COPY evidence ./evidence
# Default: prove the factory on the judge's machine (no network, no API keys).
CMD ["sh", "-c", "python -m pytest -q tests && python -m packcheck recertify --dataset data/sample && python -m packcheck faults --per-class 12 --seed 0"]
