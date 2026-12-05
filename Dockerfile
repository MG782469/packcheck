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
# The last step runs the full evaluation pipeline offline against the mock provider
# (pixel-verifier answers): it should score 96/96 with zero network requests.
CMD ["sh", "-c", "python -m pytest -q tests && python -m packcheck recertify --dataset data/sample && python -m packcheck faults --per-class 12 --seed 0 && python -m packcheck evaluate --dataset data/sample --provider mock --model mock-pixel --out /tmp/mock-run.jsonl | tail -n 40"]
