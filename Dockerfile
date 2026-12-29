FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd -m runner && chown runner /app
COPY --chown=runner *.py *.json *.html pytest.ini ./
USER runner
EXPOSE 8000
HEALTHCHECK --interval=8s --timeout=10s --start-period=90s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=8)"
CMD ["sh","-ec","python pipeline.py && exec python -m uvicorn app:app --host 0.0.0.0"]
