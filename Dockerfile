FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY data/ ./data/
COPY sql/ ./sql/
COPY app_ui.py .

ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["uvicorn", "regulated_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
