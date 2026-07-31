FROM python:3.10-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY driftradar ./driftradar
RUN pip install --no-cache-dir .

EXPOSE 8000
ENV DRIFTRADAR_LOG_LEVEL=INFO
CMD ["uvicorn", "--factory", "driftradar.service:create_app", "--host", "0.0.0.0", "--port", "8000"]
