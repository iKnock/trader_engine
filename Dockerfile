FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV MPLBACKEND=Agg
ENV TRADER_DATA_SOURCE=csv

CMD ["python", "app.py", "--config", "configs/btc_eur_15m.yaml"]
