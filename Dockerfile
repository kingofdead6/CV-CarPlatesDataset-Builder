FROM python:3.11-slim

# fonts for the synthetic plate renderer
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-dejavu-core && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# default: build 1000 synthetic plates into a mounted ./output
ENTRYPOINT ["python", "-m", "dataset_builder.run"]
CMD ["need 1000 license plate images", "--out", "output"]
