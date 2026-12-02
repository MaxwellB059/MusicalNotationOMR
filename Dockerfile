# Secundo on Railway: the React site and the API in one image, one URL.
# Build: docker build -t secundo-api .   Run: docker run -p 8000:8000 secundo-api   -> http://localhost:8000
FROM node:20-slim AS web
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci
COPY index.html vite.config.ts tsconfig.json tsconfig.app.json tsconfig.node.json tailwind.config.ts postcss.config.js components.json ./
COPY src ./src
COPY public ./public
# Site at /, API calls to the same origin (/api/omr)
RUN VITE_BASE=/ VITE_SAME_ORIGIN=1 npm run build

FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMR_STATIC_DIR=/app/static
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements-prod.txt .
RUN pip install -r requirements-prod.txt
COPY omr_server.py omr_common.py ./
COPY omr ./omr
COPY runs ./runs
COPY --from=web /web/dist ./static
# Railway injects $PORT; MONGODB_URI and ALLOWED_ORIGINS come from service variables (never baked in).
CMD ["sh", "-c", "uvicorn omr_server:app --host 0.0.0.0 --port ${PORT:-8000}"]
