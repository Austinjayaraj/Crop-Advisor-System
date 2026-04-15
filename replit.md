# Workspace

## Overview

pnpm workspace monorepo using TypeScript, plus a Python Crop Recommendation System.

## Stack

- **Monorepo tool**: pnpm workspaces
- **Node.js version**: 24
- **Package manager**: pnpm
- **TypeScript version**: 5.9
- **API framework**: Express 5
- **Database**: PostgreSQL + Drizzle ORM
- **Validation**: Zod (`zod/v4`), `drizzle-zod`
- **API codegen**: Orval (from OpenAPI spec)
- **Build**: esbuild (CJS bundle)

## Key Commands

- `pnpm run typecheck` — full typecheck across all packages
- `pnpm run build` — typecheck + build all packages
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from OpenAPI spec
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- `pnpm --filter @workspace/api-server run dev` — run API server locally

See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details.

---

## 🌾 Crop Recommendation System (Python)

A machine learning system that recommends the best crop based on soil and climate conditions.

### Location
`crop_recommendation/`

### Architecture
- **`data_loader.py`** — load, inspect, preprocess dataset
- **`eda.py`** — EDA visualizations (heatmap, distributions, pairplot)
- **`model.py`** — Random Forest training, evaluation, persistence (pickle)
- **`main.py`** — CLI entry point (interactive prediction)
- **`app.py`** — Streamlit web interface

### ML Pipeline
- Dataset: 2,200 rows × 22 crop classes, 7 features (N, P, K, temperature, humidity, pH, rainfall)
- Model: Random Forest Classifier (100 trees)
- Split: 80/20 train/test (stratified)
- Normalization: MinMaxScaler (fit on train only)
- **Test Accuracy: 94.77%**
- Persistence: pickle (model + encoder + scaler)

### Running
```bash
# Web interface (Streamlit)
streamlit run crop_recommendation/app.py --server.port 8080

# CLI mode
python crop_recommendation/main.py
```

### Workflow
- **"Crop Recommendation App"** — Streamlit on port 8080
