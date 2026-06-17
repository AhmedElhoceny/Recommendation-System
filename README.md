# E-Commerce Recommendation System

A FastAPI backend with two recommendation approaches: **cosine-similarity (matrix)** and **hybrid ALS + SVD**.

---

## Project Structure

```
├── app/
│   ├── main.py                        # FastAPI app entry point
│   ├── database.py                    # SQLAlchemy engine & session
│   ├── models.py                      # ORM models
│   ├── schemas.py                     # Pydantic schemas
│   ├── crud.py                        # DB helpers
│   ├── routers/                       # Domain routers (products, cart, orders…)
│   └── recommendations/
│       ├── matrix/                    # Cosine-similarity approach
│       │   ├── engine.py              # MatrixEngine singleton
│       │   └── router.py              # Endpoints: /recommendations/…
│       └── hybrid/                    # ALS + SVD hybrid approach
│           ├── engine.py              # HybridEngine singleton
│           └── router.py              # Endpoints: /recommendations/hybrid/…
├── models/                            # Trained model artefacts (.pkl)
├── output/                            # CSV exports from matrix analysis
├── scripts/                           # One-time setup & data scripts
│   ├── create_db.py
│   ├── seed_data.py
│   ├── behavior_signals.py
│   └── interaction_matrix.py
└── training/
    └── train_hybrid.py                # Train ALS + SVD model
```

---

## Setup

**1. Create & activate virtual environment**
```bash
python -m venv venv
.\venv\Scripts\activate      # Windows
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Configure environment**

Create a `.env` file (or edit the existing one):
```
DB_SERVER=localhost,1434
DB_NAME=E-CommerceDB
DB_USER=sa
DB_PASSWORD=YourStrong!Passw0rd
```

**4. Create database & seed data**
```bash
python scripts/create_db.py
python scripts/seed_data.py
```

**5. Generate interaction scores**
```bash
python scripts/behavior_signals.py
```

**6. Train the hybrid model**
```bash
python training/train_hybrid.py
```

---

## Run the API

```bash
uvicorn app.main:app --reload
```

Swagger UI → [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## API Endpoints

### Matrix (Cosine-Similarity)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/recommendations/user/{user_id}` | Recommend products for a user |
| GET | `/recommendations/user/{user_id}/similar-users` | Find similar users |
| GET | `/recommendations/item/{product_id}/similar` | Find similar products |
| GET | `/recommendations/matrix` | View the interaction matrix |
| GET | `/recommendations/matrix/stats` | Matrix statistics |
| GET | `/recommendations/matrix/user-similarity` | User–user similarity matrix |
| GET | `/recommendations/matrix/item-similarity` | Item–item similarity matrix |
| POST | `/recommendations/rebuild` | Rebuild matrices from DB |

### Hybrid (ALS + SVD)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/recommendations/hybrid/status` | Model status & metadata |
| POST | `/recommendations/hybrid/load` | Load model into memory |
| GET | `/recommendations/hybrid/user/{user_id}` | Hybrid recommendations |
| GET | `/recommendations/hybrid/item/{product_id}/similar` | Content-based similar items |

**Hybrid scoring:** `score = cf_alpha × CF_score + (1 - cf_alpha) × content_score`  
Default `cf_alpha = 0.7`. Adjustable per request without retraining.

---

## Tech Stack

- **FastAPI** — REST API framework
- **SQL Server** — Database (via `pyodbc` + SQLAlchemy)
- **implicit** — ALS collaborative filtering
- **scikit-learn** — TruncatedSVD, cosine similarity, MinMaxScaler
- **scipy / numpy / joblib** — Sparse matrices, array ops, model serialisation
