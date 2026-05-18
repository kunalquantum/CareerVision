from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os
import threading
from dotenv import load_dotenv

from app.db.database import Base, engine
from app.api import users, assessment, results, ml

load_dotenv()

Base.metadata.create_all(bind=engine)


def _seed_test_user():
    """Create a test account on first run so the Quick Test button always works."""
    from app.db.database import SessionLocal
    from app.models.user import User
    from passlib.context import CryptContext

    TEST_EMAIL = "test@careervision.app"
    TEST_PASSWORD = "test1234"

    db = SessionLocal()
    try:
        if not db.query(User).filter(User.email == TEST_EMAIL).first():
            pwd = CryptContext(schemes=["bcrypt"], deprecated="auto").hash(TEST_PASSWORD)
            db.add(User(full_name="Test Student", email=TEST_EMAIL, hashed_password=pwd, grade="10th", school="CareerVision Demo School"))
            db.commit()
            print(f"[CareerVision] Test user created → {TEST_EMAIL} / {TEST_PASSWORD}")
    finally:
        db.close()


def _ensure_models_ready():
    """Train models if not present, then warm the in-memory cache. Runs in a background thread."""
    from app.ml.train import is_trained, train
    from app.ml.career_mapper import _load_ml_model

    if not is_trained():
        print("[CareerVision] ML models not found — training now (this takes ~2 min on first run)...")
        train(n_samples=8000, verbose=True)
        print("[CareerVision] Training complete.")

    loaded = _load_ml_model()
    if loaded:
        print("[CareerVision] ML models loaded into memory and ready.")
    else:
        print("[CareerVision] WARNING: could not load ML models after training.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _seed_test_user()
    t = threading.Thread(target=_ensure_models_ready, daemon=True, name="ml-loader")
    t.start()
    yield
    # Shutdown — nothing to clean up (joblib models live on disk).


app = FastAPI(
    title="CareerVision API",
    description="ML-powered career prediction for students",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_URL", "http://localhost:3000")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(users.router)
app.include_router(assessment.router)
app.include_router(results.router)
app.include_router(ml.router)


@app.get("/health")
def health():
    from app.ml.career_mapper import _model_cache
    return {
        "status": "ok",
        "service": "CareerVision API",
        "ml_ready": bool(_model_cache),
    }
