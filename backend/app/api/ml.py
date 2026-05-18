from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

router = APIRouter(prefix="/api/ml", tags=["ml"])

_training_status: dict = {"state": "idle", "message": "Not trained yet"}


class TrainResponse(BaseModel):
    status: str
    message: str
    ml_in_memory: bool = False


@router.get("/status", response_model=TrainResponse)
def get_status():
    from app.ml.train import is_trained
    from app.ml.career_mapper import _model_cache
    in_memory = bool(_model_cache)
    if in_memory:
        return TrainResponse(status="ready", message="Models trained and loaded in memory.", ml_in_memory=True)
    if is_trained():
        return TrainResponse(status="trained", message="Models on disk — loading into memory.", ml_in_memory=False)
    return TrainResponse(status=_training_status["state"], message=_training_status["message"], ml_in_memory=False)


@router.post("/train", response_model=TrainResponse)
def trigger_training(background_tasks: BackgroundTasks):
    if _training_status["state"] == "running":
        raise HTTPException(status_code=409, detail="Training already in progress.")
    background_tasks.add_task(_run_training)
    return TrainResponse(status="started", message="Retraining started in background. Check /api/ml/status.", ml_in_memory=False)


def _run_training():
    _training_status["state"] = "running"
    _training_status["message"] = "Training in progress..."
    try:
        from app.ml.train import train
        from app.ml import career_mapper
        train(n_samples=8000, verbose=False)
        # Clear old cache and reload fresh model
        career_mapper._model_cache.clear()
        career_mapper._load_ml_model()
        _training_status["state"] = "done"
        _training_status["message"] = "Retraining complete. New models loaded into memory."
    except Exception as e:
        _training_status["state"] = "error"
        _training_status["message"] = f"Training failed: {e}"
