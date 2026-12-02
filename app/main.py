import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.model import load_model, predict

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"], state["encoder"] = load_model()
    yield
    state.clear()


app = FastAPI(title="Image Classifier API", lifespan=lifespan)


@app.get("/")
def root():
    return {"status": "ok", "classes": [str(c) for c in state["encoder"].classes_]}


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read()))
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Gecerli bir goruntu dosyasi yukleyin.")
    label, prob = predict(state["model"], state["encoder"], image)
    return {"label": label, "probability": round(prob, 4)}
