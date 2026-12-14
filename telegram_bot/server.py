import logging
import os
import tempfile

import torch
import uvicorn
from fastapi import FastAPI, File, UploadFile
from faster_whisper import WhisperModel
from starlette.responses import JSONResponse
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

MODEL_DIR = os.environ.get("MODEL_DIR", "model_tts")
ASR_SIZE = os.environ.get("ASR_SIZE", "small")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LABELS = {0: "Позитивный отзыв", 1: "Негативный отзыв"}

app = FastAPI(title="Team14: тональность голосовых отзывов")

whisper = WhisperModel(ASR_SIZE, device=DEVICE, compute_type="float16" if DEVICE == "cuda" else "int8")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE).eval()


def transcribe(path: str) -> str:
    segments, _ = whisper.transcribe(path, language="ru", vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()


def classify(text: str) -> dict:
    with torch.no_grad():
        inputs = tokenizer(text, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
        logits = model(**inputs).logits
    prob_negative = logits.softmax(1)[0, 1].item()
    label = int(prob_negative >= 0.5)
    return {
        "label": label,
        "class": LABELS[label],
        "confidence": round(max(prob_negative, 1 - prob_negative), 3),
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict_text")
async def predict_text(payload: dict):
    """Классификация уже готового текста (для отладки бота без ASR)."""
    text = (payload.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "Пустой текст"}, status_code=400)
    return classify(text)


@app.post("/predict")
def predict(audio: UploadFile = File(...)):
    """Обычная (не async) функция: FastAPI выполняет её в отдельном потоке,
    чтобы долгое распознавание не блокировало сервер."""
    data = audio.file.read()
    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as f:
        f.write(data)
        path = f.name
    try:
        text = transcribe(path)
    except Exception as exc:
        logger.warning("Не удалось декодировать аудио: %r", exc)
        return JSONResponse({"transcript": "", "class": None, "error": "Не удалось прочитать аудиофайл"}, status_code=400)
    finally:
        os.unlink(path)

    if not text:
        return JSONResponse({"transcript": "", "class": None, "error": "Речь не распознана"}, status_code=400)

    return {"transcript": text, **classify(text)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
