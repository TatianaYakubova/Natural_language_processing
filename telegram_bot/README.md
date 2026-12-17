# Team14: Telegram-бот «тональность голосовых отзывов»

Сервер + бот для финального ДЗ по NLP (бинарная классификация Positive/Negative).

## Состав

* `server.py` — FastAPI: принимает аудио, распознаёт через faster-whisper, классифицирует
  rubert-tiny2 + TTS, возвращает JSON.
* `bot.py` — Telegram-бот: голосовое сообщение → POST на сервер → ответ пользователю.
* `model_tts/` — дообученная модель.
* `requirements.txt` / `pyproject.toml` — зависимости с зафиксированными версиями.

## Установка

```bash
uv sync 
pip install -r requirements.txt
```

## Запуск

```bash
# терминал 1 — сервер
uv run uvicorn server:app --host 0.0.0.0 --port 8000

# терминал 2 — бот (токен из @BotFather)
BOT_TOKEN=123:ABC uv run python bot.py
```

## Проверка без бота

```bash
# классификация текста
curl -X POST -H 'Content-Type: application/json' \
  -d '{"text":"Отличный товар, рекомендую"}' http://localhost:8000/predict_text
# {"label":0,"class":"Позитивный отзыв","confidence":0.997}

# классификация аудио (ogg/wav и другие форматы, поддерживаемые ffmpeg)
curl -F "audio=@voice.ogg" http://localhost:8000/predict
# {"transcript":"отличный товар, рекомендую","label":0,"class":"Позитивный отзыв","confidence":0.997}
```

Если речь не распознана или файл повреждён, `/predict` отвечает кодом 400 с `"transcript": ""`.