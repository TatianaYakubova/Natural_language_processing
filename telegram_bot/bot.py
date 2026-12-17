import os

import httpx
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

TOKEN = os.environ.get("BOT_TOKEN")
SERVER = os.environ.get("SERVER_URL", "http://localhost:8000")

if not TOKEN:
    raise SystemExit("Переменная окружения BOT_TOKEN не задана.")


async def classify_text(text: str) -> str:
    """Классифицирует готовый текст и возвращает сообщение для пользователя."""
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{SERVER}/predict_text", json={"text": text})
    if r.status_code != 200:
        return "Сервер недоступен."
    res = r.json()
    return f"Класс: {res['class']} (уверенность {res['confidence']:.0%})"


async def voice_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Слушаю, распознаю речь…")
    tg_file = await update.message.voice.get_file()
    audio = await tg_file.download_as_bytearray()

    async with httpx.AsyncClient(timeout=120) as client:
        try:
            r = await client.post(
                f"{SERVER}/predict",
                files={"audio": ("voice.ogg", bytes(audio), "audio/ogg")},
            )
        except httpx.HTTPError:
            await update.message.reply_text("Сервер недоступен.")
            return

    try:
        res = r.json()
    except ValueError:
        res = {}
    if not res.get("transcript"):
        await update.message.reply_text("Речь не распознана, попробуйте ещё раз.")
        return

    await update.message.reply_text(
        f"Расшифровка: {res['transcript']}\n\n"
        f"Класс: {res['class']} (уверенность {res['confidence']:.0%})"
    )


async def text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Опционально: классификация текста без ASR."""
    await update.message.reply_text(await classify_text(update.message.text))


HELP = (
    "Пришлите голосовое сообщение с отзывом — я его расшифрую и определю тональность.\n"
    "Можно прислать отзыв текстом.\n\n"
    "/start — начать\n"
    "/help — помощь"
)


async def start_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        f"Привет! Я определяю тональность отзывов.\n\n{HELP}"
    )


async def help_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP)


def main():
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start_handler))
    app.add_handler(CommandHandler("help", help_handler))
    app.add_handler(MessageHandler(filters.VOICE, voice_handler))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_handler))
    app.run_polling()


if __name__ == "__main__":
    print('The bot has been initialized.')
    main()
