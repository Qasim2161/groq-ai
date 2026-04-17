import os
import logging
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes
from groq import Groq

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ── Clients ───────────────────────────────────────────────────────────────────
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
GROQ_API_KEY   = os.environ["GROQ_API_KEY"]

groq_client = Groq(api_key=GROQ_API_KEY)

# ── In-memory conversation history per user ───────────────────────────────────
# Stores last N messages so the bot remembers context within a session.
MAX_HISTORY = 10
user_histories: dict[int, list[dict]] = {}

SYSTEM_PROMPT = (
    "You are a helpful, friendly AI assistant. "
    "Answer any question clearly and concisely. "
    "If you don't know something, say so honestly."
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_history(user_id: int) -> list[dict]:
    return user_histories.setdefault(user_id, [])


def trim_history(history: list[dict]) -> None:
    """Keep only the last MAX_HISTORY messages."""
    while len(history) > MAX_HISTORY:
        history.pop(0)


def ask_groq(user_id: int, user_message: str) -> str:
    history = get_history(user_id)
    history.append({"role": "user", "content": user_message})
    trim_history(history)

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",   # best free model on Groq
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history,
            max_tokens=1024,
            temperature=0.7,
        )
        answer = response.choices[0].message.content
        history.append({"role": "assistant", "content": answer})
        trim_history(history)
        return answer
    except Exception as e:
        logger.error("Groq error: %s", e)
        return "⚠️ Sorry, I couldn't get a response right now. Please try again in a moment."


# ── Command handlers ──────────────────────────────────────────────────────────

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    name = update.effective_user.first_name or "there"
    await update.message.reply_text(
        f"👋 Hello, {name}! I'm your AI assistant powered by Llama 3.3 70B.\n\n"
        "Just send me any message and I'll answer it. Use /reset to clear our conversation history."
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    user_histories[user_id] = []
    await update.message.reply_text("🔄 Conversation history cleared. Let's start fresh!")


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "🤖 *AI Assistant Bot*\n\n"
        "• Just type any question or message\n"
        "• I remember the last 10 messages for context\n"
        "• /reset — clear conversation history\n"
        "• /help — show this message",
        parse_mode="Markdown",
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id  = update.effective_user.id
    text     = update.message.text

    # Show typing indicator
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    answer = ask_groq(user_id, text)
    await update.message.reply_text(answer)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CommandHandler("help",  help_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot is running...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
