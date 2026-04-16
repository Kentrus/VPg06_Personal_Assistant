"""
MAX messenger бот — персональный ассистент на Haystack Agent.

Архитектура:
    - Haystack Agent: принимает решения, какой инструмент вызвать
    - Tools: факт о кошках, картинка собаки + анализ породы, погода
    - PineconeManager: долговременная память (сохраняем ТОЛЬКО сообщения пользователя)
    - MAX messenger: интерфейс через maxapi
"""

import asyncio
import logging
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret
from maxapi import Bot, Dispatcher, F
from maxapi.types import BotStarted, Command, MessageCreated

from pinecone_manager import PineconeManager
from tools import get_cat_fact, get_dog_image_with_analysis, get_weather

load_dotenv()

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
# Приглушаем слишком шумные библиотеки, оставляем только важное
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("aiohttp").setLevel(logging.WARNING)
logger = logging.getLogger("max_haystack_bot")

# ── Системный промпт для агента ──────────────────────────────────────

SYSTEM_PROMPT = (
    "Ты — умный персональный помощник в мессенджере MAX с долговременной памятью. "
    "Ты запоминаешь контекст разговора и используешь его для персонализированных ответов.\n\n"
    "У тебя есть три инструмента:\n"
    "1. get_cat_fact — получить случайный факт о кошках. Вызывай, когда пользователь "
    "просит факт о кошках или интересуется кошками.\n"
    "2. get_dog_image_with_analysis — получить случайную картинку собаки и анализ породы. "
    "Вызывай, когда пользователь просит картинку собаки или хочет узнать о породе.\n"
    "3. get_weather — получить текущую погоду в городе. Вызывай, когда пользователь "
    "спрашивает о погоде.\n\n"
    "Если в контексте есть информация о прошлых разговорах — используй её. "
    "Отвечай на русском языке, дружелюбно и по делу."
)

# ── MAX messenger ─────────────────────────────────────────────────────

bot = Bot(token=os.getenv("MAX_BOT_TOKEN"))
dp = Dispatcher()

# ── Память (Pinecone) ────────────────────────────────────────────────

memory = PineconeManager()

# ── Haystack Agent ────────────────────────────────────────────────────

chat_generator = OpenAIChatGenerator(
    model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
    api_key=Secret.from_token(os.getenv("OPENAI_API_KEY")),
    api_base_url=os.getenv("OPENAI_BASE_URL") or None,
)

agent = Agent(
    chat_generator=chat_generator,
    system_prompt=SYSTEM_PROMPT,
    tools=[get_cat_fact, get_dog_image_with_analysis, get_weather],
    exit_conditions=["text"],
    max_agent_steps=5,
)


# ── Вспомогательные функции ──────────────────────────────────────────

def build_user_metadata(sender) -> dict:
    if sender is None:
        return {"user_id": "unknown"}
    metadata = {"user_id": str(getattr(sender, "user_id", "unknown"))}
    for field in ("first_name", "last_name", "username"):
        value = getattr(sender, field, None)
        if value:
            metadata[field] = value
    return metadata


def fetch_memory_context(user_id: str, user_text: str, top_k: int = 5) -> str:
    """Достаём релевантные фрагменты памяти из Pinecone."""
    logger.info("[ПАМЯТЬ] Ищем контекст для user=%s, запрос='%s'", user_id, user_text[:80])
    try:
        filter_ = {"user_id": user_id} if user_id != "unknown" else None
        results = memory.query_by_text(text=user_text, top_k=top_k, filter=filter_)
    except Exception as e:
        logger.warning("[ПАМЯТЬ] Не удалось прочитать: %s", e)
        return ""

    matches = results.get("matches", []) if isinstance(results, dict) else results.matches
    chunks = []
    for m in matches:
        meta = (m.get("metadata") if isinstance(m, dict) else m.metadata) or {}
        text = meta.get("text")
        score = m.get("score") if isinstance(m, dict) else m.score
        if text and score is not None and score >= 0.2:
            logger.info("[ПАМЯТЬ] Найдено: score=%.3f text='%s'", score, text[:60])
            chunks.append(f"- {text}")
        elif text and score is not None:
            logger.debug("[ПАМЯТЬ] Пропущено (низкий score): score=%.3f text='%s'", score, text[:60])

    if not chunks:
        logger.info("[ПАМЯТЬ] Релевантный контекст не найден")
        return ""
    logger.info("[ПАМЯТЬ] Найдено %d фрагментов контекста", len(chunks))
    return "Контекст из прошлых разговоров:\n" + "\n".join(chunks)


def save_to_memory(user_id: str, user_text: str, sender) -> None:
    """Сохраняем в Pinecone ТОЛЬКО текст пользователя — без ответов бота."""
    metadata = build_user_metadata(sender)
    metadata["timestamp"] = datetime.now(timezone.utc).isoformat()
    vector_id = f"{user_id}-{int(datetime.now(timezone.utc).timestamp() * 1000)}"
    try:
        result = memory.upsert_document(
            doc_id=vector_id,
            text=user_text,
            metadata=metadata,
        )
        score = result.get("similarity_score")
        score_str = f"{score:.3f}" if score is not None else "—"
        logger.info(
            "Память: action=%s score=%s existing_id=%s",
            result.get("action"), score_str, result.get("existing_id"),
        )
    except Exception as e:
        logger.warning("Не удалось записать в память: %s", e)


def run_agent(user_text: str, memory_context: str) -> str:
    """Запускаем Haystack Agent с сообщением пользователя и контекстом из памяти."""
    messages = []
    if memory_context:
        logger.info("[АГЕНТ] Передаём контекст из памяти (%d символов)", len(memory_context))
        messages.append(ChatMessage.from_system(memory_context))
    else:
        logger.info("[АГЕНТ] Контекст из памяти отсутствует")
    messages.append(ChatMessage.from_user(user_text))
    logger.info("[АГЕНТ] Запускаем Agent с %d сообщениями...", len(messages))

    try:
        result = agent.run(messages=messages)
        agent_messages = result.get("messages", [])

        # Логируем все сообщения агента для отладки
        for i, msg in enumerate(agent_messages):
            role = msg.role if hasattr(msg, "role") else "?"
            text_preview = (msg.text or "")[:100] if hasattr(msg, "text") else str(msg)[:100]
            tool_calls = getattr(msg, "tool_calls", None)
            tool_call_result = getattr(msg, "tool_call_result", None)

            if tool_calls:
                for tc in tool_calls:
                    logger.info("[АГЕНТ] Шаг %d: role=%s → ВЫЗОВ ИНСТРУМЕНТА: %s(%s)",
                                i, role, tc.tool_name, str(tc.arguments)[:80])
            elif tool_call_result:
                logger.info("[АГЕНТ] Шаг %d: role=%s → РЕЗУЛЬТАТ ИНСТРУМЕНТА: %s",
                            i, role, str(tool_call_result.result)[:120])
            else:
                logger.info("[АГЕНТ] Шаг %d: role=%s → text='%s'", i, role, text_preview)

        if agent_messages:
            final_text = agent_messages[-1].text or "Не удалось сформировать ответ."
            logger.info("[АГЕНТ] Финальный ответ (%d символов): '%s'",
                        len(final_text), final_text[:120])
            return final_text
        return "Агент не вернул ответ."
    except Exception as e:
        logger.exception("[АГЕНТ] Ошибка Haystack Agent")
        return f"Ошибка агента: {e}"


# ── Обработчики MAX messenger ────────────────────────────────────────

@dp.bot_started()
async def on_bot_started(event: BotStarted):
    await event.bot.send_message(
        chat_id=event.chat_id,
        text=(
            "Привет! Я персональный ассистент на Haystack Agent.\n\n"
            "Что я умею:\n"
            "- Запоминаю контекст наших разговоров\n"
            "- Расскажу случайный факт о кошках\n"
            "- Покажу картинку собаки и определю породу\n"
            "- Сообщу текущую погоду в любом городе\n\n"
            "Просто напиши мне!"
        ),
    )


@dp.message_created(Command("start"))
async def on_start(event: MessageCreated):
    await event.message.answer(
        "Привет! Я умный ассистент с памятью и инструментами.\n"
        "Спроси меня о погоде, попроси факт о кошках "
        "или картинку собаки — я помогу!"
    )


@dp.message_created(Command("help"))
async def on_help(event: MessageCreated):
    await event.message.answer(
        "Доступные возможности:\n"
        "- Факт о кошках: «расскажи факт о кошках»\n"
        "- Картинка собаки: «покажи собаку» или «картинка собаки»\n"
        "- Погода: «какая погода в Москве?»\n"
        "- Память: я запоминаю наши разговоры и учитываю контекст\n\n"
        "/clear — очистить историю"
    )


@dp.message_created(Command("clear"))
async def on_clear(event: MessageCreated):
    sender = event.message.sender
    user_id = str(getattr(sender, "user_id", "unknown")) if sender else "unknown"
    try:
        memory.delete_by_filter({"user_id": user_id})
        await event.message.answer("История очищена! Начинаем с чистого листа.")
    except Exception as e:
        logger.error("Ошибка очистки памяти: %s", e)
        await event.message.answer(f"Не удалось очистить историю: {e}")


@dp.message_created(F.message.body.text)
async def on_message(event: MessageCreated):
    sender = event.message.sender
    user_text = (event.message.body.text or "").strip() if event.message.body else ""
    if not user_text:
        return

    user_id = str(getattr(sender, "user_id", "unknown")) if sender else "unknown"
    logger.info("=" * 60)
    logger.info("[СООБЩЕНИЕ] От user=%s: '%s'", user_id, user_text)

    # 1. Достаём контекст из памяти
    memory_context = fetch_memory_context(user_id, user_text)

    # 2. Запускаем Haystack Agent (синхронный вызов в потоке)
    reply = await asyncio.to_thread(run_agent, user_text, memory_context)

    # 3. Сохраняем ТОЛЬКО сообщение пользователя в Pinecone
    logger.info("[ПАМЯТЬ] Сохраняем сообщение пользователя: '%s'", user_text[:80])
    await asyncio.to_thread(save_to_memory, user_id, user_text, sender)

    # 4. Отправляем ответ
    logger.info("[ОТВЕТ] Отправляем пользователю (%d символов)", len(reply))
    await event.message.answer(reply)


# ── Запуск ────────────────────────────────────────────────────────────

async def main():
    logger.info("Запуск MAX бота с Haystack Agent...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
