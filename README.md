# VPg06. Персональный ассистент на Haystack Agent

Домашнее задание к уроку VPg06 курса "Профессия вайб-кодер" (Zerocoder), модуль 7 "Работа с памятью LLM".

## Описание

Персональный ассистент для MAX messenger, построенный на фреймворке **Haystack**.

Бот умеет:
- **Запоминать контекст** разговоров через векторную базу Pinecone
- **Вызывать инструменты** — агент сам решает, какой инструмент использовать:
  - Случайный факт о кошках (catfact.ninja API)
  - Картинка собаки + анализ породы через OpenAI Vision (dog.ceo API)
  - Текущая погода в любом городе (wttr.in API) — **новый инструмент**
- **Отвечать на вопросы** с учётом сохранённого контекста из прошлых разговоров

## Архитектура

```
Пользователь (MAX messenger)
        │
        ▼
    bot.py (maxapi)
        │
        ├── Pinecone (память)
        │     ├── Сохранение ТОЛЬКО сообщений пользователя
        │     └── Поиск релевантного контекста (косинусное сходство)
        │
        └── Haystack Agent (мозг)
              ├── OpenAI GPT (принятие решений + генерация ответа)
              └── Tools (инструменты)
                    ├── get_cat_fact — факт о кошках
                    ├── get_dog_image_with_analysis — картинка собаки + анализ
                    └── get_weather — погода (новый инструмент)
```

## Стек

- **Python 3.12+**
- **haystack-ai 2.27** — фреймворк для AI-агентов
- **maxapi** — MAX messenger SDK (вместо Telegram)
- **OpenAI API** — через прокси api.proxyapi.ru
- **Pinecone** — векторная база для долговременной памяти

## Структура проекта

```
VPg06_Personal_Assistant/
├── bot.py              — главный файл (MAX + Haystack Agent)
├── tools.py            — инструменты (@tool декоратор)
├── pinecone_manager.py — работа с векторной памятью Pinecone
├── requirements.txt    — зависимости
├── .env.example        — шаблон переменных окружения
└── README.md
```

## Установка и запуск

1. Клонировать репозиторий:
```bash
git clone https://github.com/Kentrus/VPg06_Personal_Assistant.git
cd VPg06_Personal_Assistant
```

2. Создать виртуальное окружение и установить зависимости:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

3. Скопировать `.env.example` в `.env` и заполнить ключи:
```bash
cp .env.example .env
```

4. Запустить бота:
```bash
python bot.py
```

## Переменные окружения

| Переменная | Описание |
|---|---|
| `PINECONE_API_KEY` | API-ключ Pinecone |
| `PINECONE_INDEX_NAME` | Имя индекса (по умолчанию `bot-memory`) |
| `OPENAI_API_KEY` | API-ключ OpenAI |
| `OPENAI_BASE_URL` | URL прокси (api.proxyapi.ru) |
| `MAX_BOT_TOKEN` | Токен бота MAX messenger |
| `LLM_MODEL` | Модель OpenAI (по умолчанию `gpt-4o-mini`) |

## Команды бота

| Команда | Описание |
|---|---|
| `/start` | Приветствие |
| `/help` | Список возможностей |
| `/clear` | Очистить историю разговоров |

## Выполнение требований ДЗ

| Требование | Реализация |
|---|---|
| Новый инструмент | `get_weather` — погода через wttr.in API |
| Обновлённый системный промпт | Описаны все 3 инструмента в `SYSTEM_PROMPT` |
| Только сообщения пользователя в Pinecone | `save_to_memory()` сохраняет только `user_text` |
| Контекст из Pinecone в ответах | `fetch_memory_context()` передаёт контекст агенту |
| Факт о кошках + собака + погода | Все 3 инструмента протестированы |
