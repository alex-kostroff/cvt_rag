# Подключаем модуль для чтения переменных окружения
import os
# Берем путь к книге из переменной CVT_PDF. Если её нет, используется cvt.pdf в текущей папке.
PDF_PATH = os.getenv("CVT_PDF", "cvt.pdf")
# Сдвигаем номера страниц. Если печатный номер в книге не совпадает с индексом PDF, сюда пишется поправка. Значение приводится к числу.
PAGE_OFFSET = int(os.getenv("PAGE_OFFSET", "0"))
# Модель, превращающая текст в вектор для смыслового поиска.
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
# Модель-реранкер, которая пересортировывает найденные кандидаты по релевантности.
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
# Целевой размер фрагмента в токенах.
CHUNK_TOKENS = 350
# Сколько кандидатов берётся из каждого поиска и отдаётся реранкеру.
N_CAND = 30
# Сколько лучших фрагментов попадает в промпт.
TOP_K = 6
# Модели Gemini перебираются по порядку, если у предыдущей закончился лимит/ошибка
LLM_MODELS = os.getenv("LLM_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",")
# Адрес OpenAI-совместимого API Gemini. Благодаря ему работает библиотека openai.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"