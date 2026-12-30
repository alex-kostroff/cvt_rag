# Скрипт отвечает на вопросы, использует готовый индекс и вызывает Gemini.

# Импорты необходимых библиотек
import os, re, sys, time, pickle, numpy as np
# Поиск по ключевым словам.
from rank_bm25 import BM25Okapi
# Библиотека для работы с моделями эмбеддингов и реранкером.
from sentence_transformers import SentenceTransformer, CrossEncoder
# OpenAI-совместимый клиент для запросов к API Gemini.
from openai import OpenAI
from config import *

# Загрузка.
d = pickle.load(open("chunks.pkl", "rb"))
# Читаем чанки.
chunks, texts = d["chunks"], d["texts"]
# Читаем векторы.
emb = np.load("emb.npy")
# Загружаем ту же модель эмбеддингов, что и при индексации.
embedder = SentenceTransformer(EMBED_MODEL)
# Загружаем реранкер.
reranker = CrossEncoder(RERANK_MODEL)
# Разбиваем текст на слова в нижнем регистре.
tok = lambda s: re.findall(r"\w+", s.lower())
# Cтроим индекс по ключевым словам.
bm25 = BM25Okapi([tok(t) for t in texts])
# Создаём клиент, направленный на Gemini. Без переменной с ключом здесь будет KeyError.
client = OpenAI(api_key=os.environ["GEMINI_API_KEY"], base_url=GEMINI_BASE_URL, timeout=60, max_retries=0)

# Объединение результатов: функция rrf.
def rrf(lists, k=60):
    # Принимает несколько ранжированных списков. Для каждого документа суммирует 1/(k + позиция), где k=60 сглаживает влияние места. Затем сортирует документы по сумме. Так документ, найденный обоими методами, поднимается выше.
    s = {}
    for rl in lists:
        for r, i in enumerate(rl):
            s[i] = s.get(i, 0) + 1 / (k + r)
    return sorted(s, key=s.get, reverse=True)

# Поиск: функция retrieve.
def retrieve(q, n_cand=N_CAND, top=TOP_K):
    # Кодируем вопрос с префиксом, который рекомендован для этой модели.
    qv = embedder.encode("Represent this sentence for searching relevant passages: " + q,
                         normalize_embeddings=True)
    # Считаем сходство со всеми чанками и берёт топ по смыслу.
    dense = np.argsort(-(emb @ qv))[:n_cand].tolist()
    # Берёт топ по совпадению слов.
    sparse = np.argsort(-bm25.get_scores(tok(q)))[:n_cand].tolist()
    # Объединяем два списка.
    cand = rrf([dense, sparse])[:n_cand]
    # Оцениваем каждую пару «вопрос — чанк» точнее, чем эмбеддинги.
    sc = reranker.predict([(q, texts[i]) for i in cand])
    # Выбираем лучшие top, возвращается список (номер чанка, оценка).
    order = np.argsort(-sc)[:top]
    return [(cand[i], float(sc[i])) for i in order]

# Системный промпт SYSTEM
SYSTEM = """You answer questions about a Complete Vocal Technique (CVT) textbook.
Use ONLY the provided excerpts. Cite pages after each claim like (p. 45).
If the excerpts do not contain the answer, reply exactly: "The book excerpts I have do not cover this."
Do not add outside knowledge. Keep CVT terminology exactly as in the book. Answer in English."""

# Вызов модели: функция llm.
def llm(messages):
    last = None
    for model in LLM_MODELS:
        # Цикл по моделям из LLM_MODELS, для каждой до 3 попыток. temperature=0 делает ответы стабильными.
        for attempt in range(3):
            try:
                r = client.chat.completions.create(model=model.strip(), temperature=0, messages=messages)
                # Успех: возвращается текст ответа.
                return r.choices[0].message.content
            except Exception as e:
                last = e
                msg = str(e)
                if ("timeout" in msg.lower() or "timed out" in msg.lower()) and attempt < 2: time.sleep(2); continue
                # Ошибка 429: пауза и повтор. Любая другая ошибка: переход к следующей модели.
                if "429" in msg: time.sleep(5 * (attempt + 1)); continue
                break
    # Если все модели не сработали, выбрасывается RuntimeError с последней ошибкой.
    raise RuntimeError(f"LLM error: {last}")

# Функция ask.
def ask(q, show_sources=True):
    # Ищем подходящие чанки.
    hits = retrieve(q)
    # Собираем контекст: каждый фрагмент помечен номером, разделом и страницами.
    ctx = "\n\n".join(
        f"[Excerpt {n+1} | {chunks[i]['section']} | pages {chunks[i]['pages']}]\n{chunks[i]['text']}"
        for n, (i, _) in enumerate(hits))
    # Отправляем системный промпт и сообщение пользователя с фрагментами и вопросом.
    ans = llm([{"role": "system", "content": SYSTEM},
               {"role": "user", "content": f"Excerpts:\n{ctx}\n\nQuestion: {q}"}])
    if show_sources:
        # К ответу добавляется строка с номерами чанков, страниц и оценок реранкера. Это нужно для отладки.
        ans += "\n\n--- Retrieved: " + "; ".join(
            f"#{i} p.{chunks[i]['pages']} ({s:.2f})" for i, s in hits)
    return ans

# Выполняется только при запуске python ask.py. Если есть аргументы, отвечает на вопрос из них. Иначе работает интерактивный цикл: читает вопросы, пока не введено пустое значение, exit или quit.
if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(ask(" ".join(sys.argv[1:])))
    else:
        while True:
            q = input("\nQ> ").strip()
            if q in ("", "exit", "quit"): break
            print(ask(q))
