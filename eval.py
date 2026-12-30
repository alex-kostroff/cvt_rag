# Импорт необходимых модулей и библиотек
import json, re, sys, time, statistics as st
import pandas as pd
from ask import retrieve, chunks, llm, SYSTEM

# Берём имя файла вопросов из команды запуска. Если оно не указано, используется questions.json.
QUESTIONS = sys.argv[1] if len(sys.argv) > 1 else "questions.json"
# Имя файла с результатами.
OUT = "eval_results.csv"
KS = (1, 3, 6, 10)       # значения k для метрики hit@k.
PAGE_TOL = 1             # допуск по странице (+-), на случай сдвига/перехода текста на соседнюю страницу
SLEEP = 4                # пауза между запросами к API (секунды), чтобы не упереться в лимит
# Фрагмент фразы отказа. По нему определяется, что система отказалась отвечать.
REFUSAL = "do not cover this"

# Инструкция для Gemini в роли оценщика.
JUDGE_SYSTEM = """You are a strict evaluator of a question-answering system over a textbook.
You get: QUESTION, REFERENCE answer (ground truth), EXCERPTS given to the system, and the SYSTEM ANSWER.
Return ONLY a JSON object with keys:
"correctness": 0, 1 or 2  (0 = wrong or contradicts reference, 1 = partially correct/incomplete, 2 = fully correct),
"faithful": true or false (true only if EVERY claim in the answer is supported by the EXCERPTS),
"reason": short explanation (max 25 words)."""

def page_hit(retrieved_pages, gold, tol=PAGE_TOL):
    # Перебираем все пары «страница найденного чанка, эталонная страница» и возвращает истину, если хотя бы одна пара различается не более чем на tol.
    return any(abs(p - g) <= tol for p in retrieved_pages for g in gold)

def first_hit_rank(hits, gold):
    # Идём по найденным фрагментам, нумеруя позиции с единицы. i индекс чанка, оценка реранкера игнорируется.
    for r, (i, _) in enumerate(hits, 1):
        # Возвращаем позицию первого фрагмента, попавшего на нужную страницу.
        if page_hit(chunks[i]["pages"], gold):
            return r
    # Если ни один не подошёл.
    return None

# Для каждого найденного чанка формируем блок [Excerpt N | раздел | pages [...]] и текст, затем склеиваем блоки через пустую строку. Формат совпадает с ask.py, чтобы оценка проверяла ровно то, что видит модель в работе.
def build_context(hits):
    return "\n\n".join(
        f"[Excerpt {n+1} | {chunks[i]['section']} | pages {chunks[i]['pages']}]\n{chunks[i]['text']}"
        for n, (i, _) in enumerate(hits))

# Вызываем llm(...) с системным промптом SYSTEM и сообщением пользователя: фрагменты и вопрос. Возвращаем текст ответа.
def generate(q, hits):
    return llm([{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Excerpts:\n{build_context(hits)}\n\nQuestion: {q}"}])

def judge(q, ref, hits, ans):
    # Собираем для судьи полный набор данных.
    msg = f"QUESTION: {q}\n\nREFERENCE: {ref}\n\nEXCERPTS:\n{build_context(hits)}\n\nSYSTEM ANSWER:\n{ans}"
    # Получаем его ответ.
    raw = llm([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": msg}])
    # Вырезаем из ответа JSON (флаг re.S позволяет строке занимать несколько линий). Это нужно, потому что модель иногда добавляет вокруг JSON пояснения или разметку.
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        # Разбираем JSON.
        return json.loads(m.group(0))
    except Exception:
        # На любой сбой возвращаем словарь с None и пометкой «judge parse error». Из-за этого один неудачный ответ судьи не обрывает весь прогон.
        return {"correctness": None, "faithful": None, "reason": "judge parse error: " + raw[:80]}

def main():
    # Читаем вопросы.
    qs = json.load(open(QUESTIONS, encoding="utf-8"))
    # Сюда копятся результаты по вопросам.
    rows = []
    # Перебираем вопросы с номером с единицы.
    for n, item in enumerate(qs, 1):
        # Берём текст и эталонные страницы.
        q, gold = item["question"], item.get("pages", [])
        # По умолчанию вопрос считается имеющим ответ.
        answerable = item.get("answerable", True)
        # Ищем 10 лучших чанков, чтобы хватило для hit@10.
        hits = retrieve(q, top=max(KS))
        # Начало строки результата: номер, вопрос, признак, эталонные страницы и страницы первых 6 найденных чанков (для просмотра в CSV).
        row = {"id": n, "question": q, "answerable": answerable, "gold_pages": gold,
               "top_pages": [chunks[i]["pages"] for i, _ in hits[:6]]}

        # --- метрики поиска (только для вопросов с ответом в книге) ---
        if answerable and gold:
            # Позиция первого попадания.
            rank = first_hit_rank(hits, gold)
            for k in KS:
                # Для каждого k записываем 1, если нужная страница вошла в топ-k, иначе 0.
                row[f"hit@{k}"] = int(rank is not None and rank <= k)
            # Обратный ранг для MRR (1 для первой позиции, 0.5 для второй, 0 если не найдено).
            row["rr"] = 1 / rank if rank else 0.0
        # --- генерация: на самом деле используем TOP_K из конфига ---
        from config import TOP_K
        # В промпт идут только TOP_K фрагментов, как в рабочем режиме. Остальные нужны лишь для метрик.
        used = hits[:TOP_K]
        # Получаем ответ.
        ans = generate(q, used)
        # Сохраняем его.
        row["answer"] = ans
        # Проверка отказа по подстроке без учёта регистра.
        refused = REFUSAL in ans.lower()
        # записываем 1 или 0.
        row["refused"] = int(refused)
        if answerable:
            # Если вопрос с ответом: j = judge(...) вызывает судью.
            j = judge(q, item.get("reference", ""), used, ans)
            # В строку записываются correctness, faithful, judge_reason. false_refusal равен 1, если система отказалась при наличии ответа в книге.
            row.update({"correctness": j.get("correctness"), "faithful": j.get("faithful"),
                        "judge_reason": j.get("reason")})
            row["false_refusal"] = int(refused)
        else:
            # Если ответа нет.
            row["correct_refusal"] = int(refused)
        # Добавляем строку в список.
        rows.append(row)
        # Показываем прогресс. flush=True выводит строку сразу.
        print(f"[{n}/{len(qs)}] hit@{TOP_K}={row.get(f'hit@{TOP_K}', '-')} refused={refused} corr={row.get('correctness')}", flush=True)
        # Пауза между вопросами.
        time.sleep(SLEEP)

    # Собираем таблицу
    df = pd.DataFrame(rows)
    # Cохраняем её. Кодировка с BOM нужна, чтобы Excel правильно показывал кириллицу.
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    # Делим вопросы на группы с ответом и без.
    A = df[df.answerable]
    U = df[~df.answerable]
    print("\n===== ИТОГИ =====")
    print(f"Вопросов: {len(df)} (с ответом: {len(A)}, без ответа: {len(U)})")
    # Печатаем среднее по каждому hit@k (это доля попаданий, так как значения 0 и 1).
    for k in KS:
        if f"hit@{k}" in A:
            print(f"hit@{k}: {A[f'hit@{k}'].mean():.2f}")
    # Это MRR.
    if "rr" in A: print(f"MRR: {A['rr'].mean():.3f}")
    if "correctness" in A:
        # Убираем вопросы, где судья не вернул оценку. Затем выводятся средний балл и доля двоек.
        c = A["correctness"].dropna()
        print(f"Средняя корректность (0-2): {c.mean():.2f}; полностью верных: {(c==2).mean():.0%}")
        # Доля вопросов, где ответ целиком подтверждён фрагментами.
        print(f"Faithfulness: {A['faithful'].dropna().astype(bool).mean():.0%}")
        # Доля ложных отказов.
        print(f"Ложных отказов: {A['false_refusal'].mean():.0%}")
    if len(U) and "correct_refusal" in U:
        # Доля правильных отказов на вопросы без ответа. Блок срабатывает, только если такие вопросы есть.
        print(f"Корректных отказов на вопросы без ответа: {U['correct_refusal'].mean():.0%}")
    print(f"Подробности: {OUT}")

# Запускает main() только при выполнении python eval.py, а не при импорте.
if __name__ == "__main__":
    main()
