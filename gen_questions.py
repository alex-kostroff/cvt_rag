# Подключаем необходимые библиотеки и модули
import json, random, re, sys
from ask import chunks, llm

# Число вопросов берётся из первого аргумента команды (python gen_questions.py 30). Если аргумента нет, по умолчанию 30.
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
# Фиксирует генератор случайных чисел. Благодаря этому при повторном запуске выбираются те же фрагменты.
random.seed(7)

# Собираем индексы чанков, длина текста которых больше 600 символов. Короткие фрагменты (заголовки, подписи, обрывки) пропускаются, потому что по ним не получится содержательного вопроса.
pool = [i for i, c in enumerate(chunks) if len(c["text"]) > 600]
# Список, в который накапливаются готовые вопросы.
out = []
# Инструкция для модели.
PROMPT = """From the textbook excerpt below write ONE specific question that can be answered ONLY from this excerpt,
without mentioning "the excerpt" or "the text". Then write a short reference answer (1-3 sentences).
Return ONLY JSON: {"question": "...", "reference": "..."}"""
# Выбираем случайные чанки без повторов. min(N, len(pool)) защищает от ошибки, если нужных чанков меньше, чем запрошено.
for i in random.sample(pool, min(N, len(pool))):
    # Берём сам чанк (словарь с текстом, разделом и страницами).
    c = chunks[i]
    # Защищаем цикл: если один вопрос не получился, скрипт идёт дальше.
    try:
        # Отправляем модели системный промпт и текст чанка. c["text"][:2500] обрезает фрагмент до 2500 символов, чтобы не раздувать запрос.
        raw = llm([{"role": "system", "content": PROMPT},
                   {"role": "user", "content": c["text"][:2500]}])
        # Вырезаем из ответа часть между первой { и последней }
        j = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    # При любой ошибке (сбой API, неверный JSON) печатаем номер чанка и причину и переходим к следующему.
    except Exception as e:
        print("skip", i, e); continue
    # Добавляем запись в формате eval.py
    out.append({"question": j["question"], "pages": c["pages"], "answerable": True,
                "reference": j["reference"], "chunk_id": i})
    # Показываем прогресс: номер вопроса и его текст. flush=True выводит строку сразу.
    print(len(out), j["question"], flush=True)
# Записываем список в файл. ensure_ascii=False сохраняет не-ASCII символы как есть, а indent=2 делает файл читаемым.
json.dump(out, open("questions_auto.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
# Напоминание о том, что нужно проверить файл вручную и добавить вопросы без ответа.
print("Сохранено questions_auto.json — ПРОВЕРЬТЕ вручную и добавьте 5-10 вопросов без ответа.")
