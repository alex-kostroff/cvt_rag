# Скрипт запускается один раз. Он читает PDF, режет его на фрагменты и сохраняет индекс.

# Подключаем регулярные выражения, сохранение объектов, массивы, парсер PDF в Markdown и счётчик токенов.
import re, pickle, numpy as np, pymupdf4llm, tiktoken
# загружаем модель эмбеддингов.
from sentence_transformers import SentenceTransformer
# подтягиваем все настройки из config.py.
from config import *

# Создаём токенайзер.
enc = tiktoken.get_encoding("cl100k_base")
# Короткая функция: сколько токенов в тексте.
ntok = lambda s: len(enc.encode(s))

# Разбор PDF. Превращаем книгу в список страниц. Каждая страница содержит текст в Markdown и метаданные. page_chunks=True оставляет разбивку по страницам, а use_ocr=False отключает долгое повторное распознавание. В запасном варианте except TypeError включается упрощённый режим use_layout(False).
try:
    pages = pymupdf4llm.to_markdown(PDF_PATH, page_chunks=True, use_ocr=False)
except TypeError:
    pymupdf4llm.use_layout(False)   # старый быстрый режим без layout/OCR
    pages = pymupdf4llm.to_markdown(PDF_PATH, page_chunks=True)

# Создаём список абзацев и словарь текущей иерархии заголовков (уровень → название).
blocks, path = [], {}
# Перебираем страницы с их порядковым номером.
for idx, p in enumerate(pages):
    # Читаем метаданные страницы.
    md = p.get("metadata", {})
    # Определяем номер страницы. В новых версиях библиотеки ключ page_number (с единицы), в старых page (с нуля, поэтому прибавляется 1). Если ключей нет, номер берётся из порядка.
    if "page_number" in md: page_no = md["page_number"]
    elif "page" in md: page_no = md["page"] + 1
    else: page_no = idx + 1
    # Применяем наш сдвиг.
    page_no += PAGE_OFFSET
    # Делим текст страницы на абзацы по пустым строкам.
    for para in re.split(r"\n{2,}", p["text"]):
        # Убираем пробелы по краям.
        para = para.strip()
        # Пропускаем пустые абзацы и строки, состоящие только из числа из 1–3 цифр (номера страниц).
        if not para or re.fullmatch(r"\d{1,3}", para):
            continue
        # Проверяем, не заголовок ли это (в Markdown он начинается с #).
        m = re.match(r"^(#{1,4})\s+(.*)", para)
        # Если это заголовок
        if m:
            # Вычисляем уровень.
            lvl = len(m.group(1)) 
            # Удаляем заголовки того же и более глубоких уровней.
            path = {k: v for k, v in path.items() if k < lvl}
            # Записываем новый заголовок без символов оформления.
            path[lvl] = m.group(2).strip("*# ")
            # Пропускаем дальнейшую обработку: заголовок не становится отдельным блоком, а лишь меняет текущий раздел.
            continue
        # Сохраняем обычный абзац с номером страницы, строкой раздела вида «Глава > Подраздел» и текстом.
        blocks.append({"page": page_no,
                       "section": " > ".join(path[k] for k in sorted(path)),
                       "text": para})

# Нарезка на чанки.
# Готовим итоговый список, текущий накапливаемый чанк и счётчик его токенов.
chunks, cur, cur_t = [], [], 0
# Сохраняем текущий чанк: берём раздел первого абзаца, список страниц и склеенный текст.
def emit():
    if cur:
        chunks.append({"section": cur[0]["section"],
                       "pages": sorted({b["page"] for b in cur}),
                       "text": "\n".join(b["text"] for b in cur)})
# Считаем размер абзаца.
for b in blocks:
    t = ntok(b["text"])
    # Проверяем, что раздел сменился. Тогда чанк сохраняется (emit()), а накопление начинается заново, чтобы разные разделы не смешивались.
    if cur and b["section"] != cur[0]["section"]:
        emit(); cur, cur_t = [], 0
    # Проверяем, что чанк переполнится. Тогда он сохраняется, а новый начинается с последнего абзаца старого, чтобы был нахлёст.
    elif cur and cur_t + t > CHUNK_TOKENS:
        emit(); cur, cur_t = [cur[-1]], ntok(cur[-1]["text"])
    # Добавляем абзац в текущий чанк.
    cur.append(b); cur_t += t
# После цикла сохраняем остаток.
emit()

# Эмбеддинги и сохранение.
# Перед текстом ставит название раздела, чтобы модель учитывала контекст.
texts = [f"{c['section']}\n{c['text']}" for c in chunks]
# Загружаем модель.
model = SentenceTransformer(EMBED_MODEL)
# Считаем векторы партиями по 32. Нормализация позволяет потом использовать простое скалярное произведение как меру сходства.
emb = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True)

# Сохраняем чанки и тексты в chunks.pkl.
pickle.dump({"chunks": chunks, "texts": texts}, open("chunks.pkl", "wb"))
# Сохраняем векторы.
np.save("emb.npy", emb)
# Записываем читаемый файл для проверки чанков вручную.
with open("chunks_preview.txt", "w", encoding="utf-8") as f:
    for i, c in enumerate(chunks):
        f.write(f"=== #{i} | {c['section']} | pages {c['pages']}\n{c['text']}\n\n")
# Выводим число чанков.
print(f"Готово: {len(chunks)} чанков. Проверьте chunks_preview.txt")
