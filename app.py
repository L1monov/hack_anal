# app.py
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import PlainTextResponse
from gpt import get_answer_gpt

app = FastAPI(title="Resume vs Vacancy Matcher API")

@app.post("/analyze", response_class=PlainTextResponse)
async def analyze(
    resume: UploadFile = File(..., description="Файл резюме в PDF"),
    prompt_vacancy: str = Form(..., description="Текст вакансии/требований"),
) -> str:
    """
    Принимает:
      - resume: PDF-файл резюме (multipart/form-data)
      - prompt_vacancy: описание вакансии (строка)
    Возвращает:
      - текст — РОВНО то, что вернул GPT (например, '87').
    """

    # Базовая проверка файла
    if not resume.filename:
        raise HTTPException(status_code=400, detail="Не передан файл резюме")

    # Разрешаем только PDF (по вашему требованию)
    filename = resume.filename.lower()
    ctype = (resume.content_type or "").lower()
    if not (filename.endswith(".pdf") or ctype == "application/pdf"):
        raise HTTPException(status_code=400, detail="Ожидается PDF-файл (.pdf)")

    # Читаем файл в память
    resume_bytes = await resume.read()
    if not resume_bytes:
        raise HTTPException(status_code=400, detail="Файл резюме пустой или не прочитан")

    # Отправляем в GPT и возвращаем ответ как есть (PlainTextResponse)
    gpt_answer = await get_answer_gpt(
        prompt_vacancy=prompt_vacancy,
        file_name=resume.filename,
        file_bytes=resume_bytes,
    )
    return gpt_answer

# Локальный запуск:
# uvicorn app:app --reload --port 8000
