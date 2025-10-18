# gpt.py
import os
from io import BytesIO
from typing import Optional
from openai import AsyncOpenAI

# Требования:
#   pip install openai
# И обязательно:
#   переменная окружения OPENAI_API_KEY должна быть установлена
# os.environ["OPENAI_API_KEY"] = ""


async def get_answer_gpt(
    prompt_vacancy: str,
    file_name: Optional[str],
    file_bytes: bytes,
) -> str:
    """
    Отправляет в GPT:
      - текст вакансии (prompt_vacancy)
      - файл резюме (file_bytes, pdf)
    Возвращает РОВНО текстовый ответ модели.
    """

    client = AsyncOpenAI()

    # Загружаем файл в OpenAI Files API
    buf = BytesIO(file_bytes)
    buf.name = file_name or "resume.pdf"

    uploaded_file = await client.files.create(
        file=buf,
        purpose="assistants",  # пригодно для Responses/Assistants API
    )

    # Инструкции (системное поведение)
    instructions = (
        "Ты аналитик по резюме. Получишь описание вакансии и файл резюме (PDF). "
        "Сравни кандидата с требованиями и оцени соответствие в процентах. "
        "Верни ТОЛЬКО одно число (целые проценты), без знака % и без дополнительного текста."
    )

    # Формируем вход для Responses API: текст + файл
    response = await client.responses.create(
        model="gpt-4.1",  # модель с поддержкой файлового ввода в Responses API
        instructions=instructions,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Вакансия:\n"
                            f"{prompt_vacancy}\n\n"
                            "Резюме приложено PDF-файлом. "
                            "Ответь только числом соответствия (в процентах), без лишних символов."
                        ),
                    },
                    {
                        "type": "input_file",
                        "file_id": uploaded_file.id,
                    },
                ],
            }
        ],
    )

    # Получаем единый текстовый вывод
    answer_text = response.output_text or ""
    return answer_text.strip()
