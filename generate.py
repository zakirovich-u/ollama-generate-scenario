
import argparse
import sys
from pathlib import Path
from typing import Literal

import ollama
from pydantic import BaseModel, Field, ValidationError


class Scenario(BaseModel):
    title: str = Field(min_length=1)
    type: Literal["positive", "negative"]
    preconditions: str
    steps: list[str] = Field(min_length=1)
    expected_result: str = Field(min_length=1)


class ScenarioList(BaseModel):
    scenarios: list[Scenario]


def generate_scenarios(count: int, model: str) -> list[Scenario]:
    positive = count // 2
    negative = count - positive

    prompt = f"""
Ты QA-инженер, тестирующий форму регистрации пользователя.

Форма содержит:
- поле имени пользователя;
- поле пароля;
- поле подтверждения пароля;
- кнопку «Зарегистрировать».

Сгенерируй ровно {count} уникальных тестовых сценариев:
- позитивных: {positive};
- негативных: {negative}.

Для каждого сценария укажи:
- название;
- тип (positive или negative);
- предусловия;
- последовательность шагов с тестовыми данными;
- ожидаемый результат.

Пиши на русском языке.
Не добавляй поля, отсутствующие в описании формы.
Не выдумывай конкретные ограничения длины пароля
или другие неописанные бизнес-требования.

Верни результат в формате JSON согласно заданной схеме.
"""

    for _ in range(3):
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            format=ScenarioList.model_json_schema(),
            think=False,
            options={"temperature": 0.2},
            keep_alive=0,
        )

        try:
            result = ScenarioList.model_validate_json(
                response.message.content
            )
        except ValidationError:
            continue

        scenarios = result.scenarios

        actual_positive = sum(
            s.type == "positive" for s in scenarios
        )

        titles = {
            s.title.strip().casefold() for s in scenarios
        }

        if (
            len(scenarios) == count
            and actual_positive == positive
            and len(titles) == count
        ):
            return scenarios

    raise RuntimeError(
        "Не удалось получить корректный набор сценариев "
        "за три попытки."
    )


def render_markdown(scenarios: list[Scenario]) -> str:
    lines = ["# Тестовые сценарии формы регистрации", ""]

    for index, scenario in enumerate(scenarios, start=1):
        scenario_type = (
            "Позитивный"
            if scenario.type == "positive"
            else "Негативный"
        )

        lines.extend([
            f"## TC-{index:03d}. {scenario.title}",
            "",
            f"**Тип:** {scenario_type}",
            "",
            f"**Предусловия:** {scenario.preconditions}",
            "",
            "**Шаги:**",
            "",
        ])

        for step_index, step in enumerate(
            scenario.steps, start=1
        ):
            lines.append(f"{step_index}. {step}")

        lines.extend([
            "",
            "**Ожидаемый результат:**",
            "",
            scenario.expected_result,
            "",
            "---",
            "",
        ])

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Генератор тестовых сценариев через Ollama"
    )

    parser.add_argument(
        "count",
        type=int,
        help="Количество сценариев",
    )

    parser.add_argument(
        "--model",
        default="qwen3.5:4b",
        help="Название модели Ollama",
    )

    parser.add_argument(
        "--output",
        default="scenarios.md",
        help="Путь к выходному Markdown-файлу",
    )

    args = parser.parse_args()

    if args.count < 2:
        parser.error(
            "Необходимо минимум два сценария "
            "для покрытия обоих типов."
        )

    try:
        print(f"Генерация {args.count} сценариев...")

        scenarios = generate_scenarios(
            args.count, args.model
        )

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)

        output.write_text(
            render_markdown(scenarios),
            encoding="utf-8",
        )

        print(f"Сценарии сохранены: {output}")

    except (ConnectionError, ollama.ResponseError,
            RuntimeError, OSError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
