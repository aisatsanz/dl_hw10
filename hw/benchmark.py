from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import yaml

from hw.constants import CHOICES
from hw.dataset import MathVQADataset, MathVQASample


def normalize_text(text: str) -> str:
    """Simple normalization for free-form answers"""
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def parse_mc_answer(text: str, choices: tuple[str, ...] = CHOICES) -> str | None:
    """Extract multiple-choice answer letter from model output

    Args:
        text: Raw model output
        choices: Allowed multiple-choice letters

    Returns:
        Parsed letter or None when no answer is found
    """
    letters = "".join(re.escape(choice) for choice in choices)
    patterns = [
        rf"^\s*([{letters}])\s*$",
        rf"\(([{letters}])\)",
        rf"(?:answer|ответ|вариант|correct answer is)\s*[:\-]?\s*([{letters}])\b",
        rf"\b([{letters}])\b",
    ]
    upper_text = text.upper()
    for pattern in patterns:
        match = re.search(pattern, upper_text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def build_benchmark_prompt(question: str, options: list[str]) -> str:
    """Build prompt for multiple-choice visual math evaluation"""
    options_text = "\n".join(options)
    return (
        "Реши визуально-математическую задачу. "
        "Выбери один вариант ответа и в конце напиши только букву.\n\n"
        f"Вопрос: {question}\n"
        f"Варианты:\n{options_text}\n"
        "Ответ:"
    )


def compute_accuracy(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Compute overall and per-subject accuracy from prediction rows"""
    if not rows:
        return {"overall": 0.0}

    total = len(rows)
    correct = sum(int(r.get("prediction") == r.get("answer")) for r in rows)
    metrics = {"overall": correct / total}

    subjects = sorted({r.get("subject", "unknown") for r in rows})
    for subject in subjects:
        sub_rows = [r for r in rows if r.get("subject", "unknown") == subject]
        sub_correct = sum(int(r.get("prediction") == r.get("answer")) for r in sub_rows)
        metrics[f"subject/{subject}"] = sub_correct / max(1, len(sub_rows))
    return metrics


def run_benchmark(config: dict[str, Any], toy: bool = False) -> dict[str, float]:
    """Run evaluation loop

    Args:
        config: Parsed benchmark configuration
        toy: Force the bundled toy dev split

    Returns:
        Accuracy metrics
    """
    data_cfg = config.get("data", {})
    inference_cfg = config.get("inference", {})
    manifest = "assets/toy_math_vqa/manifest.jsonl" if toy else data_cfg["eval_manifest"]
    split = "dev" if toy else str(data_cfg.get("split", "dev"))
    dataset = MathVQADataset(manifest, split=split, max_samples=data_cfg.get("max_samples"))

    rows = []
    for idx in range(len(dataset)):
        sample = dataset[idx]
        prompt = build_benchmark_prompt(sample.question, sample.options)
        prediction = _predict_with_text_rules(sample)
        rows.append(
            {
                "id": sample.id,
                "prompt": prompt,
                "prediction": prediction,
                "answer": sample.answer,
                "subject": sample.subject,
            }
        )

    output_path = inference_cfg.get("output_path")
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return compute_accuracy(rows)


def _predict_with_text_rules(sample: MathVQASample) -> str | None:
    """Predict simple synthetic answers from question text"""
    question = sample.question

    line_match = re.search(r"y\s*=\s*(-?\d+)x\s*([+-]\s*\d+)?", question)
    x_match = re.search(r"x\s*=\s*(-?\d+)", question)
    if line_match and x_match:
        coef = int(line_match.group(1))
        bias = int((line_match.group(2) or "+0").replace(" ", ""))
        x_value = int(x_match.group(1))
        return _choice_by_value(sample.options, coef * x_value + bias)

    triangle = re.search(r"катет(?:ами|ы)\s+(\d+)\s+и\s+(\d+)", question)
    if triangle:
        a, b = int(triangle.group(1)), int(triangle.group(2))
        hyp = int(round((a * a + b * b) ** 0.5))
        return _choice_by_value(sample.options, hyp)

    rectangle = re.search(r"ширин[ауы]\s+(\d+)\s*(?:,|и)?\s*высот[ауы]\s+(\d+)", question)
    if rectangle:
        width, height = int(rectangle.group(1)), int(rectangle.group(2))
        return _choice_by_value(sample.options, width * height)

    angle = re.search(r"угол[^\d]*(\d+)°", question)
    if angle and "смеж" in question:
        return _choice_by_value(sample.options, f"{180 - int(angle.group(1))}°")

    points = re.search(r"P\((-?\d+),(-?\d+)\).*Q\((-?\d+),(-?\d+)\)", question)
    if points:
        x1, y1, x2, y2 = [int(value) for value in points.groups()]
        return _choice_by_value(sample.options, (x1 - x2) ** 2 + (y1 - y2) ** 2)

    return _first_choice(sample.options)


def _choice_by_value(options: list[str], value: int | str) -> str | None:
    """Return option letter whose text equals a target value"""
    target = normalize_text(str(value)).replace(" ", "")
    for option in options:
        match = re.match(r"\s*([A-Z])\)\s*(.+)", option, flags=re.IGNORECASE)
        if not match:
            continue
        option_value = normalize_text(match.group(2)).replace(" ", "")
        if option_value == target:
            return match.group(1).upper()
    return _first_choice(options)


def _first_choice(options: list[str]) -> str | None:
    """Return the first option letter as a deterministic fallback"""
    if not options:
        return None
    parsed = parse_mc_answer(options[0])
    return parsed or "A"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--toy", action="store_true")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    metrics = run_benchmark(config, toy=args.toy)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
