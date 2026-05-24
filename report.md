# Report

## Track

Выбранный трек:

```text
A. CPU-only
```

## Что реализовано

- [x] dataset.py
- [x] processor.py
- [x] model.py
- [x] train.py
- [x] benchmark.py

## Конфигурация

```text
config path: configs/track_a_cpu.yaml
seed: 42
device: cpu
dtype: float32
max_steps: 3, fast_train smoke run: 1 step
batch size: local_batch_size=1, global_batch_size=1
```

## Результаты

```text
public tests: pytest -q tests_public -> 14 passed
train loss: 8.3870 on one CPU smoke train_one_step
benchmark accuracy: toy dev overall=0.75, geometry=1.00, plots=0.00
```

## Использованные ресурсы

```text
CPU/GPU: CPU only
VRAM: not used
время обучения: fast_train completed in about 2 seconds locally
```

## Анализ ошибок

Приведите 3 ошибки модели:

1. Bar-chart value questions are not solved by the text-only fallback, because the requested value is visible only in the image
2. Max-bar questions need image structure parsing; without a trained visual model the fallback returns the first option
3. Matrix determinant questions are not handled by the rule baseline when matrix entries are only available in the image

## Комментарии



## Критерии оценивания

См. файл [`GRADING.md`](GRADING.md).
