# geometry-final: отправка финальных моделей эксп. 41 (Small Model Track)

**Не готово к отправке:** `server_features.py` не считает признаки, решение отвечает False на всё. Что нужно сделать — `experiments/geometry/final-models/README.md`, раздел «Отправка».

- `solution.py` — `are_robust`: модель `artifacts/final_<net>.pkl` (по `model_id`), признаки из `server_features.extract`, ответ `Final.is_robust`. Нет признаков → False.
- `aimo_final.py` — классы моделей (копия из `experiments/geometry/final-models`).
- `artifacts/` — основные версии моделей. Замена модели — подложить другой pkl из `final-models` под тем же именем.
- `small.txt` — метка Small Model Track.
- Сборка и проверка: `python experiments/geometry/code/pack41.py pack`, затем `check` → `dist/geometry-final.zip` (вне Git).
