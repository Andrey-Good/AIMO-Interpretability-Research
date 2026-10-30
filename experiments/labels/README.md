# Ветка labels: собственная разметка устойчивости

Вопрос: какие из 209 задач устойчивы к возмущениям для каждой из моделей соревнования.

| Папка | Что | Итог |
|---|---|---|
| [01-multi-model-20261028/](01-multi-model-20261028/README.md) | Qwen3.5-4B, Skywork-OR1-Math-7B, Olmo-3-7B-Think размечены тем же способом, что DeepSeek (4 адаптивных прохода, Molab ×6 GPU, 26–28.10); плюс метки по правилу организаторов на порогах 0.10/0.20/0.30, жёсткие и вероятностные | Финал: qwen 196/6/7, skywork 183/3/23, olmo 185/7/17 (robust/nonrobust/band); org-style: robust 120–174, nonrobust на 0.30 всего 2–9 задач |

Код: [01-multi-model-20261028/code/](01-multi-model-20261028/code/README.md) (копия из `.runtime`, 30.10). Сырые ответы и оценки (`answers/`, `grades-*.json`) — только локально: `C:\Dev\AIMO-Interpretability-Challenge-2026\.runtime\multi-labels-20261026\`.

Выгрузка ответов DeepSeek для команды (25.10): [share-answers-20261025/](share-answers-20261025/README.md).
