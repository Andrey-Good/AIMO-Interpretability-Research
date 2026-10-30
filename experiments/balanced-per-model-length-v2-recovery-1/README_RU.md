# Balanced length v2: исправленный защищённый запуск

Статус: разрешённая восстановленная серия завершена,456component fits/122400эпох,
exit0,155,28с. Локально принят root с ограничениями после свежей независимой POST;
новый ZIP не отправлен, браузерная загрузка заблокирована. Приёмка записана отдельно
в `accepted-receipt.json`; рассмотренный числовой `result.json` не изменён.
Фактические результаты и ограничения: [report_RU.md](C:/Dev/AIMO-Interpretability-Challenge-2026/experiments/balanced-per-model-length-v2-recovery-1/report_RU.md).

Неудачная попытка 12:59:43UTC закончилась за3,0196с до fit. Причина подтверждена:
Windows `.venv` redirector имел иной PID, чем фактический Python. Все её файлы,
PRE, исходники, рецензия и квитанции сохранены побайтно в приватном архиве.

Новый launcher использует фактический `sys._base_executable`, сохраняя `.venv`
через Windows launcher marker. Полная атомарная квитанция создаётся до запуска;
дочерний процесс ожидает известный PID до5с и проверяет PID/parent, nonce, anchor,
интерпретатор, окружение CPU и SHA пакета. Успех требует подтверждённой identity
и готового POST. No-op прошёл; forged nonce/PID и ранний exit0 отклонены до fit.
В технических тестах нет optimizer/forward/GPU.

Loss, scalar/base-family scaler, BA selection, grids/seeds, данные и все folds
не изменены; проверены byte/AST identity. Qwen/Olmo/GPT обучены с balanced
loss; DeepSeek сохранён точно, Skywork остаётся фиксированной SHA-монеткой.
Main/Small ZIP отличаются только пустым `small.txt`; публикация не выполнялась.

Новая попытка явно ограничена570с search/1170с total, резерв30с из прежних600/1200
оставлен для завершённой неудачной попытки и технических проверок. Старый якорь
не переписан; новый создан после свежего разрешения:13:36:28,660228UTC,
actual runtime PID40288. Автоповтора нет.

[Новый PRE](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/balanced-per-model-length-v2-recovery-1/pre-packet.json),
[техническая квитанция](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/balanced-per-model-length-v2-recovery-1/technical-recovery-receipt.json),
[архив неудачной попытки](C:/Dev/AIMO-Interpretability-Challenge-2026/.runtime/balanced-length-failed-attempts/20261006T125943-pre1a3b69c1/archive-receipt.json).
Научный план и формула: [balanced v2](C:/Dev/AIMO-Interpretability-Challenge-2026/experiments/balanced-per-model-length-v2/README_RU.md).
Текущий код: [features](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_features.py),
[predictor](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_predictor.py),
[experiment](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2_experiment.py),
[support](C:/Dev/AIMO-Interpretability-Challenge-2026/research/balanced_per_model_length_v2__support.py).
