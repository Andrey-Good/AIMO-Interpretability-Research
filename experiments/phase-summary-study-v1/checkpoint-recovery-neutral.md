# Технический пакет восстановления calibration

Actual calibration закончилась с returncode1 после первого geometry fit:
PermissionError/WinError5 на replace last.pt.tmp→last.pt. Это отказ checkpoint IO,
не NaN/OOM. Supervisor36204/child40696 вышли; JobObject cleanup complete.
Доступ из другого процесса мог кратко блокировать замену; конкретный блокирующий
процесс не установлен. Чужие процессы не прекращались.

Failed attempt `f415d19cf1aeabb711ade02fd4ffbc6b84b5ad20724541e735dabf84b28a6a34`
за5.615s выполнил42epochs. Readonly load: last.pt epoch41, last.pt.tmp epoch42,
оба303513B; history42epochs. Epoch42 не содержит полного IOtiming из-за ошибки.
Receipt/checkpoints/RNG/history сохранены; h/joint fits отсутствуют.
Exact исходные calibration code/packet/gate архивированы приватно.

Подготовленные исправления не меняют inputs/labels/folds/нейросеть/порядок batches/
optimizer/loss/выбор checkpoint/метрики. Same-IO atomicreplace retries bounded1.92s
не повторяют optimizer steps; persistent failure сохраняет оба файла и прерывает fit.
Добавлена per-epoch GPU memory telemetry и stop при actualfree<2500MiB.
Original budget проверяется против packet и неизменных исходных чисел при gate/launch;
изменение deadline/start/budget либо автоматическое extension отвергается.
Longer/adaptive forecast admission clamp>=160epochs исправлен.

Тесты без scientific fits: transient IO retry, persistent failure сохранение обоих
состояний,100actual Windows replace, budget mutation actual/packet rejection,
80-epoch synthetic calibration fixture резервирует160 для longer/adaptive,
train-only scaler и exact frozen splits. Новых optimizer steps не было.

Новый packet SHA256:
`def64680e23186863a81e4eb81e613bbc37a81c6fc6702b4bad12693b1c4122c`.
Actual attempts5=4completed pilot+1failed calibration. Новый training-speed forecast
по-прежнему отсутствует; он будет создан только после трёх completed calibration.
Старый gate отвергает изменённый packet/code. Полная серия не одобрена.

Для экономного восстановления предлагается явно разрешить три новые calibration
attempts на исправленном коде (max8 total), сохранив failed42 как отрицательную попытку.
Geometry42 заняли5.6s, поэтому bounded повтор с исходным seed дешевле реализации и
проверки нового optimizer-resume пути. Это предложение, не действующее разрешение.
Альтернативный explicit hash-bound resume checkpoint42 потребует отдельного кода,
проверки RNG/optimizer equivalence и решения о missing IOtiming.
Обе альтернативы сохраняют original deadline1791175639.9424725 и3representative
completed calibration; никаких научных fits до нового root gate.
