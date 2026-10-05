# Сводки фаз → историческая устойчивость

Цель: проверить, какую предсказательную добавку дают фазовые средние и разброс
геометрии и h относительно длины и счётчиков фаз, затем проверить компрессию,
подмножества блоков и фаз и небольшие головы GRU/MLP.

## Фиксированные входы

Используются прежние 426 EOS решений / 72 семьи (36+36) и те же десять внешних
family folds. SHA исходной записи: ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475.
Текущий корпус содержит 428 решений; два новых не включаются. Все 426 полных H5
заново сверяются по SHA; manifest и шесть фазовых payload дополнительно сверяются.
Данные, метки, условия, прогнозы и checkpoint остаются приватными в .runtime.

Фазы: Q — вопрос по сохранённому q_mask; R/A — содержательные токены рассуждения
и ответа, без service и whitespace-only pieces; G — генерация при неподтверждённой
сегментации. В этих 426 случаях segmentation confirmed, поэтому G отсутствует
везде. Отсутствующая фаза не считается нулевой активацией. G сохраняется в исходном
наборе полей; отдельный G-only предиктор не даёт определённого сигнала и не обучается.

Шесть полей: phase_geometry_n[4], mean/m2[4,468=36×13]; phase_h_n[4],
mean/m2[4,147456=36×4096]. Счётчики geometry_n и h_n совпадают; после проверки
в голову входит один экземпляр. M2 — необработанная сумма квадратов отклонений;
выборочная дисперсия M2/(n−1) определена только при n>1. h — выход decoder block
после attention и MLP, до глобального final norm. Manifest.layers описывает sparse
snapshots и не сокращает 36 блоков фазовых сводок.

13 geometry channels: r2, a2, m2, ra, rm, am, a_plus_m2, h2, u2, ru, uh, rh,
h_minus_r2. Эти средние и дисперсии — геометрия нескольких residual/update векторов,
а не только нормы h. Здесь m2 как channel name отличается от суффикса Welford M2.

## Контроли и последовательность

Первый нейронный batch использует все средние, raw M2 и счётчики: geometry/h/joint,
по GRU и MLP. Базовые модели — прежние два логарифма длины и rich-counts: те же два
логарифма, log1p четырёх фазовых n, индикаторы n=0/n≤1. Последний набор получает
каждая all-fields модель. Есть и маленький MLP на этих же rich-counts.

Далее: mean+sample variance geometry/h/joint отдельно и с теми же rich-counts;
mean-only, variance-only, raw-M2-only; Q/R/A отдельно; размеры learned compression
16/32/64; равномерно сохранённые 12/18/36 block vectors. Mean/variance-only не имеет
явного длинового входа, но missingness и сами статистики могут сохранять длину.
Заявлять полное устранение длины нельзя.

GRU идёт по decoder blocks в исходном порядке. Это не временная GRU по токенам.
Общий learned linear compression перед GRU обучается только на train. MLP использует
среднее по сохранённым блокам как явно ограниченный простой baseline.

Fixed signed log для валидных координат; scaler — только текущие train families,
с равным весом семьи и варианта внутри семьи. Отсутствующие координаты заполняются
train mean; all-missing координаты дают нулевой стандартизованный вход. Z ограничен
±20. Ни PCA, ни отбор признаков на полном корпусе не выполняются.

## Обучение и оценка

Внутри каждого внешнего fold — три stratified family inner folds. Pooled inner
family logloss выбирает C=.1/1/10 у length/counts baseline и параметры кандидатов.
Case BCE имеет коэффициенты с равной суммой по семье; inference усредняет вероятности
вариантов, затем считает метрики по семьям. Primary: pooled family OOF logloss.
AUROC/AP/Brier/balanced accuracy(0.5), row metrics и mean-fold metrics публикуются
с отдельными названиями. Добавка к baseline оценивается на тех же 72 семьях.

10 epochs LR warmup; диагностическое обучение минимум80, максимум400; лучший
checkpoint выбирается начиная с эпохи1. Минимум диагностического обучения не
ограничивает пригодность checkpoint. Patience50 по inner logloss, ReduceLR
patience20/factor0.5; лучший checkpoint восстанавливается. Каждая эпоха сохраняет
train BCE, train family logloss, inner validation logloss/metrics и learning rate.
Отдельно отмечаются train plateau, validation plateau, overfit и достижение бюджета.
Выбранная внутри каждого fold all-fields модель получает inner-only longer diagnostic:
минимум160/максимум800, лучший checkpoint также пригоден с эпохи1.
Refit использует ровно медиану трёх inner best epochs (не меньше1), без floor80/160;
внешние метрики не управляют эпохами или остановкой.

После ограниченного пилота предложена техническая поправка LR: refit получает
pointwise median фактических learning-rate traces трёх winning inner folds.
Более короткий trace продолжается последним LR до заранее выбранного числа эпох.
Весь schedule сохраняется с selection freeze до первого outer prediction и
воспроизводится по эпохам без validation/test при refit. Это предложение требует
новой PRE-проверки; четыре исходных пилотных fit его не использовали.
Термин continuation выше означает новое обучение с увеличенным бюджетом, а не
восстановление optimizer из старого checkpoint.

## Autoresearch с защитой внешних семей

Заимствуются фиксированные входы/оценка, одна гипотеза на раунд и keep/discard/crash
журнал: https://github.com/karpathy/autoresearch и его program.md. Его бесконечный цикл,
пять минут и git reset здесь не применяются: согласован общий локальный предел12h,
а все отрицательные результаты и ошибки сохраняются.

После fixed inner batch каждого outer fold свежий GPT-6.1 Sol получает только его
inner packet; другой свежий Sol критикует предложенную конфигурацию. На fold разрешён
один раунд с одной сменой: GRU/MLP, compression, hidden, lr, weight decay, blocks или
phase subset из утверждённой сетки. Ни outer metrics, ни inner результаты другого fold
этому раунду не передаются. Все десять folds следуют одинаковому правилу. Решения и
epochs всех folds фиксируются до первого просмотра внешних прогнозов.

## Бюджет и проверка

38 фиксированных endpoints; 1260 inner fits включая C-grid baselines;30 longer,
30 adaptive и400 refits. Перед этим — четыре исходных пилотных fit без outer evaluation,
затем отдельная ограниченная калибровка максимум3fit после новой PRE и root gate.
Сначала свежая предварительная проверка Sol и сообщение замечаний пользователю, затем
пилот полного plateau режима: counts logistic и raw geometry/h/joint GRU. По фактическому
максимальному времени строится консервативный прогноз; главный чат решает ресурсный gate
до полной серии. Нельзя незаметно убрать folds, продолжить сверх12h или скрыть truncation.

12h начинается с первого scientific pilot launch. Планирование/подготовка до него не
съедает бюджет. В прогноз включены90min координации/review и60min финальной агрегации/
post-review. Тренировка прекращается при остатке60min. Существующая main .venv,
RTX3060Ti8GB, последовательные fits и резерв2500MiB; без скачивания моделей или других GPU.
Windows JobObject: child создаётся suspended, включается в job до resume. Абсолютный
внешний deadline и kill-on-close завершают только принадлежащие задаче процессы.
NaN/OOM/утечка останавливают серию. Неизвестное исчезновение процесса сначала расследуется;
checkpoint/история сохраняются, незавершённый exact fit не перезапускается вслепую.

Ресурсный gate после калибровки обязан содержать approved=true/full_series_approved=true,
workload_mode=anytime_endpoint_major и совпадающие SHA packet/plan/pilot/calibration/forecast, исходный absolute deadline и полный
список кандидатов. Отрицательный/неполный/stale gate отклоняется до fit. Каждый
actual fit дополнительно проверяет scope, code hashes и максимальное число попыток.
Allocator cap=(free−2500MiB)/total, без повышающей нижней границы.

Фактический пилот 2026-10-04: counts0.036s; geometry17.786s/138epochs;
h109.823s/130epochs; joint97.893s/130epochs. Три neural fits остановлены validation
plateau; это не доказывает оптимальность или качество на outer test. Пик allocated
до123139072B, reserved до142606336B. Supervisor завершился с returncode0 и очисткой job.
Полная серия не началась.

Усиленный workload forecast считает400epoch caps фиксированных neural endpoints,
800 для longer/adaptive, compression64/hidden32, фактический максимальный outer/
inner train-case ratio1.536585, сохранение all36blocks, расходы transfer/projection,
50% uncertainty reserve и90+60min coordination/finalization. Это документированная
reservation estimate, не доказанная верхняя граница wall time: исходный пилот имеет
только среднее seconds/epoch включая подготовку/checkpoint. Точная внешняя граница
12h обеспечивается JobObject. Для38 endpoints исходная CPU/transfer оценка около198.5h,
архивирована как HOLD_FULL_SERIES и не используется как прогноз resident implementation.
Способ исполнения требует явного решения главного чата;
состав/число folds и обещанные проверки не урезаются молча, deadline не расширяется.

## Текущая поправка: resident cache и равномерный порядок endpoints

Label-blind FP64 cache signed-log mean/rawM2/sample variance занимает6,049,500,672B.
Он сохраняет исходную арифметику: variance сначала приводится к FP32, затем log вFP64.
Scaler всё ещё обучается только на текущем train. Каждый fit один раз преобразует
входы и копирует FP32 tensor целиком вGPU; permutation, minibatch loss и градиенты
не меняются. На синтетическом CUDA примере значения, logits/loss и градиенты битово
совпали с прежней передачей minibatches; optimizer updates на научных данных не было.
При размещении cache проверяются его bytes,10×parameter bytes, два input minibatches
и512MiB workspace сверх2500MiB резерва. Перед каждым fit проверяется8GiB disk reserve.
Фактический no-fit профиль largest64/32: h cache1.831GB, joint1.837GB; total memory plan
2.603/2.610GB при доступных после резерва4.865GB. Это не замер скорости обучения.

Новая калибровка — ровно geometry/h/joint raw GRU, compression64/hidden32, maximum160
epochs, diagnostic minimum80, checkpoint eligible1. Split определяется largest outer
train и largest inner train case count с фиксированным tie break; outer fold7/inner3,
train262/validation126. Его quality не выбирает глобальные признаки/архитектуры.
После неё прогноз отдельно учитывает измеренные epoch/history/checkpoint расходы,
подготовку, фактический outer/inner ratio≥1.5,50% allowance и90+60min reserve.
Публикуются empirical,160-epoch и worst400/800 сценарии. Это прогноз, не гарантия времени;
исходный абсолютный deadline остаётся1791175639.9424725 Unix.

Core имеет12 endpoints: old_length/rich_counts/rich_counts_mlp, raw geometry/h/joint,
meanvar geometry/h/joint без explicitcounts и meanvar geometry/h/joint+samecounts.
Для каждого endpoint сначала завершаются inner selections всех10folds, затем refits
всех10folds; результаты426cases хранятся закрытыми от последующего выбора моделей.
Остальные26 endpoints остаются в плане. Допуск следующего endpoint зависит только от
оставшегося времени/прогноза/числа fits/места. Неполный endpoint и неисполненные имена
обязательно обозначаются; отсутствующие folds не выдаются за полный OOF.
Longer diagnostics и адаптивные rounds также идут единообразно по всем10folds.
Inner packets используют только полный одинаковый набор endpoints; частичный longer
не попадает в адаптивный выбор. До финального раскрытия внешних метрик selection
закрывается навсегда; новый scientific fit после этого запрещён.

Технические guards: original budget дополнительно связан с неизменными стартом и
deadline в коде; actual/packet mutations отклоняются на gate и непосредственно launch.
Longer/adaptive admission всегда резервирует минимум160epochs даже при early-stop
calibration80–159. Epoch history пишет actual GPUfree/allocated/reserved/peaks;
free<2500MiB останавливает fit. Windows PermissionError при atomic checkpoint replace
повторяет только уже завершённую IO-операцию, bounded1.92s, без optimizer steps;
постоянная ошибка сохраняет предыдущий и временный checkpoints и останавливает серию.

Калибровка после новой PRE начала geometry и остановилась на IO epoch42: last.pt41,
last.pt.tmp42 валидны, полный failure receipt сохранён. H/joint не запускались.
Это5actual attempts (4completed pilot,1failed calibration), не завершённая calibration3;
новый actual training-speed forecast отсутствует. Recovery требует отдельного root gate
с явным решением по continuation/restart и числу попыток. До этого новые fits запрещены.

Итог требует другого свежего Sol post-review по фактическим файлам/прогнозам/настройкам.
Pointwise paired CI по фиксированным OOF не учитывает неопределённость переобучения и
множественные сравнения. Прежние семьи уже exploratory, не pristine final test.
Предсказательная добавка не доказывает причинность или перенос на новую устойчивость.
