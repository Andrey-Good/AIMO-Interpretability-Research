# Продолжение phase/sparse: plan03

Только оставшиеся ранее согласованные пять сравнений и шесть новых fits. Два
принятых phase-контроля из df7bb372 переиспользуются по точным original trained
source, train/validation IDs, config, scaler, seed, checkpoint, epoch/LR history
и private case/family probability SHA. Retrain/inference/rescoring этих контролей нет.

Порядок до новых fits: sparse ALL P32 → K1, K2, K4 P32; phase ALL P32 → pair01+
remainder P32; phase individual P32 → individual P64. Последнее — compression-only
при тех же individual views. USER разрешил продолжать всю admitted серию: useful
signal записывается, но больше не приостанавливает серию и не меняет порядок.

Фиксированы seed1143, GRU16, projection32/64, lr.001, wd.1, cap48, patience8;
checkpoint inner family LL min_delta1e-6, eligible epoch1; ReduceLROnPlateau
factor.5/patience3/minlr1e-5. Нет скрытого уменьшения числа эпох. All saved positions
каждую завершённую epoch: micro4 views — microbatch, не cap; accumulate8 cases.
Семейства→равные cases→position mass. Sigmoid views с token weights →case→family.

Phase: три Q/R/A summary phases ×36 блоков; mean+sample variance на4096 coordinates:
ALL108 rows vs individual3×36, width8192. Это не128 tokens и не full answer h.
G отсутствует у426 core cases. Sparse: до32 selected positions×12blocks×4096,
FP16 uint16 bits reinterpret; K1 — каждый отдельный saved token, K2/K4 — max length,
M=ceil(N/K), all j+tM<N, все tails; K≥N dedup ALL. Anchors: selected lastQ,
lastprompt,last SELECTED generated content; не полное end of answer.

Scaler train-only float64 central moments; each actual position имеет mass w/N,
missing coordinate исключается с mass w*valid_count/N. Это отличается от
per-coordinate equal-case renormalization; all-finite случай совпадает. Float64
standardization→final GRU float32. Imputation/floor/clipping/loss/masks неизменны.
Core audit all-finite уже принят; повторного H5 научного аудита нет.

Same examined outer1/inner1: train249/42 families, validation129/22 families,
11/11 classes; unused outer48/8. Original426EOS/72 families, ten outer/three inner
frozen splits не меняются. Threshold.5; ACC/BA/LL/AUROC/Brier; paired5000 stratified
family bootstrap, raw probabilities для всех кроме local LL clipping1e-7.
CI conditional fixed predictions; examined split/checkpoint/LR/first-useful/
multiplicity optimism не исправлены. Plateau≠convergence; views/cases не новые
independent families. Нет outer/refit/threshold tuning/causal/общего negative.

17-config catalog сохранён в priority-and-omissions.json. Remaining6 не означает,
что все17 изучены. Pair02/12, K8, sparse P64/P128 и anchors ниже mandatory resource
priority; здесь omitted до качества. Нет quality-based omission/routing.

Original anchored17h TOTAL61200/reserve3600 неизменен. Absolute science/final cutoff
1791434309.087612/1791437909.087612; no reanchor/extension. Forecast reserves cap48,
49 validation passes, subset measured CPU normalization/IO/setup charges, checkpoint/
bootstrap/report/lifecycle tail. Diagnostic completed-phase timing includes train+
validation; pilot internal stage timer excluded final write/STOP/teardown. Receipt
mtime wall evidence approximate; extra unmeasured300s retained. Forecast heuristic,
не upper bound/обещание. Перед каждым fit current+unfinished comparison+tail
admission; при недостатке/NaN/guard drift/STOP — terminal honest partial без restart.

Native protected ownership неизменно: suspended venv bootstrap assign/member BEFORE
resume, private kill-on-close Job; actual interpreter PID exact Job membership+
native direct parent handshake; STOP/deadline before resume, exclusive claim,
loser не пишет winner STOP/receipt и не kills winner. Same-byte gate snapshots,
immutable hashes entry/end, mutable STOP/stat/deadline light checks. Nonatomic JSON
identity request race failclosed/no retry. Предыдущие returncode1/cleanuptrue/empty
log anomalies сохранены, cause не подтверждён; не cleanexit0.

Raw18 отдельно: full finite/SHA audit всех108 Q/G h/a/m payloads CPU выполнен без
statistics. Existing18 cases/6 families 4/2 classes,12/6 cases, Q17..32/G93..96 ×
36×4096. Descriptive18 summaries/contrasts, equal case→family, original/v01/v02,
length/selection controls, exact15 family-label permutations/max-stat correction
predeclared в raw18_descriptive.py. No classifier/generalization/absence/causality.
Его отдельный raw PRE+ROOT gate закрыт; diagnostic approvals не разрешают raw stats.

Новые свежие neutral PRE и ROOT/user remarks/gates обязательны перед любыми fits.
Старые acceptance receipts используются только как provenance retained baselines.
После серии — другой свежий actual POST до признания новых результатов. Git/push
и публикация private IDs/preds/cache/weights/raw/tasks/keys/logs запрещены.

## Фактические отдельно рассмотренные разрешения

Выше — первоначальный PRE plan03, включая закрытый тогда raw gate и запрет Git. Plan03 фактически прерван; cause/exit/cleanup неизвестны. Затем новый PRE и ROOT разрешили единственный recovery04: completed ALL reused, K1 fresh second attempt без RNG resume, остальные четыре fits в том же порядке. Все5 сравнений завершены, actualPOST принят с inner-diagnostic ограничениями. Raw18 отдельно получил собственные PRE/ROOT/POST gates и принят только descriptive-only18cases/6families. Последняя явная ROOT авторизация разрешает один общий privacy-whitelist LOCAL commit; push не разрешён. P64 contrast сохраняет views, но одновременно меняет проекцию/ёмкость модели; compression-only — историческая метка, не изолированный причинный вывод.
