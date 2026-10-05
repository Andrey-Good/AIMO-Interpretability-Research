# Что входит в фазовые признаки

Для каждого из36блоков доступны четыре фазы: Q — вопрос по сохранённой q_mask,
R — рассуждение, A — ответ, G — неразмеченная генерация. В текущих426EOS traces
разметка confirmed; G отсутствует во всех случаях. Пустая фаза означает missing,
а не наблюдавшийся нулевой вектор. Все Q/R/A имеют n>1. Counts geometry/h совпадают
и вводятся в модель один раз. N=0 и N≤1 маски предусмотрены явно; в этом корпусе
они постоянны, поэтому сами по себе не дают меняющегося shortcut.

R/A/G summaries следуют исходной политике сборщика: service tokens и decoded pieces,
состоящие только из whitespace, исключены. Число R/A content tokens поэтому может
быть меньше числа элементов соответствующей stored generated_roles. Prompt/generated
lengths — отдельные matched covariates; generated length берётся из исходного freeze,
prompt length из проверенного manifest. Длина фаз не подменяет эти две длины.

Geometry содержит13скаляров, снятых на токен и блок. Обозначения:
r — фактический вход блока до input_layernorm; a — выход attention после o_proj;
u — фактическое состояние после прибавления attention, до post_attention_layernorm;
m — выход MLP после down_proj; h — выход decoder block после двух residual additions,
до глобальной final norm. h-field хранит4096координат именно этого h.

| Geometry channel | Смысл |
|---|---|
| r2,a2,m2 |Квадраты норм входа и двух branch contributions|
| ra,rm,am |Попарные скалярные произведения r/a/m|
| a_plus_m2 |Квадрат нормы вычисленной суммы a+m|
| h2,u2 |Квадраты норм фактического выхода и промежуточного состояния|
| ru,uh,rh |Скалярные произведения состояний до/после ветвей|
| h_minus_r2 |Квадрат нормы фактического изменения h−r|

Это не только h norm и не косинусы без дополнительной нормировки. a_plus_m2 и
h_minus_r2 имеют близкий алгебраический смысл, но считаются из разных фактически
снятых величин и могут различаться из-за округления при residual additions.
Channel m2 — норма MLP contribution; suffix `_m2` массива — совершенно другая величина,
Welford M2 накопленных скаляров/координат по токенам фазы.

Для geometry_mean/m2 форма4×(36×13); для h_mean/m2 —4×(36×4096). Mean — среднее
по выбранным токенам фазы; M2 — сумма квадратов отклонений от этого среднего.
Sample variance =M2/(n−1) только при n>1. Geometry mean(h2) не равно квадрату
нормы h_mean; geometry variance(h2) не равно coordinate-wise h variance.

В точной арифметике mean(h2)=||h_mean||²+(n−1)/n·sum(sample_var_h), если маска токенов
одинакова. На четырёх representative cases эта связь проверена по36blocks/QRA;
максимальная относительная погрешность1.28×10⁻⁵ согласуется с округлением storage.
В joint mean/variance-only input доступны обе стороны связи, поэтому n теоретически
можно восстановить из их отношения; при больших n это численно плохо обусловлено.
Таким образом explicit length removal не является доказательством отсутствия length
information. Эта проверка label-blind, без обучения/оценки предиктора.

Raw all-fields arm включает mean+rawM2 и те же14covariates, что rich-count baseline:
log1p(prompt/generated lengths),4log1p(N),4N=0 и4N≤1. Mean/variance-only arm
убирает explicit lengths/counts, сохраняет8missing masks. Удаление explicit input
не доказывает удаления implicit length information из статистик. Дополнительная
mean/variance+counts arm проверяет добавку к точному тому же count input.

Перед learned model — fixed signed-log и scaler по текущему train с равными family
весами; missing imputed at train mean, standardized values clipped±20. Scaler
усредняет train moments по retained blocks для каждой phase/channel coordinate.
Shared learned projection сокращает вектор каждого блока; GRU проходит по глубине
36retained blocks в исходном порядке. Это не token-sequence GRU и не phase-time GRU.
MLP усредняет projected block vectors и служит небольшим orderless baseline.
Joint projection смешивает geometry/h; сохранение каждого channel после неё не гарантировано.

Блоки/фазы/compression выбираются из заранее заданных configurations либо только по
fold-local inner results. Sparse manifest.layers относится к stored snapshots;
исходные фазовые summaries содержат все36блоков. Primary evaluation —72family OOF
probabilities после arithmetic mean case probabilities;426row metrics и mean-fold
metrics публикуются отдельно. Эти traces и семьи уже exploratory, не pristine test.

В агрегированном label-blind аудите426traces Q/R/A присутствуют и имеют N>1 во всех
случаях. Медианы N: Q28, R2983, A251; диапазоны11–153,135–34080,53–729. G_unsegmented
отсутствует во всех426случаях, поэтому его missing masks постоянны в этом корпусе.
Полные count quartiles сохранены в phase_count_aggregate.csv; labels и case/family IDs
в эту таблицу не включены. Следовательно, отдельно оценить переносимость на traces
с отсутствующей Q/R/A или с G этим опытом нельзя.
