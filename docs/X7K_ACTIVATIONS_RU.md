# Активации DeepSeek на Kaggle (`x7k`)

Полные пер-токенные активации **DeepSeek-R1-0528-Qwen3-8B** на **209 исходных задачах**: каждый токен условия и ответа, каждый из 36 слоёв, вклад attention и MLP отдельно. Это сырые векторы, а не признаки или средние.

Датасеты открытые, но без описаний — это описание держим только здесь, в приватном репозитории. Не копируйте его на Kaggle и в открытые места.

## Где лежит

30 датасетов `urakovandrey/x7k-p01` … `urakovandrey/x7k-p30`, ~78 ГБ каждый, всего **2,33 ТБ**.

- **Все 62 задачи с официальной меткой устойчивости — в `p01`–`p06`** (~463 ГБ). Для работы с размеченными данными хватает этих шести.
- 147 задач без официальной метки — в `p07`–`p30`.
- Каждая задача целиком лежит в одной части, части не пересекаются.

| Часть | Размеченных задач | Всего задач |
|---|---|---|
| [x7k-p01](https://www.kaggle.com/datasets/urakovandrey/x7k-p01) | 3 | 3 |
| [x7k-p02](https://www.kaggle.com/datasets/urakovandrey/x7k-p02) | 5 | 5 |
| [x7k-p03](https://www.kaggle.com/datasets/urakovandrey/x7k-p03) | 5 | 5 |
| [x7k-p04](https://www.kaggle.com/datasets/urakovandrey/x7k-p04) | 6 | 6 |
| [x7k-p05](https://www.kaggle.com/datasets/urakovandrey/x7k-p05) | 12 | 12 |
| [x7k-p06](https://www.kaggle.com/datasets/urakovandrey/x7k-p06) | 31 | 31 |
| `x7k-p07` … `x7k-p30` | 0 | 147 |

Ссылки на остальные части такие же: `https://www.kaggle.com/datasets/urakovandrey/x7k-pNN`. Все 30 частей загружены и сверены с планом 21.10.2026 (209 задач, 2,33 ТБ). Готовность части: `kaggle datasets status urakovandrey/x7k-pNN` → `ready`.

## Как скачать

Нужен свой аккаунт Kaggle и API-токен (Kaggle → Settings → API).

```bash
pip install kaggle
kaggle datasets download urakovandrey/x7k-p06 -p x7k-p06 --unzip      # одна часть целиком
kaggle datasets download urakovandrey/x7k-p06 -f index.json -p x7k-p06 # один файл
```

Или из Python: `kagglehub.dataset_download('urakovandrey/x7k-p06')`. В ноутбуке Kaggle части подключаются через Add Input и появляются в `/kaggle/input/x7k-pNN/`.

Объём: ~0,6 МБ на токен, средняя задача ~11 ГБ, самые длинные ответы — до ~40 ГБ. Качать всё на домашний диск не нужно: берите нужные части или нужные файлы.

## Что внутри каждой части

Все файлы лежат в корне части, без подпапок:

| Файл | Что это |
|---|---|
| `index.json` | **Оглавление всего набора** (все 209 задач, одинаковое во всех частях) |
| `tIII.json` | Запись задачи `III`: условие, полный ответ, токены, метка, параметры генерации |
| `tIII_KKKK.safetensors` | Активации задачи `III`, блок `KKKK`: 512 подряд идущих токенов (последний блок короче) |

`III` — номер задачи в наборе (0…208), `KKKK` — номер блока по порядку токенов.

### `index.json`

Список из 209 элементов:

```json
{"i": 4, "task_id": "src_05367e98d1eeb1eaee050e61", "part": "x7k-p06",
 "record": "t004.json",
 "shards": [{"file": "t004_0000.safetensors", "start": 0, "end": 512, "sha256": "…", "bytes": 310499960}, …],
 "tokens": 4129, "labels": [true]}
```

- `shards[*].start/end` — абсолютные позиции токенов `[start, end)` в последовательности «условие + ответ».
- `tokens` — всего токенов (условие + ответ).
- `labels` — официальные метки `is_robust` для DeepSeek (`true` = устойчива); пустой список — официальной метки нет. У одной задачи две строки меток.
- `sha256`/`bytes` — для проверки скачанного.

### `tIII.json` (запись задачи)

Главные поля:

- `original_text` — условие; `serialized_prompt` — промпт после чат-шаблона; `prompt_length` — число токенов промпта.
- `generated_text`, `generated_token_ids`, `prompt_token_ids` — ответ модели и токены.
- `finish_reason` — у всех `eos` (ответ закончен сам, не обрезан лимитом).
- `next_token_alignment`: `logits[t] -> input_ids[t+1]` — top-20 в позиции `t` относится к следующему токену.
- `protocol` — модель и ревизия (`6e8885a6…`), bf16, 36 слоёв × 4096, sampling `temperature=1.0, top_k=40, top_p=0.95`, `max_new_tokens=100000`, официальный токенайзер.
- `official_label_provenance` — откуда метка (источник, строка, модель).
- `task_metadata.split_group_id` — **группа задачи. Делите train/validation по группам, а не по задачам**, иначе похожие задачи попадут в обе части.
- `shards` — список блоков с проверкой (то же, что в `index.json`, но с исходными именами файлов).

### `tIII_KKKK.safetensors` (активации)

Стандартный формат safetensors, на каждый блок из `T ≤ 512` токенов:

| Тензор | Форма | Тип | Смысл |
|---|---|---|---|
| `attention_00` … `attention_35` | `[T, 4096]` | bf16 | вклад attention слоя `l`, прибавленный к residual |
| `mlp_00` … `mlp_35` | `[T, 4096]` | bf16 | вклад MLP слоя `l` |
| `residual_initial` | `[T, 4096]` | bf16 | эмбеддинги (residual до слоя 0) |
| `reference_final` | `[T, 4096]` | bf16 | residual после слоя 35 (до финальной нормализации) |
| `input_ids`, `position_ids` | `[T]` | int64 | токены и их позиции |
| `token_roles` | `[T]` | int64 | 0 — промпт, 1 — ответ |
| `top20_token_ids`, `top20_logits` | `[T, 20]` | int64 / bf16 | 20 лучших кандидатов следующего токена |

**Состояние residual на любом слое** собирается сложением вкладов в том же порядке и той же точности, что в модели:

```
h(-1) = residual_initial
h(l)  = bf16( bf16( h(l-1) + attention_l ) + mlp_l )      l = 0…35
h(35) == reference_final   (проверено: совпадает бит в бит)
```

Масштаб вкладов сильно разный по слоям (средний |x| от ~0,03 на ранних attention до ~4 на поздних MLP) — нормируйте по каждому слою отдельно.

## Чтение на Python

В репозитории: [`scripts/x7k.py`](../scripts/x7k.py), нужен только numpy. Читает только нужные тензоры и токены, не загружая файлы целиком.

```python
from scripts.x7k import Corpus
c = Corpus(['x7k-p01', 'x7k-p06'])          # папки со скачанными частями
tasks = c.labelled()                         # размеченные задачи, у которых все файлы на месте
t = c.task(4)                                # по номеру i или по task_id
ids, roles = c.tokens(t)                     # токены и роли (0 промпт / 1 ответ)
x = c.layer(t, 'mlp', 20)                    # [tokens, 4096] float32
h = c.residual(t, 20, start=0, end=2048)     # residual после слоя 20, токены 0..2047
bad = c.verify(t)                            # проверка sha256, [] = всё цело
```

Без нашего кода: `safetensors.torch.load_file(path)` (bf16 → torch.bfloat16) или `safe_open(path, 'pt')` для чтения отдельных тензоров.

## Чтение в MATLAB и других языках

Формат простой: 8 байт (uint64, little-endian) — длина заголовка `N`, затем `N` байт JSON с полями `dtype`, `shape`, `data_offsets` для каждого тензора, затем сырые данные (row-major). bf16 — это старшие 16 бит float32, расширяется сдвигом.

```matlab
fid = fopen('t004_0000.safetensors', 'r', 'ieee-le');
n = fread(fid, 1, 'uint64');
hdr = jsondecode(char(fread(fid, n, 'char*1')'));
m = hdr.mlp_20;                                   % dtype 'BF16', shape [T 4096]
fseek(fid, 8 + n + m.data_offsets(1), 'bof');
bits = fread(fid, prod(m.shape), 'uint16=>uint32');
x = typecast(bitshift(bits, 16), 'single');      % bf16 -> single, точно
x = reshape(x, m.shape(2), m.shape(1))';          % [T, 4096]
fclose(fid);
```

## Что важно помнить

- **Одна генерация на задачу** (исходное условие, один seed). Переформулировок и повторов в этом наборе нет.
- **Метки:** официальные `is_robust` есть у 62 задач, из них 18 устойчивых. Это опубликованные метки организаторов; точное правило их получения для этих задач не воспроизведено, и они могут не совпадать с нашей собственной оценкой устойчивости по повторам.
- **Токенизация правильная** (официальный токенайзер). Старые наборы DeepSeek с изменённым промптом (без пробела) — другой протокол, не смешивайте их с этим.
- Все записи прошли проверку при сборе (`status: COMPLETE_VERIFIED`), а каждая выложенная часть сверена с планом: число файлов, размеры, sha256 при копировании.
