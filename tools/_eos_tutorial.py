"""Private, executable first-principles tour of the EOS measurements."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from textwrap import dedent


def _cell(kind: str, source: str) -> dict:
    source = dedent(source).strip() + "\n"
    cell = {"cell_type": kind, "id": hashlib.sha256(source.encode()).hexdigest()[:12],
            "metadata": {}, "source": source}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def notebook(root: Path) -> dict:
    m = lambda source: _cell("markdown", source)
    c = lambda source: _cell("code", source)
    cells = [
        m("""
        # От задачи до скрытого состояния: экскурсия по EOS-корпусу

        **Цель.** После маршрута вы сможете открыть один случай, указать токен и блок, объяснить каждое показанное число и решить, какие признаки допустимы для последовательной модели. Здесь пять настоящих примеров. Все условия, ответы, ID и активации остаются в локальном `data/`.

        **Как читать.** Сначала прочитайте словарь и [карту прохода модели](../../docs/eos-explorer/model_map.svg). Затем запускайте ячейки сверху вниз. В разделе «Управление» меняйте `CASE_INDEX`, `TOKEN_POSITION`, `LAYER_INDEX`, `CHANNEL_INDEX` и перезапускайте ячейки ниже. Нужны локальные `ready.csv` и `cases/*.h5`, Python с `h5py`, `numpy`, `matplotlib`. Расчёты только на CPU и ограниченных срезах HDF5.

        ## 1. Короткий словарь и мысленная модель

        - **Токен** — единица токенизатора: часть слова, знак или служебный маркер; ID вроде `123` сам по себе не слово. **Промпт** — поданный модели шаблон чата с задачей, длина `P`; **генерация** — выбранные моделью токены ответа, длина `G`.
        - **Слой/блок** — один шаг обработки каждого токена. У этой модели 36 блоков с индексами `0..35`. **Скрытый вектор**, или поток остаточных состояний (*residual stream*), — 4096 чисел для одной позиции одного блока. Вектор хранит внутреннее состояние, а не список слов.
        - **Attention** смешивает доступный контекст; **MLP** преобразует состояние внутри блока. Перед блоком состояние `r`; выход attention после `o_proj` — `a`; состояние перед MLP — `u`; вклад MLP после `down_proj` — `m`; выход целого блока — `h`. Здесь `h` измерен hook-ом на выходе decoder block. Упрощённая арифметика блока: `u≈r+a`, `h≈u+m` (детали реализации нормализаций важны).
        - **Логит** — ненормированный балл кандидата следующего токена. Если два логита `3` и `1` и *только эти два* кандидата, вероятности после softmax равны примерно `0.881` и `0.119`. Для настоящего словаря нужен нормировщик по **всем** кандидатам. `top_logits` хранит 20 баллов, а не 20 вероятностей. **Энтропия** измеряет неопределённость распределения (nats).
        - **До токена p**: из промпта и предыдущих выбранных токенов получены логиты, `top_ids`, `top_logits`, `output_metrics`; затем выбран `generated_ids[p]`. **После токена p**: этот ID подали в модель, измерили `generated_geometry[p]`. Это разные проходы модели.
        - **Q** — токены текста вопроса внутри промпта; **R** — содержимое рассуждения до единственного `</think>`; **A** — содержимое ответа после него. При неподтверждённой границе R/A не выдумывают: есть `G_unsegmented`. `service_mask` отделяет маркер/EOS; пробельные токены тоже исключены из фазовых сводок.
        - **Маска** — 0/1 решение о включении позиции. Например `q_mask=[0,1,1,0]` даёт `n=2`. Среднее `[2,4]` равно `3`; `M2=(2−3)²+(4−3)²=2`; выборочная дисперсия `M2/(n−1)=2`, если `n>1`. При `n=0/1` выборочная дисперсия не определена.

        Ниже `P`, `G` и `S` — количества позиций, не номера слоёв; `[G,36,13]` означает G токенов, 36 блоков, 13 чисел на блок. Двоеточие `[:, k]` в Python берёт все строки и столбец `k`; индексы начинаются с нуля. [Каталог](../../docs/eos-explorer/feature_catalog.html) объясняет каждое поле и подполе.
        """),
        m("""
        ## 2. Что представляет собой корпус

        Это **402 случая, уже отобранных условием EOS**; выводы не относятся автоматически ко всем задачам или всем запускам модели. `ready.csv` связывает случай с HDF5. `family_id` объединяет варианты одной задачи; при обучении все варианты держат в одной части разбиения. `historical_robust` — историческая семейная **целевая метка** `y`, а не измеренный признак `X` и не доказательство причины успеха. Здесь обучение не проводится.

        В HDF5 все случаи имеют 22 общих массива. Ещё 8 массивов есть лишь у 18 случаев (`raw_subset=True`): это ограниченный набор **выбранных** векторов `h/a/m`, а не полный сырой проход. Все файлы в этом локальном корпусе кодируют векторы FP16 битами `uint16`; нельзя численно приводить `uint16` к float и считать, что декодировали вектор. Геометрия — `float32`.

        **Зачем измеряли разные вещи?** `prompt_ids/generated_ids` и маски нужны, чтобы сопоставить число с токеном и фазой; сами ID не объясняют внутреннюю механику. `top_ids/top_logits/output_metrics` позволяют спросить, насколько определённым был **выбор следующего токена**, но не дают полного словарного вектора. `prompt/generated_geometry` дают дешёвую временную кривую нормы/сходства компонентов блока для **всех** позиций, но не направление 4096-мерного вектора. `phase_*_n/mean/m2` позволяют сравнить Q/R/A без хранения полного потока h, но порядок внутри фазы исчезает. `anchors/sparse/raw` сохраняют координаты отдельных векторов для более тонких вопросов, но выбор позиций ограничивает обобщение на весь ответ. Разница в этих измерениях сама по себе не доказывает причинный механизм модели.
        """),
        c(f"""
        from pathlib import Path
        import csv, json
        import h5py
        import numpy as np
        import matplotlib.pyplot as plt
        from IPython.display import display, HTML
        from io import BytesIO
        from base64 import b64encode
        from html import escape

        ROOT = Path({json.dumps(str(root))})
        CORPUS = ROOT / 'data' / 'eos-corpus'
        with (CORPUS / 'ready.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 402 and all((CORPUS / r['h5_path']).is_file() for r in rows)
        by_id = {{r['case_id']: r for r in rows}}
        plt.rcParams.update({{'figure.dpi': 125, 'font.size': 10, 'axes.spines.top': False,
                             'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .18}})
        def show_plot(fig, alt):
            buffer = BytesIO()
            fig.savefig(buffer, format='png', bbox_inches='tight')
            display(HTML('<img style="max-width:100%" alt="'+escape(alt,quote=True)+'" src="data:image/png;base64,'+
                         b64encode(buffer.getvalue()).decode('ascii')+'">'))
            plt.close(fig)
        print('Готово:', len(rows), 'локальных случаев. Файлы открываются по одному.')
        """),
        m("""
        ## 3. Пять разных настоящих случаев

        Выбор воспроизводим: четыре точки по длине генерации (короткий, 1/3, 2/3, длинный) и один пример с `raw_subset=True` близко к медиане длины среди raw. Это удобные примеры, а не случайная репрезентативная выборка. Текст ниже усечён; он виден только в локальном исполненном файле. `G` включает служебные токены. `n_Q/n_R/n_A/n_G` ниже считают содержательные позиции, поэтому меньше `P/G`.
        """),
        c("""
        ordered = sorted(rows, key=lambda r: (int(r['generated_tokens']), r['case_id']))
        picks = [ordered[round(q*(len(ordered)-1)/3)] for q in range(4)]
        raw_candidates = []
        # Читаем только маленький JSON-атрибут каждого файла; большие datasets не загружаем.
        for row in rows:
            with h5py.File(CORPUS / row['h5_path']) as f:
                if 'raw_g_positions' in f:
                    raw_candidates.append(row)
        raw_candidates.sort(key=lambda r: (int(r['generated_tokens']), r['case_id']))
        raw_pick = raw_candidates[len(raw_candidates)//2]
        if raw_pick['case_id'] in {r['case_id'] for r in picks}:
            raw_pick = next(r for r in raw_candidates if r['case_id'] not in {x['case_id'] for x in picks})
        selected = picks + [raw_pick]
        assert len({r['case_id'] for r in selected}) == 5 and len(raw_candidates) == 18

        def short(text, limit=135):
            flat = ' '.join(text.split())
            return flat[:limit] + ('…' if len(flat)>limit else '')

        previews = []
        for i, row in enumerate(selected):
            with h5py.File(CORPUS / row['h5_path']) as f:
                meta = json.loads(f.attrs['manifest'])
                n = f['phase_geometry_n'][:].astype(int)
                previews.append((i, row['case_id'], f['prompt_ids'].shape[0], f['generated_ids'].shape[0],
                                 meta['phase_status'], bool(meta['raw_subset']), n.tolist(),
                                 short(meta['input_text']), short(meta['decoded_output'])))
        for i, case_id, P, G, status, raw, n, task, answer in previews:
            display(HTML(f'<div style="border-left:4px solid #286c86;padding:6px 10px;margin:8px 0">'
                         f'<b>Случай {i}: {case_id}</b> · P={P}, G={G} · фаза={status} · raw={raw}'
                         f'<br><b>Задача:</b> {__import__("html").escape(task)}'
                         f'<br><b>Ответ модели:</b> {__import__("html").escape(answer)}'
                         f'<br>n[Q,R,A,G_unsegmented]={n}</div>'))
        """),
        m("""
        <a id="eos-fields"></a>
        ## 4. Управление и список доступных измерений

        `CASE_INDEX=4` открывает raw-случай для самого полного показа. Поменяйте индекс на 0–3, чтобы увидеть обычный HDF5. `TOKEN_POSITION=None` выбирает первую сохранённую содержательную sparse-позицию. Можно задать любой `0≤p<G`; тогда selected-вектора в этой позиции может не быть. `LAYER_INDEX` — 0–35. `CHANNEL_INDEX` — 0–12, таблица каналов ниже.
        """),
        c("""
        CASE_INDEX = 4
        TOKEN_POSITION = None
        LAYER_INDEX = 5
        CHANNEL_INDEX = 12
        MAX_POINTS = 500
        assert 0 <= CASE_INDEX < 5 and 0 <= LAYER_INDEX < 36 and 0 <= CHANNEL_INDEX < 13
        row = selected[CASE_INDEX]
        case_path = CORPUS / row['h5_path']
        with h5py.File(case_path) as f:
            meta = json.loads(f.attrs['manifest'])
            P, G = f['prompt_ids'].shape[0], f['generated_ids'].shape[0]
            sparse_pos = f['sparse_positions'][:]
            token_position = int(sparse_pos[0]) if TOKEN_POSITION is None else TOKEN_POSITION
            assert 0 <= token_position < G
            inventory = [(name, str(f[name].dtype), tuple(f[name].shape)) for name in sorted(f.keys())]
        print('Случай:', row['case_id'], '| P=', P, 'G=', G, '| phase_status=', meta['phase_status'])
        print('Формы: [позиция, блок, канал/координата]; 36 блоков, вектор h размером 4096.')
        print('Поля файла (имя | dtype | shape):')
        for entry in inventory: print(' | '.join(map(str, entry)))
        assert len(inventory) == (30 if meta['raw_subset'] else 22)
        """),
        m("""
        <a id="eos-token"></a>
        ## 5. Один токен по шагам: до выбора и после подачи

        Начало прохода — токены промпта `[0..P−1]`. `q_mask` отмечает **только** токены, полностью находящиеся в тексте вопроса; шаблон чата остаётся вне Q. Состояние последнего токена промпта участвует в предсказании первого токена генерации. Для `p>0` предыдущий выбранный токен `p−1` уже был подан, и из него получены логиты для `p`. Сам полный вектор логитов словаря не сохранён.

        `top_logits[p,0]` — максимальный балл до выбора `p`; `top_ids[p,0]` — соответствующий ID. `logZ=log(sum(exp(logit_i)))` вычислен по всему словарю при сборе. `logp(chosen)=logit(chosen)−logZ`; `exp(logp)` — вероятность выбранного токена в **базовом** распределении. При greedy `policy_logp=0`, потому что фактическая политика выбора детерминирована; при sampling это log-вероятность с температурой. Не выводите вероятности, нормируя лишь top-20.
        """),
        c("""
        with h5py.File(case_path) as f:
            p = token_position
            chosen = int(f['generated_ids'][p])
            top_ids = f['top_ids'][p, :]
            top_logits = f['top_logits'][p, :]
            logZ, entropy, logp, policy_logp = map(float, f['output_metrics'][p, :])
            q_count = int(np.count_nonzero(f['q_mask'][:]))
            pre = ('последний токен промпта', int(f['prompt_ids'][P-1])) if p == 0 else ('предыдущий токен генерации', int(f['generated_ids'][p-1]))
            post = f['generated_geometry'][p, LAYER_INDEX, :]
            prompt_end = f['prompt_geometry'][P-1, LAYER_INDEX, :]
            role = int(f['generated_roles'][p]); service = int(f['service_mask'][p])
        print(f'P={P}, из них Q={q_count}; до p={p} уже был: {pre[0]} ID={pre[1]}')
        print(f'ПРЕДСКАЗАНИЕ: top-1 ID={int(top_ids[0])}, logit={float(top_logits[0]):.3f};'
              f' выбран ID={chosen}; его базовая вероятность exp(logp)={np.exp(logp):.5g}')
        print(f'Полнословарные metrics: logZ={logZ:.3f}, entropy={entropy:.3f} nats,'
              f' logp(chosen)={logp:.3f}, policy_logp={policy_logp:.3f}')
        print('Первые 5 из top-20 (rank, token ID, logit):',
              [(i+1,int(top_ids[i]),round(float(top_logits[i]),3)) for i in range(5)])
        print(f'ПОСЛЕ ПОДАЧИ ID={chosen}: generated_geometry[{p},{LAYER_INDEX},:] =',
              np.round(post,3).tolist())
        print(f'Для сравнения: prompt_geometry[P-1,{LAYER_INDEX},:] =', np.round(prompt_end,3).tolist())
        print('Роль выбранного токена: 1=R, 2=A, 3=service, 4=unknown →',role,'; service_mask=',service)
        """),
        m("""
        <a id="eos-geometry"></a>
        ## 6. От геометрии к `h`

        Геометрия сохраняет **13 скалярных** отношений между `r/a/u/m/h` для каждого токена и каждого блока. Например `h2=h·h` — квадрат длины вектора; `h_minus_r2=(h−r)·(h−r)` — величина изменения на блоке. Если `h=(3,4)`, то `h2=25`, но по числу 25 нельзя восстановить направление или обе координаты. Для нашей модели это 4096 координат, а не две. Скалярные произведения и нормы не являются вероятностями.

        Каналы по индексу: `0:r²`, `1:a²`, `2:m²`, `3:r·a`, `4:r·m`, `5:a·m`, `6:(a+m)²`, `7:h²`, `8:u²`, `9:r·u`, `10:u·h`, `11:r·h`, `12:(h−r)²`. Для `P` и `G` сохранены все 13 каналов на всех 36 блоках. **Полных h-векторов на каждом токене нет.**
        """),
        c("""
        CHANNELS = ['r2','a2','m2','ra','rm','am','a_plus_m2','h2','u2','ru','uh','rh','h_minus_r2']
        with h5py.File(case_path) as f:
            step = max(1, int(np.ceil(G/MAX_POINTS)))
            positions = np.arange(0, G, step)
            y = f['generated_geometry'][positions, LAYER_INDEX, CHANNEL_INDEX]
            roles = f['generated_roles'][positions]
            services = f['service_mask'][positions].astype(bool)
            sparse = f['sparse_positions'][:]
            shown = sparse[::max(1,len(sparse)//16)]
            shown_y = f['generated_geometry'][shown,LAYER_INDEX,CHANNEL_INDEX]
        fig, ax = plt.subplots(figsize=(11,3.6))
        ax.plot(positions, y, color='#176a83', lw=.8, label='post-token scalar')
        for code, color, label in [(1,'#285caa','R'),(2,'#ba4b25','A'),(4,'#79569c','unknown')]:
            hit = (roles==code)&~services
            if hit.any(): ax.scatter(positions[hit],y[hit],s=9,color=color,label=label,zorder=3)
        if services.any(): ax.scatter(positions[services],y[services],marker='x',s=24,color='#303030',label='service')
        ax.scatter(shown, shown_y,marker='|',s=90,color='#d08300',label='selected h positions (subset)')
        ax.axvline(p,color='black',ls='--',lw=1,label=f'выбранный p={p}')
        ax.set(xlabel='позиция генерации p (полная шкала; график прорежен)',
               ylabel=CHANNELS[CHANNEL_INDEX]+' (единицы скрытого состояния²)',
               title=f'Случай {CASE_INDEX}: блок {LAYER_INDEX}, {CHANNELS[CHANNEL_INDEX]}, после каждого токена')
        ax.legend(ncol=3,fontsize=8,loc='best')
        show_plot(fig, 'Линия геометрического канала после токена по всей генерации; цвет точек показывает роли R/A/unknown, кресты service, штрихи выбранные позиции h.')
        """),
        m("""
        График отличает R/A/неопределённую роль и служебные позиции. Вертикальные оранжевые штрихи показывают **часть** sparse-позиций; на длинной генерации нельзя накладывать каждый штрих без перегрузки. Линия рассчитана по каждой `step`-й точке; на графике прорежено, в HDF5 есть все G скаляров. Пропуск на графике не означает пропуск в файле.
        """),
        m("""
        <a id="eos-phases"></a>
        ## 7. Маски, фазы и среднее/M2

        Фазовая сводка содержит `n`, `mean`, `M2` отдельно для Q/R/A/G_unsegmented. Геометрия развёрнута в 468=36×13 чисел, а `h` — в 147456=36×4096. Индекс геометрии `block*13+channel`; индекс h `block*4096+coordinate`. Mean/M2 теряют **порядок токенов**: последовательности `[2,4]` и `[4,2]` имеют одинаковые mean/M2. При `n=0` хранимые нули не следует трактовать как наблюдаемое измерение. При `n>1` выборочная variance=M2/(n−1), единицы её — квадрат единиц исходного канала.
        """),
        c("""
        phase_names = ['Q','R','A','G_unsegmented']
        with h5py.File(case_path) as f:
            q = f['q_mask'][:].astype(bool)
            role_counts = np.bincount(f['generated_roles'][:], minlength=5)
            n = f['phase_geometry_n'][:].astype(int)
            hn = f['phase_h_n'][:].astype(int)
            flat = LAYER_INDEX*13+CHANNEL_INDEX
            means = f['phase_geometry_mean'][:,flat]
            M2 = f['phase_geometry_m2'][:,flat]
            q_values = f['prompt_geometry'][:,LAYER_INDEX,CHANNEL_INDEX][q]
        print('q_mask: выбранных позиций',sum(q),'из',P,'; первые индексы:',np.flatnonzero(q)[:12].tolist())
        print('generated_roles counts [R,A,service,unknown]:',role_counts[1:5].tolist())
        print('phase_status:',meta['phase_status'])
        for name, count, hcount, mean, m2 in zip(phase_names,n,hn,means,M2):
            variance = float(m2/(count-1)) if count>1 else None
            print(f'{name:15s}: n={count:5d}, h_n={hcount:5d}, mean={float(mean):.3f}, M2={float(m2):.3f}, sample variance={variance}')
        assert n[0] == len(q_values) and hn[0] == n[0]
        print('Проверка Q mean по отдельным измерениям:', round(float(q_values.mean()),3),
              '≈ сохранённое',round(float(means[0]),3))
        """),
        m("""
        Следующая схема отвечает на вопрос, **какие именно позиции попали в какие сводки**. Верхняя лента охватывает P токенов промпта, нижняя — G токенов генерации. Цвет роли сам по себе ещё не гарантирует участие в фазовом `n`: пробельные токены исключались по декодированию. Поэтому надёжный знаменатель — сохранённый `phase_*_n`, а не простая сумма кодов роли.
        """),
        c("""
        from matplotlib.colors import ListedColormap
        with h5py.File(case_path) as f:
            q_mask_view = f['q_mask'][:].astype(int)
            generation_roles = f['generated_roles'][:].astype(int)
            service_positions = np.flatnonzero(f['service_mask'][:])
        fig, axes = plt.subplots(2,1,figsize=(11,2.8),constrained_layout=True)
        axes[0].imshow(q_mask_view[None,:],aspect='auto',interpolation='nearest',
                       cmap=ListedColormap(['#dedfe2','#176a83']),vmin=0,vmax=1,
                       extent=[0,P,0,1])
        axes[0].set(xlim=(0,P),yticks=[],xlabel='позиция промпта (0…P−1)',title='Q-маска: синий = токен текста задачи; серый = шаблон чата')
        axes[1].imshow(generation_roles[None,:],aspect='auto',interpolation='nearest',
                       cmap=ListedColormap(['#ffffff','#285caa','#ba4b25','#303030','#79569c']),
                       vmin=0,vmax=4,extent=[0,G,0,1])
        for service_p in service_positions[:20]: axes[1].axvline(service_p,color='black',lw=.8)
        axes[1].set(xlim=(0,G),yticks=[],xlabel='позиция генерации p (0…G−1)',
                    title='Роли: синий R · кирпичный A · чёрный service · фиолетовый unknown')
        show_plot(fig, 'Две ленты позиций: верхняя отмечает q_mask в промпте, нижняя показывает роли R, A, service или unknown для каждого токена генерации.')
        """),
        m("""
        <a id="eos-vectors"></a>
        ## 8. Какие векторы действительно доступны

        `anchors_h_fp16`: три якоря, все 36 блоков — последний токен вопроса, конец промпта, последний содержательный токен генерации; `anchor_present` сообщает отсутствие. `sparse_h_fp16`: до 32 выбранных содержательных позиций генерации, **только 12 блоков** `[2,5,8,…,35]`. Позиции — первые 8, 16 по стабильному hash и последние 8, объединённые без дублей. `sparse_selection_roles` — битовая маска *причины отбора* (`1/2/4`), а не R/A.

        `raw_subset=True` означает, что по заранее выбранным семьям дополнительно сохранены `h/a/m` на до 32 равномерных Q-позициях и до 96 G-позициях (первые 32/hash 32/последние 32), на всех 36 блоках. Это есть только в 18/402 HDF5. `r` и `u` как векторы **не сохранены нигде**; для них доступны только скалярные геометрические каналы. `raw` здесь значит дополнительные выбранные векторы, не полный поток.
        """),
        c("""
        with h5py.File(case_path) as f:
            sparse_positions = f['sparse_positions'][:]
            sparse_roles = f['sparse_selection_roles'][:]
            layer_list = list(meta['layers'])
            print('sparse:',len(sparse_positions),'из',G,'content-позиций; слои:',layer_list)
            print('Первые 10 (позиция, причина отбора):',list(zip(sparse_positions[:10].tolist(),sparse_roles[:10].tolist())))
            print('Три якоря (позиция, есть):',list(zip(f['anchor_positions'][:].tolist(),f['anchor_present'][:].tolist())))
            if p in sparse_positions and LAYER_INDEX in layer_list:
                s_index = int(np.flatnonzero(sparse_positions==p)[0])
                l_index = layer_list.index(LAYER_INDEX)
                h = f['sparse_h_fp16'][s_index,l_index,:8].view('<f2').astype(np.float32)
                print(f'h[p={p},block={LAYER_INDEX}, первые 8 координат] =',h.tolist())
                print('Это первые 8 из 4096 координат, не полная последовательность.')
            else: print('Для этого p/слоя sparse h отсутствует; выберите сохранённую позицию и слой.')
            if meta['raw_subset']:
                raw_pos = f['raw_g_positions'][:]
                print('raw G-позиций:',len(raw_pos),'из',G,'; raw Q-позиций:',f['raw_q_positions'].shape[0],'из',int(n[0]))
                if p in raw_pos:
                    idx = int(np.flatnonzero(raw_pos==p)[0])
                    for name in ('h','a','m'):
                        vec = f[f'raw_g_{name}_fp16'][idx,LAYER_INDEX,:8].view('<f2').astype(np.float32)
                        print(f'raw {name}[p={p},block={LAYER_INDEX},:8] =',vec.tolist())
                else: print('На выбранном p raw-векторов нет: raw-позиции выбирались отдельно.')
            else: print('В этом случае raw-поля отсутствуют; переключите CASE_INDEX=4.')
        """),
        m("""
        <a id="eos-lstm"></a>
        ## 9. Можно ли подать это в LSTM?

        **Да, если явно выбрать последовательность и маску.** Например `generated_geometry[:, block, :]` — настоящая последовательность `[G,13]` на всех позициях; можно убрать `service_mask=1`, а `generated_roles` использовать лишь при подтверждённой разметке фаз. `output_metrics[:, :]` даёт `[G,4]` предтокенных величин; при соединении с post-token geometry нельзя забывать, что обе строки с индексом p относятся к разным моментам. Это требует сознательного дизайна причинного выравнивания.

        `phase_h_mean` и `phase_geometry_mean` **не** являются временными рядами: превращать четыре фазы в 4 временных шага и называть это исходной последовательностью неверно. `sparse_h_fp16` можно упорядочить по `sparse_positions`, но пропущенные токены остаются пропущенными, 12 слоёв — лишь часть из 36. Полного `[G,36,4096]` вектора `h` в архиве нет. Для практического ML метка `historical_robust` должна оставаться отдельно как `y`; split — по `family_id`.
        """),
        c("""
        with h5py.File(case_path) as f:
            content = ~f['service_mask'][:].astype(bool)
            kept = np.flatnonzero(content)
            sample = kept[::max(1,len(kept)//12)][:12]
            example_sequence = f['generated_geometry'][sample,LAYER_INDEX,:]
        print('Ограниченный учебный срез:',example_sequence.shape,'=',len(sample),'упорядоченных позиций × 13 каналов')
        print('Индексы исходной шкалы:',sample.tolist())
        print('Для реального LSTM прочитайте все G строк по батчам и храните исходные позиции/маски;'
              ' здесь выбран малый срез для безопасного урока.')
        """),
        m("""
        ## 10. Проверка понимания и следующий шаг

        1. **Что такое h?** Выход конкретного decoder-блока, вектор из 4096 чисел; не логит и не вероятность.
        2. **Откуда top-20?** Из полного вектора логитов следующего токена, снятого **до** выбора `generated_ids[p]`; сохранены лишь двадцать максимальных ID/баллов, но `logZ`, entropy и logp считались по полному словарю.
        3. **Где только mean/variance?** `phase_*_mean/m2/n` — фазовые сводки; дисперсия не записана напрямую, её считают как `M2/(n−1)` при `n>1`. Порядок токенов утрачен.
        4. **Что значит raw subset?** Дополнительные выбранные векторы `h/a/m` в 18 случаях, всё ещё не все токены. Для `r/u` векторов нет.
        5. **Что изучать дальше?** [Быстрый поиск поля](../../docs/eos-explorer/feature_catalog.html) и [карта хода модели](../../docs/eos-explorer/model_map.svg). Проверяйте частоту, маску и временное выравнивание до построения признаков.
        """),
    ]
    return {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3"}},
            "nbformat": 4, "nbformat_minor": 5}
