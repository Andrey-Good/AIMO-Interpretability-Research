"""Read-only public-source inventory and exact provenance grouping; no fitting."""
import hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path

MODELS = ['Qwen/Qwen3.5-4B','Skywork/Skywork-OR1-Math-7B','allenai/Olmo-3-7B-Think',
          'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B','openai/gpt-oss-120b']
DEEPSEEK = MODELS[3]
MAIN_SOURCE = 'aimo-interp/train-main-v2'
MAIN_REVISION = '23791d9b120132087877b0459f953d5959fc8455'
MAIN_JSON_SHA = '89edbd078ea4b13259fc7d0bc9da7d0ad7dff6b3f257fe5321b7855ef528d527'

# Explicit source-row-anchored split clusters following a read of all 36 statements.
# Numeric versions remain distinct original tasks/labels. Only their CV/weight/bootstrap
# cluster is shared conservatively; this does not assert a shared original problem ID.
MANUAL_SPLIT_GROUPS = [
    {'name':'sudoku_illustrative_array','source_rows':[48,77],
     'kind':'same_problem_different_illustrative_solution_array','bindings':None},
    {'name':'nested_sum_function_numeric_template','source_rows':[11,47,71],
     'kind':'conservative_shared_template_not_proven_same_original',
     'bindings':{
         11:[('j^{3272}','j^{POWER}',1),('M^{7}','M^{EXPONENT}',2),('20^3','MODULUS',1)],
         47:[('j^{1024}','j^{POWER}',1),('M^{15}','M^{EXPONENT}',2),('5^7','MODULUS',1)],
         71:[('j^{445}','j^{POWER}',1),('M^{143}','M^{EXPONENT}',2),('22^4','MODULUS',1)]}},
    {'name':'bounded_function_equation_numeric_template','source_rows':[13,79],
     'kind':'conservative_shared_template_not_proven_same_original',
     'bindings':{13:[('617','BOUND',2),('3520','QUERY',1)],79:[('1000','BOUND',2),('2024','QUERY',1)]}},
    {'name':'triangle_tangent_bisector_numeric_template','source_rows':[25,46],
     'kind':'conservative_shared_template_not_proven_same_original',
     'bindings':{25:[('AB = 1628, AC = 932','AB = SIDE_A, AC = SIDE_C',1)],
                 46:[('AB = 200, AC = 225','AB = SIDE_A, AC = SIDE_C',1)]}},
    {'name':'circle_parabola_axis_tangency_template','source_rows':[4,27],
     'kind':'conservative_shared_template_not_proven_same_original',
     'bindings':{4:[('(4, 39)','(CENTER_X, CENTER_Y)',1),('2y = x^2 - 8x + 12.','PARABOLA.',1)],
                 27:[('(1, 79)','(CENTER_X, CENTER_Y)',1),('y = \\frac{1}{2}(x-1)^2 - 6.','PARABOLA.',1)]}},
    {'name':'heptagon_reflection_numeric_template','source_rows':[24,34],
     'kind':'conservative_shared_template_not_proven_same_original',
     'bindings':{24:[('AD = 14','AD = AD_PARAM',1),('DE = 44','DE = DE_PARAM',1),('EB = 30','EB = EB_PARAM',1),
                    ('AF = 9','AF = AF_PARAM',1),('FG = 144','FG = FG_PARAM',1),('GC = 255','GC = GC_PARAM',1),('area $243$','area $AREA_PARAM$',1)],
                 34:[('AD = 4','AD = AD_PARAM',1),('DE = 16','DE = DE_PARAM',1),('EB = 8','EB = EB_PARAM',1),
                    ('AF = 13','AF = AF_PARAM',1),('FG = 52','FG = FG_PARAM',1),('GC = 26','GC = GC_PARAM',1),('area $288$','area $AREA_PARAM$',1)]}},
    {'name':'blackboard_base_digit_sum_modulus_template','source_rows':[52,78],
     'kind':'conservative_shared_template_not_proven_same_original',
     'bindings':{52:[('divided by $10^{5}$','divided by $MODULUS$',1)],
                 78:[('divided by $10^{4}$','divided by $MODULUS$',1)]}},
]

def explicit_split_clusters(all_rows):
    rows={r['source_row']:r for r in all_rows if r['source']==MAIN_SOURCE}
    if len(rows)!=82:raise ValueError('Manual family audit expects pinned 82-row source')
    groups=[]
    for rule in MANUAL_SPLIT_GROUPS:
        normalized=[];members=[]
        for index in rule['source_rows']:
            item=rows[index];text=item['text']
            if rule['bindings'] is None:
                canonical,count=re.subn(r'\\begin\{array\}.*?\\end\{array\}','<ILLUSTRATIVE_ARRAY>',text,flags=re.S)
                if count!=1:raise ValueError('Sudoku illustration anchor changed')
            else:
                canonical=text
                for token,replacement,expected_count in rule['bindings'][index]:
                    if canonical.count(token)!=expected_count:raise ValueError('Explicit numeric template anchor changed')
                    canonical=canonical.replace(token,replacement)
            normalized.append(canonical)
            members.append({'source_row':index,'text_sha256':hashlib.sha256(text.encode('utf-8')).hexdigest(),
                            'model_id':item['row']['model_id'],'reasoning_effort':item['row']['reasoning_effort'],
                            'is_robust':item['row']['is_robust']})
        if len(set(normalized))!=1:raise ValueError('Explicit template remaining structure differs: '+rule['name'])
        texts={rows[i]['text'] for i in rule['source_rows']}
        groups.append({'name':rule['name'],'kind':rule['kind'],'anchor_members':members,
                       'equivalence_check':'exact equality after removing only one illustrative array' if rule['bindings'] is None else 'exact equality after only declared parameter-slot substitutions',
                       'normalized_template_sha256':hashlib.sha256(normalized[0].encode('utf-8')).hexdigest(),
                       'all_matching_source_rows':[i for i,r in rows.items() if r['text'] in texts],
                       'text_nodes':['text:'+hashlib.sha256(t.encode('utf-8')).hexdigest() for t in sorted(texts)],
                       'parameter_bindings':rule['bindings']})
    return groups,{'audited_source_rows':82,'labelled_source_rows':sum(type(r['row']['is_robust']) is bool for r in rows.values()),
                  'audited_distinct_original_texts':len({r['text'] for r in rows.values()}),
                  'audited_labelled_distinct_original_texts':len({r['text'] for r in rows.values() if type(r['row']['is_robust']) is bool}),
                  'method':'Human read of all36original texts, then explicit narrow structural checks of7groups; no generic numeric stripping/fuzzy clustering.',
                  'remaining_independence_limitation':'Unrecognized source/template relationships may remain; these clusters conservatively reduce leakage without certifying unknown original IDs.'}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def audit(runtime):
    runtime=Path(runtime);source=runtime/'sources'
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    all_rows=[]; source_counts=[];original_ids=defaultdict(set)
    for item in manifest:
        for download in item['downloaded']:
            path=Path(download['path'])
            if sha(path)!=download['sha256']:raise ValueError('Source hash changed')
            if item['repo']==MAIN_SOURCE and (item['sha']!=MAIN_REVISION or sha(path)!=MAIN_JSON_SHA):raise ValueError('Manual cluster source binding changed')
            rows=json.loads(path.read_text(encoding='utf-8'))
            source_counts.append({'repo':item['repo'],'rows':len(rows),'models':dict(Counter(r['model_id'] for r in rows)),
                                  'explicit_labels':sum(type(r.get('is_robust',r.get('model_is_robust'))) is bool for r in rows)})
            for index,row in enumerate(rows):
                text=row.get('problem',row.get('original_problem'))
                if not isinstance(text,str) or not text.strip():raise ValueError('Missing text')
                if 'dataset_id' in row and 'problem_id' in row:
                    original_ids[text].add((str(row['dataset_id']),str(row['problem_id'])))
                all_rows.append({'source':item['repo'],'source_row':index,'row':row,'text':text})
    # Join identities only through exact same original text or declared dataset/problem ID.
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra!=rb:parent[max(ra,rb)]=min(ra,rb)
    for item in all_rows:
        text=item['text'];key='text:'+hashlib.sha256(text.encode('utf-8')).hexdigest();find(key)
        for identity in original_ids[text]:union(key,'original:'+json.dumps(identity))
    original_components={key:find(key) for key in list(parent) if key.startswith('text:')}
    manual_groups,human_audit=explicit_split_clusters(all_rows)
    for group in manual_groups:
        for node in group['text_nodes'][1:]:union(group['text_nodes'][0],node)
    for group in manual_groups:
        group['split_group_id']=hashlib.sha256(find(group['text_nodes'][0]).encode()).hexdigest()
    human_audit['manual_groups']=manual_groups
    human_audit['source_dataset']=MAIN_SOURCE;human_audit['source_revision']=MAIN_REVISION;human_audit['source_json_sha256']=MAIN_JSON_SHA
    human_audit['main_source_split_groups_after_correction']=len({find('text:'+hashlib.sha256(r['text'].encode()).hexdigest()) for r in all_rows if r['source']==MAIN_SOURCE})
    write(runtime/'manual-family-audit-private.json',human_audit)
    unique={};duplicates=[];conflicts=[];nulls=[];retained=[]
    for item in all_rows:
        row=item['row']; model=row['model_id']; label=row.get('is_robust',row.get('model_is_robust'))
        if model not in MODELS:continue
        if type(label) is not bool:
            nulls.append({'model_id':model,'source':item['source'],'source_row':item['source_row']});continue
        effort=row.get('reasoning_effort','default')
        family=hashlib.sha256(find('text:'+hashlib.sha256(item['text'].encode('utf-8')).hexdigest()).encode()).hexdigest()
        result={'model_id':model,'reasoning_effort':effort,'problem':item['text'],'is_robust':label,
                'family_id':family,'original_group_id':hashlib.sha256(original_components['text:'+hashlib.sha256(item['text'].encode()).hexdigest()].encode()).hexdigest(),
                'provenance':[{'source':item['source'],'source_row':item['source_row']}]}
        key=(model,effort,item['text'])
        if key in unique:
            existing=unique[key]
            if existing['is_robust']!=label:conflicts.append({'model_id':model,'reasoning_effort':effort,'text_sha256':hashlib.sha256(item['text'].encode()).hexdigest()})
            else:existing['provenance']+=result['provenance'];duplicates.append(key[:2])
        else:unique[key]=result
    rows=list(unique.values())
    coverage=[]
    for model in MODELS:
        selected=[r for r in rows if r['model_id']==model]
        cross_effort=defaultdict(set)
        for r in selected:cross_effort[r['family_id']].add(r['is_robust'])
        coverage.append({'model_id':model,'labelled_rows':len(selected),'families':len(cross_effort),
                         'original_exact_or_declared_id_groups':len({r['original_group_id'] for r in selected}),
                         'class_counts':dict(Counter(str(r['is_robust']) for r in selected)),
                         'effort_class_counts':{e:dict(Counter(str(r['is_robust']) for r in selected if r['reasoning_effort']==e)) for e in sorted({r['reasoning_effort'] for r in selected})},
                         'null_rows':sum(r['model_id']==model for r in nulls),'cross_effort_mixed_label_families':sum(len(v)>1 for v in cross_effort.values()),
                         'policy':'retain exact phase_Q full428; no new length fit' if model==DEEPSEEK else ('fixed preregistered scalar network; full-data refit only, no tuning/OOF/quality claim' if model==MODELS[1] else 'one scalar-length head per model; ignore effort explicitly')})
    data={'rows':rows,'excluded_nulls':nulls,'conflicts':conflicts}
    write(runtime/'prepared-private.json',data)
    audit={'sources':manifest,'source_counts':source_counts,'coverage':coverage,'duplicates_same_label':len(duplicates),
           'conflicts':conflicts,'family_rule':'Exact text/declared dataset+problem ID, then7pinned source-row-anchored manual clusters. Sudoku sameproblem illustration variant;6numeric template clusters conservative for splits/weights/bootstrap, not claimed sameoriginalID.',
           'manual_family_audit_sha256':sha(runtime/'manual-family-audit-private.json'),
           'missing_family_provenance':'train-main-v2 has no original IDs. original_group_id preserves exact/declared identities; family_id is conservative analysis/split cluster. Remaining source independence unverified.',
           'prepared_sha256':sha(runtime/'prepared-private.json')}
    write(runtime/'data-audit.json',audit)
    return audit
