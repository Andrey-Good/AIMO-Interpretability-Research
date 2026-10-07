"""Strict MAIN resume contract with fake Drive bytes; stdlib, no models/GPU."""
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass,asdict
import ast,hashlib,json,time,tempfile,copy,uuid,os
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'research/_molab_runner.py'
tree=ast.parse(SRC.read_text())
pins=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PINNED_MODELS' for t in n.targets)))
models={k:v for k,v in pins.items() if k!='Qwen/Qwen3.5-4B'}
class Drive:
 def __init__(self):self.data={};self.keys={};self.invalid=False;self.service=self
 def files(self):return self
 def get(self,*,fileId,**_):
  b=self.data[fileId];return SimpleNamespace(execute=lambda:{'id':fileId,'size':len(b),'sha256Checksum':hashlib.sha256(b).hexdigest()})
 def _lookup(self,key):
  if self.invalid:return [{'id':'invalid'}]
  return [self.get(fileId=i).execute() for i in self.keys.get(key,[])]
 def put(self,name,data,key=None):
  data=json.dumps(data,sort_keys=True).encode() if isinstance(data,dict) else data
  rid=str(len(self.data));self.data[rid]=data
  if key:self.keys.setdefault(key,[]).append(rid)
  sha=hashlib.sha256(data).hexdigest()
  return {'name':name,'remote_id':rid,'size':len(data),'sha256':sha,'remote_checksum':sha,'status':'remote_verified'}
 def upload(self,path,*,case_key,deadline):
  receipt=self.put(path.name,path.read_bytes(),hashlib.sha256(f'{case_key}/{path.name}'.encode()).hexdigest())
  atomic_json(path.with_name(path.name+'.remote-receipt.json'),receipt);return receipt

def atomic_json(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def no_model(*_):raise AssertionError('Unexpected model loading')
ns={'os':os,'Path':Path,'SimpleNamespace':SimpleNamespace,'asdict':asdict,'dataclass':dataclass,'time':time,'json':json,'hashlib':hashlib,'uuid':uuid,'atomic_json':atomic_json,'sha256_file':sha,'COLLECTION_MODELS':models,'PINNED_MODELS':pins,'BUFFER_LIMIT':2*1024**3,'__file__':str(SRC),'load_model':no_model,'unload_model':lambda *_:None,'DriveUploader':Drive,'verified_eos':lambda *_:False,'_activation_bound':lambda *_:0,'load_native_tokenizer':no_model}
ct=ast.parse((ROOT/'research/_molab_collector.py').read_text());cs=next(n for n in ct.body if isinstance(n,ast.ClassDef) and n.name=='CollectorSettings')
exec(compile(ast.Module(body=[cs],type_ignores=[]),'collector_settings','exec'),ns)
collector=SimpleNamespace(__file__=str(ROOT/'research/_molab_collector.py'),CollectorSettings=ns['CollectorSettings'],_choose_chat_template=lambda tok,case:('native-fixture','default'),settings_hash=lambda *a,**k:'fixture',collect_case=no_model)
ns['collector']=collector
names={'_main_protocol','digest','validate_config','queue','buffer_bytes','upload_paths','shard_paths','_verified_receipt_bytes','_verify_main_final','verified_main_terminal','_prepared_case','stage_deadline','run_session'}
body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names or isinstance(n,ast.ClassDef) and n.name=='BufferUsage']
exec(compile(ast.Module(body=body,type_ignores=[]),str(SRC),'exec'),ns)
ns['_remote_bytes']=lambda svc,rid,deadline:svc.data[rid]
def make_case(index):
 text=f'Synthetic original {index}'
 return {'task_id':str(index),'original_text':text,'original_text_sha256':hashlib.sha256(text.encode()).hexdigest(),'family_id':str(index),'split_group_id':str(index),'source_provenance':[],'published_label_records':[]}
cfg={'models':[{'model_id':k,'revision':v,'architecture':'Fake'} for k,v in models.items()],'cases':[make_case(0),make_case(1)],'pilot_task_ids':['0','1'],'variants_enabled':False,'buffer_limit_bytes':ns['BUFFER_LIMIT'],'attention_backend':'eager','temperature':1.,'top_k':40,'top_p':.95,'pilot_max_new_tokens':256,'main_max_new_tokens':100000,'chunk_tokens':64,'stop_reserve_seconds':900,'base_seed':0}
sources={p.name:sha(p) for p in [SRC,ROOT/'research/_molab_collector.py',ROOT/'research/_molab_io.py']}
tok=SimpleNamespace(_molab_native={'fixture':True})
prepared=[ns['_prepared_case'](cfg,s,cfg['cases'][0],0,'main',sources,tok,{'tokenizer':tok._molab_native}) for s in cfg['models']]
def protocol(prepared_case):
 case,settings,identity=prepared_case;settings=asdict(settings)
 common={'collector_version':'molab-collector-v1','case_identity':{k:case[k] for k in ['case_id','task_id','model_id','model_revision','tokenizer_id','tokenizer_revision','settings_hash']},'model_class':'Fake','model_config_type':'fake','model_parameter_dtypes':['bfloat16'],'code_versions':{**sources,'collector':'molab-collector-v1','collector_sha256':sources['_molab_collector.py'],'torch':'fake','transformers':'fake'},'caller_settings':settings,'effective_generation_settings':settings,'original_text':case['original_text'],'messages':[{'role':'user','content':case['original_text']}],'chat_template':case['chat_template'],'chat_template_name':case['chat_template_name'],'chat_template_sha256':hashlib.sha256(case['chat_template'].encode()).hexdigest(),'prompt_token_count':2,'prompt_answer_boundary_position':2,'rendered_prompt':'native-fixture-rendered','backend':'eager','seed':0,'selection':'none','position_policy':'absolute token indices; native model prepare_inputs_for_generation and native causal masks','stored_vectors':'input embedding and actual branch additions, never residual sums','resume_policy':'restart incomplete case with a new attempt_id; no KV state restoration','top20_alignment':'logit row at token position p predicts p+1; final collected row has no observed next token','roles':'token_origin: 0=prompt, 1=generated; special tokens are marked separately'}
 context=5 if case['model_id'].startswith('allenai/') else 131072
 return {'schema':common,'final':{**common,'prompt_token_ids':[11,12],'model_context_cap':context,'model_context_cap_source':'FakeConfig.max_position_embeddings'},'layers':2,'hidden':3}
def protocol_loader(spec,cache,case,settings,tokenizer):return protocol((case,settings,case['case_id']))
def fixture(status,prepared_case):
 case,settings,identity=prepared_case;settings=asdict(settings);d=Drive();prompt=2;generated=100000 if status=='MAX_GENERATION_CAP' else 3;total=prompt+generated;commits=[];pos=0;attempt='synthetic-attempt'
 while pos<total:
  count=min(64,total-pos);shard=d.put(f'chunk-{len(commits):06d}.npz',b'fake-native-payload')
  shapes={k:[count] for k in ['positions','token_ids','special_token_mask','token_origin']};shapes.update({'input_embedding_bits':[count,3],'attention_addition_bits':[count,2,3],'mlp_addition_bits':[count,2,3],'top20_logit_bits':[count,20],'top20_token_ids':[count,20]})
  schema={**protocol(prepared_case)['schema'],'attempt_id':attempt,'chunk_index':len(commits),'token_count':count,'global_start_position':pos,'global_end_position':pos+count-1,'array_shapes':shapes,'array_dtypes':{**{k:'uint16' for k in ['input_embedding_bits','attention_addition_bits','mlp_addition_bits','top20_logit_bits']},'top20_token_ids':'int64','positions':'int64','token_ids':'int64','special_token_mask':'uint8','token_origin':'uint8'},'activation_dtype':'bfloat16','logit_dtype':'bfloat16','backend':'eager','model_parameter_dtypes':['bfloat16']}
  manifest={'identity_hash':identity,'attempt_id':attempt,'stage':'main','case':case,'settings':settings,'input_manifest_sha256':None,'shard':shard,'schema':schema}
  mr=d.put(f'chunk-{len(commits):06d}.manifest.json',manifest);commits.append({'status':'committed','shard':shard,'manifest':mr});pos+=count
 record={**protocol(prepared_case)['final'],'stage':'main','identity_hash':identity,'attempt_id':attempt,'status':status,'case':case,'settings':settings,'input_manifest_sha256':None,'attempt_complete':True,'technical_attempt_complete':True,'error':None,'unconsumed_pending_token_id':None,'prompt_token_count':prompt,'generated_tokens_sampled':generated,'tokens_written':total,'tokens_consumed_and_captured':total,'chunks_written':len(commits),'commits':commits,'eos_complete':status=='EOS','main_eligible_completion':status=='EOS','model_context_cap':protocol(prepared_case)['final']['model_context_cap'],'terminal_detail':None,'reconstruction_verification':{'enabled':True},'reference_checks':{'native':{'bit_mismatches':0}}}
 final=d.put('case-final.json',record);pointer={'identity_hash':identity,'attempt_id':attempt,'stage':'main','status':status,'technical_attempt_complete':True,'final_receipt':final};key=hashlib.sha256(f'{identity}/main-terminal.json'.encode()).hexdigest();pr=d.put('main-terminal.json',pointer,key)
 return d,record,final,pointer,pr,key

def check(d,prepared_case):
 case,settings,identity=prepared_case
 return ns['verified_main_terminal'](d,identity,time.monotonic()+60,case=case,settings=asdict(settings),input_sha256=None,protocol=protocol(prepared_case))
valid=[]
for index,status in enumerate(['MAX_GENERATION_CAP','EOS','MODEL_CONTEXT_CAP']):
 data=fixture(status,prepared[index]);assert check(data[0],prepared[index])==status;valid.append(data)
# Independently corrupted complete-record bodies are resealed in fake server,
# so acceptance cannot rely solely on transport checksums.
def reject_record(change):
 d,record,final,pointer,pr,key=fixture('EOS',prepared[1]);change(record)
 final=d.put('case-final.json',record);pointer['final_receipt']=final;d.keys[key]=[];d.put('main-terminal.json',pointer,key)
 try:check(d,prepared[1])
 except (ValueError,KeyError):return
 raise AssertionError('Invalid complete record accepted')
for mutate in [lambda r:r.update(stage='pilot'),lambda r:r.update(attempt_complete=False),lambda r:r.update(status='STOP_REQUESTED'),lambda r:r.update(unconsumed_pending_token_id=7),lambda r:r.update(generated_tokens_sampled=4),lambda r:r.update(main_eligible_completion=False),lambda r:r.update(chunks_written=0),lambda r:r.update(effective_generation_settings={**r['settings'],'max_new_tokens':256}),lambda r:r.update(prompt_token_ids=[99,98]),lambda r:r.update(model_context_cap=7)]:reject_record(mutate)
for kind in ['invalidated','duplicatepointer','wrongreceipt','gap','duplicateartifact','wrongattempt','missingartifact','wrongdtype','wrongprotocol','wrongboundary','wrongcaseidentity','wrongsource','wrongtemplate']:
 d,record,final,pointer,pr,key=fixture('EOS',prepared[1])
 if kind=='invalidated':d.invalid=True
 elif kind=='duplicatepointer':d.keys[key].append(pr['remote_id'])
 elif kind=='wrongreceipt':d.data[record['commits'][0]['shard']['remote_id']]+=b'corrupt'
 elif kind=='missingartifact':del d.data[record['commits'][0]['shard']['remote_id']]
 else:
  mr=record['commits'][0]['manifest'];m=json.loads(d.data[mr['remote_id']])
  if kind=='gap':m['schema']['global_start_position']=1
  elif kind=='wrongattempt':m['attempt_id']='other'
  elif kind=='wrongprotocol':m['schema']['effective_generation_settings']={**record['settings'],'max_new_tokens':256,'temperature':9}
  elif kind=='wrongboundary':m['schema']['prompt_answer_boundary_position']=0
  elif kind=='wrongcaseidentity':m['schema']['case_identity']={'task_id':'wrong'}
  elif kind=='wrongsource':m['schema']['code_versions']={'_molab_runner.py':'wrong'}
  elif kind=='wrongtemplate':m['schema']['chat_template_sha256']='wrong'
  elif kind=='wrongdtype':m['schema']['activation_dtype']='float32'
  elif kind=='duplicateartifact':record['commits'].append(record['commits'][0]);record['chunks_written']+=1
  record['commits'][0]['manifest']=d.put(mr['name'],m)
  final=d.put('case-final.json',record);pointer['final_receipt']=final;d.keys[key]=[];d.put('main-terminal.json',pointer,key)
 try:check(d,prepared[1])
 except (ValueError,KeyError):pass
 else:raise AssertionError(kind+' accepted')
# Real production session preflight skips all three historical terminal statuses
# before its loader, then advances to the first unsaved original on both restarts.
original_remote=ns['_remote_bytes'];active=[None]
class SessionDrive:
 def __init__(self):self.service=self
 def _lookup(self,key):
  for entry in valid:
   found=entry[0]._lookup(key)
   if found:active[0]=entry[0];return found
  return []
 def files(self):return active[0].files()
 def upload(self,path,**kw):return valid[0][0].upload(path,**kw)
ns['_remote_bytes']=lambda svc,rid,deadline:active[0].data[rid]
for restart in range(2):
 calls=[]
 def next_unsaved(spec,cache):calls.append(spec['model_id']);raise RuntimeError('Expected unsaved original boundary')
 with tempfile.TemporaryDirectory() as tmp:
  try:
   ns['run_session'](cfg,None,'fake',Path(tmp),'main',time.monotonic()+10000,loader=next_unsaved,tokenizer_loader=lambda *_:tok,protocol_loader=protocol_loader,uploader_factory=lambda *_:SessionDrive())
  except RuntimeError as e:assert 'Expected unsaved original boundary' in str(e)
  else:raise AssertionError('Unsaved original did not advance to loader')
  result=json.loads((Path(tmp)/'status.json').read_text())
  assert result['technical_main_cases']==3 and result['skipped_verified_main_terminal']==3
  assert result['verified_main_terminal_counts']=={'EOS':1,'MAX_GENERATION_CAP':1,'MODEL_CONTEXT_CAP':1}
  assert calls==[cfg['models'][0]['model_id']]
# Exercise production final->strict verification->terminal marker publication,
# then a fresh session skips the six exact EOS identities without loader calls.
ns['_remote_bytes']=original_remote
class Vector(list):
 @property
 def shape(self):return (len(self),)
 @property
 def nbytes(self):return len(self)*8
class Array:
 nbytes=64

def fake_shard(directory,index,arrays,schema):
 path=directory/f'chunk-{index:06d}.npz';path.write_bytes(b'fake-native-payload');return {}
ns['write_shard']=fake_shard

def commit_shard(self,path,*,case_key,manifest,deadline):
 shard=self.upload(path,case_key=case_key,deadline=deadline)
 mp=path.with_name(path.name+'.manifest.json');atomic_json(mp,{**manifest,'shard':shard})
 mr=self.upload(mp,case_key=case_key,deadline=deadline);path.unlink()
 return {'status':'committed','shard':shard,'manifest':mr}
Drive.commit_shard=commit_shard

def collect_fake(model,tokenizer,case,settings,sink,**kw):
 proto=protocol_loader(None,None,case,settings,tokenizer)
 shapes={k:[3] for k in ['positions','token_ids','special_token_mask','token_origin']}
 shapes.update({'input_embedding_bits':[3,3],'attention_addition_bits':[3,2,3],'mlp_addition_bits':[3,2,3],'top20_logit_bits':[3,20],'top20_token_ids':[3,20]})
 arrays={k:Array() for k in shapes};arrays['positions']=Vector([0,1,2])
 schema={**proto['schema'],'attempt_id':kw['attempt_id'],'chunk_index':0,'token_count':3,'global_start_position':0,'global_end_position':2,'array_shapes':shapes,'array_dtypes':{**{k:'uint16' for k in ['input_embedding_bits','attention_addition_bits','mlp_addition_bits','top20_logit_bits']},'top20_token_ids':'int64','positions':'int64','token_ids':'int64','special_token_mask':'uint8','token_origin':'uint8'},'activation_dtype':'bfloat16','logit_dtype':'bfloat16','backend':'eager','model_parameter_dtypes':['bfloat16']}
 sink(arrays,schema)
 return SimpleNamespace(status='EOS',metadata={**proto['final'],'attempt_complete':True,'tokens_written':3,'tokens_consumed_and_captured':3,'chunks_written':1,'prompt_token_count':2,'generated_tokens_sampled':1,'unconsumed_pending_token_id':None,'error':None,'reconstruction_verification':{'enabled':True},'reference_checks':{'native':{'bit_mismatches':0}}})
shared=Drive();loads=[]
def fake_load(spec,cache):loads.append(spec['model_id']);return SimpleNamespace(_molab_runtime={'tokenizer':tok._molab_native}),tok
with tempfile.TemporaryDirectory() as tmp:
 for session in range(2):
  loads.clear()
  result=ns['run_session'](cfg,None,'fake',Path(tmp)/str(session),'main',time.monotonic()+10000,loader=fake_load,collect=collect_fake,tokenizer_loader=lambda *_:tok,protocol_loader=protocol_loader,uploader_factory=lambda *_:shared)
  assert result['phase']=='main_queue_finished' and result['technical_main_cases']==6
  if session==0:assert result['uploaded_cases']==6 and len(loads)==6
  else:assert result['skipped_verified_main_terminal']==6 and not loads
print(json.dumps({'valid_terminal_statuses':3,'reject_cases':23,'successive_session_preflight_checks':2,'new_final_marker_publish_and_resume_checks':2,'skip_without_model_loading':True,'advance_to_unsaved_original':True,'real_generation_run':False,'fake_collect_calls':6,'weights_loaded':False}))
