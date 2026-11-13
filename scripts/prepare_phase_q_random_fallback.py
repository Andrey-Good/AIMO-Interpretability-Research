"""Standalone CPU packaging/contract stage; never fit or run a learned head."""
import ast
from contextlib import redirect_stdout
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'solutions/deepseek-phase-q'
TARGET=ROOT/'solutions/deepseek-phase-q-random-fallback'
PRIVATE=ROOT/'.runtime/phase-q-random-fallback-v1'
PREDECESSOR=ROOT/'.runtime/phase-q-submission-v1'
OLD_ZIP=PREDECESSOR/'deepseek-phase-q-full428-small.zip'
OLD_SHA='ec0afa86ab0ffe2efa2c07d7db039fb86974fb39e8af4f67cf81759434d8bfb2'
SEED='phase-q-random-fallback-v1-fixed-seed-20261006'
ALLOWLIST=['solution.py','phase_features.py','phase_predictor.py','small.txt','artifacts/full-data.npz','artifacts/metadata.json']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def learned_ast(path):
    tree=ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='are_robust')
    def is_unsupported(node):
        return isinstance(node,ast.If) and isinstance(node.test,ast.Compare) and ast.dump(node.test)==ast.dump(ast.parse('model_id != MODEL_ID',mode='eval').body)
    removed=[n for n in function.body if is_unsupported(n)]
    assert len(removed)==1
    function.body=[n for n in function.body if not is_unsupported(n)]
    return ast.dump(function,include_attributes=False)

def make():
    if (PRIVATE/'neutral-pre-review-packet.json').exists():raise RuntimeError('Frozen PRE already exists; inspect before any replacement')
    assert sha(OLD_ZIP)==OLD_SHA
    with zipfile.ZipFile(OLD_ZIP) as z:
        assert sorted(z.namelist())==sorted(ALLOWLIST)
        for name in ALLOWLIST:assert z.read(name)==(SOURCE/name).read_bytes(),name
    source_ast=learned_ast(SOURCE/'solution.py');target_ast=learned_ast(TARGET/'solution.py');assert source_ast==target_ast
    preserved={name:sha(TARGET/name) for name in ['phase_features.py','phase_predictor.py','small.txt','artifacts/full-data.npz']}
    assert all((TARGET/name).read_bytes()==(SOURCE/name).read_bytes() for name in preserved)
    metadata=read(SOURCE/'artifacts/metadata.json')
    metadata.update(method='phase_0_h_full428_fixed_refit_with_unsupported_SHA256_coin',variant='phase-q-random-fallback-v1',unsupported_models='deterministic pseudorandom faircoin, probability.5; no learned transfer',
        unsupported_random_seed=SEED,unsupported_coin_rule='SHA256 UTF8 fields eachprefixedby8byteunsignedbigendianbytelength: domain,seed,model_id,reasoning_effort,exactproblem; firstdigestbytelowbit -> bool',
        coin_domain='unsupported-fair-coin-v1',genuine_DeepSeek_fallback='False unchanged for unsupported Qlength,deadline,load/capture errors',
        score_claim='No expected50% accuracy guarantee; coinfairness across inputs is a pseudorandom heuristic, actualaccuracy unknown',new_training=False,predecessor_archive_sha256=OLD_SHA)
    save(TARGET/'artifacts/metadata.json',metadata)
    archive=PRIVATE/'deepseek-phase-q-random-fallback-small.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ALLOWLIST:z.write(TARGET/name,name)
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist())==sorted(ALLOWLIST) and z.testzip() is None
        with zipfile.ZipFile(OLD_ZIP) as old:
            assert all(z.read(name)==old.read(name) for name in preserved)
    # Import only from a clean temporary extraction. Importing torch does not
    # create a model or initialize CUDA; unsupported path must not call loader.
    with tempfile.TemporaryDirectory(prefix='phase-q-random-clean-',dir=PRIVATE) as temporary:
        directory=Path(temporary)
        with zipfile.ZipFile(archive) as z:z.extractall(directory)
        sys.path.insert(0,str(directory));solution=importlib.import_module('solution')
        assert Path(solution.__file__).parent==directory and solution.RANDOM_SEED==SEED
        def forbidden(*args,**kwargs):raise AssertionError('unsupported path called learned/backbone code')
        solution.load_offline=forbidden;solution.Predictor=forbidden;solution.collect=forbidden
        problems=[f'fixture-problem-{i}' for i in range(4096)]
        with redirect_stdout(io.StringIO()) as captured:
            answers=solution.are_robust('fixture-unknown-model','default',problems)
            repeated=solution.are_robust('fixture-unknown-model','default',problems)
            reordered=solution.are_robust('fixture-unknown-model','default',list(reversed(problems)))
            split=solution.are_robust('fixture-unknown-model','default',problems[:137])+solution.are_robust('fixture-unknown-model','default',problems[137:])
            empty=solution.are_robust('fixture-unknown-model','default',[])
            timeout_before=solution._DEADLINE;solution._DEADLINE=0
            deep_fallback=solution.are_robust(solution.MODEL_ID,'default',['fixture'])
            solution._DEADLINE=timeout_before
        assert answers==repeated==list(reversed(reordered))==split
        assert len(answers)==4096 and all(type(v) is bool for v in answers) and empty==[] and deep_fallback==[False]
        assert .45<sum(answers)/len(answers)<.55
        # Exact UTF8/length encoding independent implementation and edgefields.
        import hashlib as independent_hash
        for model,effort,problem in [('ab','c','x'),('a','bc','x'),('fixture','low',''),('fixture','low',' Пример\n'),('fixture','low','Пример\n')]:
            fields=['unsupported-fair-coin-v1',SEED,model,effort,problem]
            payload=b''.join(len(v.encode('utf-8')).to_bytes(8,'big')+v.encode('utf-8') for v in fields)
            assert solution.unsupported_coin(model,effort,problem)==bool(independent_hash.sha256(payload).digest()[0]&1)
        events=[json.loads(line) for line in captured.getvalue().splitlines()]
        assert any(e.get('fallback')=='unsupported_random_coin' and e['learned']==0 for e in events)
        assert any(e.get('fallback')=='total_time_budget' for e in events)
    receipt=dict(status='passed_CPU_packaging_contract_no_fit_or_learned_inference',new_fits=0,learned_predictor_inferences=0,LLM_inferences=0,CUDA_work=False,
        predecessor_zip_sha256=OLD_SHA,archive_sha256=sha(archive),preserved_payload_bytes_exact=preserved,
        genuine_DeepSeek_are_robust_AST_unchanged_except_unsupported_branch=True,genuine_DeepSeek_AST_sha256=hashlib.sha256(source_ast.encode()).hexdigest(),
        fixed_seed=SEED,fixture_cases=4096,fixture_True_count=sum(answers),fixture_False_count=len(answers)-sum(answers),fixture_true_fraction=sum(answers)/len(answers),fixture_scope='Unlabelled syntheticcoinbalance/interface checks only, notaccuracy test or seedselection',
        repeat_identity=True,reorder_identity=True,batch_split_identity=True,Python_boolean_types=True,empty_batch=True,independent_length_delimited_rule_match=True,
        unsupported_never_calls_predictor_or_loader=True,genuine_DeepSeek_deadline_fallback_False=True,randomized_vs_genuine_fallback_logs_distinct=True,
        strict_archive_allowlist=ALLOWLIST,archive_members_equal_current_solution=True,diagnostic_source_sha256=sha(Path(__file__)))
    save(PRIVATE/'cpu-packaging-receipt.json',receipt)
    zipreceipt=dict(path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,members=ALLOWLIST,privacy='Only inferencecode,aggregatelearnedhead/scaler,methodmetadata; no tasks,labels,IDs,folds,activations,logs,keys,baseweights')
    save(PRIVATE/'zip-receipt.json',zipreceipt)
    code=[TARGET/name for name in ALLOWLIST[:4]]+[Path(__file__)]
    packet=dict(status='actual_new_variant_CPU_verified_no_new_remote_evaluation_awaiting_fresh_PRE',objective='New SmallModelTrack runtimevariant: sameacceptedDeepSeekQhead, deterministicunsupportedfaircoin insteadofFalse',
        authorization='Userexplicitlyrequested randomizedbool probability.5 for othermodels and newvariantupload; nofits/GPU/downloads/labels/splits changes',
        actual_source_paths=[str(p) for p in code],code_sha256={str(p):sha(p) for p in code},actual_metadata_path=str(TARGET/'artifacts/metadata.json'),actual_metadata_sha256=sha(TARGET/'artifacts/metadata.json'),
        accepted_DeepSeek_payload_reference=dict(predecessor_zip_path=str(OLD_ZIP),predecessor_zip_sha256=OLD_SHA,original_source_folder=str(SOURCE),unchanged_bytes=preserved,source_fit='One existing428case/72family5epochfull-datafit; no newfit orfeatureselection',
            existing_checkpoint_sha256='f45fa5c71d4fad805f887bbecafbe24934ad93d5139209eb4f8a8145ba901dc2',existing_transform_sha256='da9b0cc14ef4279a2e0b9e2032cab03a85e4eeec838907fdf00a67f160b0472f'),
        random_rule=dict(seed=SEED,domain='unsupported-fair-coin-v1',algorithm='SHA256 over orderedUTF8fields:domain,seed,modelID,effort,exactproblem. Eachfield has8byteunsignedbigendianbytelengthprefix. Firstdigestbyte lowbit convertedPythonbool.',
            scope='model_id != exactDeepSeekMODEL_ID only',probability='Pseudorandomfaircoin .5 expectation acrossinputs; deterministic percase; no accuracy guarantee',input_handling='Exactinputstrings includingUnicode/whitespace; no normalization. Duplicate(model,effort,problem) receives samecoin; effort changesinputdomain.',selection='Onefixedseed beforefixturesornewremotescore; noseedsearch orobservedlabel/scoretestaccess'),
        DeepSeek_policy=dict(learned_path='ASTunchanged exceptremovedunsupportedbranch; extractor/predictor/artifact byteexactwithacceptedpredecessor',genuine_fallback='Falseunchanged forload/captureerror,deadline,Q<=1,promptlimit',threshold=.5,fullchat_prefill=True,backbone='DeepSeek-R1-0528-Qwen3-8B pinnedrevision6e8885a6ff5c1dc5201574c8fd700323f23c25fa;local_files_onlyTrue',runtime_limit='shared3450s internaldeadline frommoduleimport; workerexternallimit3600s; no newlocalbackboneexecution'),
        analysis_unit='Oneboolean per suppliedproblem. Overallscore mixesDeepSeeklearned+unsupportedcoin+genuineFalsefallback. ReportDeepSeekscoreanddenominator separately; random policy isnotlearnedtransfer.',
        CPU_receipt=receipt,CPU_receipt_path=str(PRIVATE/'cpu-packaging-receipt.json'),CPU_receipt_sha256=sha(PRIVATE/'cpu-packaging-receipt.json'),package=zipreceipt,
        source_state=dict(originalZIP_and_source_unchanged=True,existingremote_submissions_untouched=[963021,964322],newsitewrites=False,newfits=0,newlearned_evaluations=0),
        limitations=['A deterministicSHA256bit is a pseudorandomheuristic, not guaranteedexact50%coverage oraccuracy onafinitehiddenbatch.', 'Correlation forduplicates is intentional caseidentityreproducibility; thisdoesnotaddindependent stochasticdraws.', 'Remote numerics/cache/throughput requireactualpilot evidence; previouspackage acceptance doesnotprove thisremoteexecution.', 'PriorBrowserUsesecuritydenial cannotbebypassed; upload requiresallowedtoolpermission oruser manualupload.', 'Competitionrulecheck is handledseparately; thispacket doesnotassert competitionpolicycompliance.'],
        gate='Freshone-shotGPT6Sol nohistory reviewsactualnewcode/rule/package/CPUevidence beforeanynewsiteevaluation; rootdeliversremarksandresolvesmaterialerrors beforepublication. Stop at PRE; no scoreclaim.')
    save(PRIVATE/'neutral-pre-review-packet.json',packet)
    print(json.dumps(dict(packet=str(PRIVATE/'neutral-pre-review-packet.json'),packet_sha256=sha(PRIVATE/'neutral-pre-review-packet.json'),ZIP=zipreceipt,CPU=receipt)))

if __name__=='__main__':make()
