"""Freeze actual neutral pre-evaluation packet; does not run inference."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / '.runtime/deepseek-submission'
SOURCE = Path('C:/Dev/AIMO-phase-summary-study')
COLLECTOR = Path('C:/Dev/AIMO-long-traces/experiments/long-retry-32768-20260920-q04/artifacts/context-retry-payload/research')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    code = [ROOT / 'solutions/deepseek-phase-raw-h' / name
            for name in ('solution.py', 'phase_features.py', 'phase_predictor.py', 'small.txt')]
    code += [ROOT / 'scripts' / name for name in ('export_deepseek_submission.py', 'check_deepseek_submission_cpu.py',
                                                'prepare_deepseek_submission_review.py')]
    exported = json.loads((PRIVATE / 'cpu-export-receipt.json').read_text())
    contract = json.loads((PRIVATE / 'cpu-contract-receipt.json').read_text())
    bundle = json.loads((PRIVATE / 'zip-receipt.json').read_text())
    freeze = Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v2/input-freeze.json')
    packet = dict(
        status='actual_frozen_CPU_verified_ready_for_fresh_independent_PRE_not_yet_evaluated',
        objective='Evaluate per-model DeepSeek robustness accuracy on Codabench16180 Small Model Track with existing raw_h_mlp heads',
        authorization='User authorized this submission with unsupported-model fixed False; localGPU hold explicitly lifted, but no new GPU/LLM inference before fresh PRE and root gate/remarks',
        branch='research/deepseek-submission', source_commit='d7833e5',
        submission_code={str(p.relative_to(ROOT)): digest(p) for p in code},
        actual_source_paths=[str(p) for p in code],
        canonical_reference={str(COLLECTOR / name): digest(COLLECTOR / name)
                             for name in ('_collector.py', '_activation_store.py', 'features.py', '_support.py')},
        input_freeze_sha256=digest(freeze),
        development_inputs=dict(cases=426, families=72, model='DeepSeek-R1-0528-Qwen3-8B',
                                labels_and_folds='unchanged historic frozen family splits; source private, not bundled',
                                acceptance='phase-summary-study-v1 accepted with exploratory limits',
                                source_result_sha256=digest(SOURCE / 'experiments/phase-summary-study-v1/result.json'),
                                preparation_receipt_sha256=digest(SOURCE / '.runtime/phase-summary-study-v1/preparation-receipt.json')),
        frozen_weights=exported['sources'],
        ensemble=dict(members=10, fit='existing outer refits trained on respective train+validation families',
                      full_426_refit=False, retraining=False, threshold=.5, probability_aggregation='arithmetic mean across heads per supplied problem'),
        evaluation_inputs='Private unseen server problem strings grouped by model_id and reasoning_effort; no private IDs/labels accessible. No development data bundled.',
        analysis_unit='Each supplied problem yields one boolean; site reports separate model accuracy. Submission does not family-aggregate test problems.',
        metrics=dict(remote='Read DeepSeek accuracy, formal boolean coverage and invalid_predictions; inspect learned/fallback count logs separately.',
                     local='No new accuracy estimation; CPU serialization/feature/contract parity only.',
                     comparability='Historic .696759 is family OOF AUROC; ensemble unseen per-case accuracy is a different metric and estimator; no69.7accuracy claim.'),
        method=dict(phases=['Q', 'R', 'A', 'G'], h='All36 block outputs before global final norm,4096 coordinates',
                    moments='SequentialCPU FP32 Welford means/M2 on nativeFP16 hook states; same token position/order as canonical collector',
                    prompt='Single user message, existing cached pinned chat template and add_generation_prompt=True; Q uses fully-contained offset tokens',
                    generation='Greedy token loop; forward each selected token includingEOS; no sampling; EOS or model-context stop',
                    masks='Generated close-think marker tokens,EOS and whitespace-only pieces excluded; exactly1marker yieldsR/A; absent/ambiguous yieldsG',
                    preprocessing='36x32768 h mean thenM2 phase-major withinblock; missingn0→NaN,FP64signedlog1p, frozen train-onlymean/scale; missing→0;clip±20;14length/count/missing covariates',
                    model_revision='6e8885a6ff5c1dc5201574c8fd700323f23c25fa',
                    dtype='FP16 backbone; CPUFP32head', rope='Legacy vLLM YaRN scoped policy attention_factor1.0',
                    tokenizer_sha256='106eab4cb832e00f0c0b78a77e7ee766a948cdfaa61a78bc3dfb70923da2662f',
                    effort='accepted, not used to alter trained prompt/greedy policy; no effort-specific calibration'),
        runtime=dict(total_worker_limit_seconds=3600, internal_shared_seconds=3450, reserve_seconds=150,
                     device='Remote single96GBGPU; local noCUDA/LLM executed',
                     budget_allocation='Current batch cases receive equal dynamic share of remaining globaltime. Different future groups not known; shared deadline prevents reset.',
                     time_enforcement='Cooperative betweenforwards; cannot preempt hanging model-load/kernel; externalworker enforces3600.',
                     network='disabled; allfrom_pretrained local_files_only=True; no models downloaded/bundled',
                     unsupported_models='fixedFalse, learned=0 inlogs',
                     nonEOS='fixedFalse, partialmoments never scored',
                     error='fixedFalse with error_type; remainingbatch staysFalse',
                     remote_speed_or_fullEOS_coverage='unmeasured; long generation cost may yield mostlyfixedFalse'),
        checks=dict(cpu_export=exported['status'], tensor_export_exact=exported['tensor_export_exact'],
                    oof_parity_rows=exported['oof_parity_rows'], max_oof_abs_error=exported['max_abs_error'],
                    cleanZIP_toy_contract=contract, tokenizer_and_config_CPU='offline AutoConfig/PreTrainedTokenizerFast matches pinnedrevision/rawYaRN/tokenizerSHA; onlymetadata loaded',
                    docker='not executed', LLM='not executed', cuda='not invoked'),
        local_checkpoint_inventory='C:/Users/urako/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-0528-Qwen3-8B/snapshots/6e8885a6ff5c1dc5201574c8fd700323f23c25fa has config/tokenizer only; no baseweights there. Other searches do not establish availability.',
        package=bundle,
        receipt_hashes={name: digest(PRIVATE / name) for name in ('cpu-export-receipt.json', 'cpu-contract-receipt.json', 'zip-receipt.json')},
        gate='Fresh one-shotGPT-6Sol without conversation history checks actual frozen code/data/settings before remoteevaluation; root deliversremarks to user and resolvesmaterialerrors beforeupload. New independentPOST afteractualevaluation beforeclaims.')
    assert digest(bundle['path']) == bundle['sha256']
    dest = PRIVATE / 'neutral-pre-review-packet.json'
    dest.write_text(json.dumps(packet, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(status=packet['status'], packet=str(dest), sha256=digest(dest))))

if __name__ == '__main__':
    main()
