"""Clean ZIP arithmetic/tensor/serialization parity; no generalization metric."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import tempfile
import zipfile
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];PRIVATE=ROOT/'.runtime/phase-q-submission-v1'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location('phase_q_export_preparation',ROOT/'research/phase_q_submission.py')
    preparation=importlib.util.module_from_spec(spec);spec.loader.exec_module(preparation)
    np_,torch_,h5py,historic,mask,logged_features=preparation.modules()
    # Forget solution modules imported from the repository before cleanZIPload.
    for name in ('solution','phase_features','phase_predictor'):sys.modules.pop(name,None)
    with tempfile.TemporaryDirectory(prefix='phase-q-clean-zip-',dir=PRIVATE) as temporary:
        dest=Path(temporary);archive=PRIVATE/'deepseek-phase-q-full428-small.zip'
        allowed=['solution.py','phase_features.py','phase_predictor.py','small.txt','artifacts/full-data.npz','artifacts/metadata.json']
        with zipfile.ZipFile(archive) as z:
            assert sorted(z.namelist())==sorted(allowed) and z.testzip() is None
            assert all(not Path(x).is_absolute() and '..' not in Path(x).parts for x in z.namelist())
            z.extractall(dest)
        sys.path.insert(0,str(dest));import phase_predictor;import solution;import phase_features
        assert Path(phase_predictor.__file__).parent==dest and Path(solution.__file__).parent==dest
        assert solution.are_robust('unsupported','default',['x','y'])==[False,False]
        assert solution.are_robust(phase_features.MODEL_ID,'default',[])==[]
        predictor=phase_predictor.Predictor()
        with np.load(PRIVATE/'fit/transform.npz',allow_pickle=False) as original:
            state={k:original[k].copy() for k in ('mean','scale','cov_mean','cov_scale')}
        assert all(np.array_equal(state[k],predictor.state[k]) for k in state)
        assert all(np.isfinite(a).all() for a in state.values())
        assert state['mean'].shape==(8192,) and state['scale'].shape==(8192,)
        assert state['cov_mean'].shape==(8,) and state['cov_scale'].shape==(8,)
        assert (state['scale']>0).all() and (state['cov_scale']>0).all()
        checkpoint=torch.load(PRIVATE/'fit/best.pt',map_location='cpu',weights_only=True)
        model=historic.Head(8192,8,checkpoint['config']);model.load_state_dict(checkpoint['model']);model.eval()
        assert all(torch.equal(v,checkpoint['model'][k]) and torch.isfinite(v).all() for k,v in predictor.model.state_dict().items())
        rows,extra,frozen=preparation.inputs();view=preparation.View(rows,checkpoint['config'],np,h5py)
        indices=[0,1,426,427];x,c=historic.transform(view,indices,state);errors=[]
        with torch.inference_mode():reference=torch.sigmoid(model(x,c)).numpy()
        for index,expected in zip(indices,reference):
            moments=view.moments(index);n=int(moments['phase_h_n'][0]);mean=moments['phase_h_mean'].reshape(4,36,4096)[0];m2=moments['phase_h_m2'].reshape(4,36,4096)[0]
            actual=predictor.probability(n,mean,m2);errors.append(abs(actual-float(expected)))
        assert max(errors)<2e-6,errors
        # Clean uploaded modules in the original CPU collector/contract fixtures.
        fixture_spec=importlib.util.spec_from_file_location('phase_q_clean_export_fixture',ROOT/'scripts/check_phase_q_submission_cpu.py')
        fixtures=importlib.util.module_from_spec(fixture_spec);fixture_spec.loader.exec_module(fixtures)
        contract=fixtures.checks()
        receipt=dict(status='passed_cleanZIP_CPU_serialization_contract_no_LLM_or_generalization',scientific_fits=0,
            learned_CPU_inference_scope='Four existing trainingcase arithmeticserialization checks only (old2,new2), notvalidation/generalization estimation',
            learned_parity_cases=len(indices),max_abs_error=max(errors),all_model_tensors_exact=True,all_transform_arrays_exact=True,
            finite_weights_and_scaler=True,positive_scales=True,scaler_shapes_valid=True,cleanZIP_module_paths_verified=True,
            archive_sha256=sha(archive),strict_archive_allowlist=allowed,CPU_synthetic_contract=contract,
            fitted_checkpoint_sha256=sha(PRIVATE/'fit/best.pt'),fitted_transform_sha256=sha(PRIVATE/'fit/transform.npz'),
            inference_module_sha256=sha(dest/'phase_predictor.py'),diagnostic_code_sha256=sha(Path(__file__)))
        (PRIVATE/'cpu-export-contract-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt))

if __name__=='__main__':main()
