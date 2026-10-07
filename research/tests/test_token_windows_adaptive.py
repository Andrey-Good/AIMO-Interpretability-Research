"""CPU-only synthetic math, exact gate and owned-process boundary checks; no fits."""
import ast
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
import numpy as np
from research import token_windows_adaptive__support as S
from research import token_windows_adaptive_experiment as E
from research.token_windows_adaptive_predictor import Head as NewHead
from research.token_windows_predictor import Head as OldHead
from research.token_windows_candidate_config import complete_config,proposal_config


class Fixture:
    def __enter__(self):
        self.temp=tempfile.TemporaryDirectory(dir=S.CACHE)
        self.root=Path(self.temp.name);self.cache=self.root/'cache';self.study=self.root/'study';self.old=self.root/'old'
        for p in (self.cache,self.study,self.old):p.mkdir()
        for name in ('frozen-hypotheses.json','planned-new-fits.json','initial-readonly-seal.json','cache-sha-index.json','timing-only-source.json','resource-forecast.json'):
            (self.cache/name).write_bytes((S.CACHE/name).read_bytes())
        (self.study/'PLAN_RU.md').write_bytes((S.STUDY/'PLAN_RU.md').read_bytes())
        for name in ('budget.json','budget-anchor-sha256.txt'):(self.old/name).write_bytes((S.INITIAL_CACHE/name).read_bytes())
        self.review=self.cache/'copied-review.json';self.review.write_text('{}',encoding='utf-8')
        self.packet=S.read(S.CACHE/'neutral-pre-review-packet.json')
        (self.cache/'review-seal.json').write_text('{}',encoding='utf-8')
        self.packet['review_seal_sha256']=None
        self.patches=[patch.object(S,'CACHE',self.cache),patch.object(S,'STUDY',self.study),patch.object(S,'INITIAL_CACHE',self.old),
                      patch.object(E,'CACHE',self.cache),patch.object(E,'STUDY',self.study),patch.object(E,'INITIAL_CACHE',self.old)]
        for p in self.patches:p.start()
        self.refresh()
        return self
    def refresh(self):
        S.save(self.cache/'review-seal.json',dict(files=[dict(path=str(self.review),sha256=S.digest(self.review))]))
        self.packet['review_seal_sha256']=S.digest(self.cache/'review-seal.json')
        S.save(self.cache/'CPU-checks.json',dict(source_code_hashes=self.packet['code_hashes'],failures=0,errors=0,fixture_only=True))
        self.packet['cpu_checks_sha256']=S.digest(self.cache/'CPU-checks.json')
        S.save(self.cache/'neutral-pre-review-packet.json',self.packet)
        sha=S.digest(self.cache/'neutral-pre-review-packet.json')
        S.save(self.cache/'independent-pre-review-receipt.json',dict(packet_sha256=sha,verdict='READY_WITH_LIMITS',model='GPT-6.1 Sol',history='fork_none'))
        S.save(self.cache/'root-run-gate.json',dict(approved=True,stage='adaptive',packet_sha256=sha,
            fresh_review_sha256=S.digest(self.cache/'independent-pre-review-receipt.json'),user_remarks_delivered=True,maximum_new_fits=4))
        S.save(self.cache/'root-resource-gate.json',dict(approved=True,packet_sha256=sha,budget_sha256=S.BUDGET_SHA,maximum_new_fits=4))
    def __exit__(self,*args):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()


class SyntheticMathTests(unittest.TestCase):
    def test_default_logits_gradients_and_optimizer_step_exact(self):
        torch.manual_seed(42);old=OldHead(3)
        torch.manual_seed(42);new=NewHead(3)
        torch.manual_seed(1042);arrays=[torch.randn(5,3),torch.randn(2,3),torch.randn(9,3)]
        a=old(arrays);b=new(arrays);self.assertTrue(torch.equal(a,b))
        labels=torch.tensor([0.,1.,1.]);mass=torch.tensor([.2,.3,.5])
        (torch.nn.functional.binary_cross_entropy_with_logits(a,labels,reduction='none')*mass).sum().backward()
        (torch.nn.functional.binary_cross_entropy_with_logits(b,labels,reduction='none')*mass).sum().backward()
        for x,y in zip(old.parameters(),new.parameters()):self.assertTrue(torch.equal(x.grad,y.grad))
        torch.nn.utils.clip_grad_norm_(old.parameters(),1.);torch.nn.utils.clip_grad_norm_(new.parameters(),1.)
        config=complete_config({'name':'output_windows_32','width':32})
        torch.optim.AdamW(old.parameters(),lr=.001,weight_decay=.01).step()
        torch.optim.AdamW(new.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay']).step()
        for x,y in zip(old.parameters(),new.parameters()):self.assertTrue(torch.equal(x,y))
    def test_hidden8_is_actual_architecture_and_config_unique(self):
        config=proposal_config('output_windows_32',{'hidden_size':8});head=NewHead(3,hidden_size=config['hidden_size'])
        self.assertEqual(tuple(head.gru.weight_ih_l0.shape),(24,3));self.assertEqual(tuple(head.gru.weight_hh_l0.shape),(24,8))
        self.assertEqual(tuple(head.linear.weight.shape),(1,8));self.assertNotEqual(config['name'],'output_windows_32')
    def test_training_math_AST_equivalent_at_default_parameters(self):
        old=ast.parse((S.ROOT/'research/token_windows_predictor.py').read_text())
        new=ast.parse((S.ROOT/'research/token_windows_adaptive_predictor.py').read_text())
        oldfit=next(x for x in old.body if isinstance(x,ast.FunctionDef) and x.name=='fit')
        newfit=next(x for x in new.body if isinstance(x,ast.FunctionDef) and x.name=='fit')
        newfit=copy.deepcopy(newfit);newfit.body=newfit.body[next(i for i,x in enumerate(newfit.body) if isinstance(x,ast.Assert)):]
        newfit.body=[x for x in newfit.body if not (isinstance(x,ast.Expr) and isinstance(x.value,ast.Call) and isinstance(x.value.func,ast.Attribute)
            and isinstance(x.value.func.value,ast.Name) and x.value.func.value.id=='receipt' and any(k.arg=='training_contract' for k in x.value.keywords))]
        class Defaults(ast.NodeTransformer):
            def visit_Expr(self,node):
                if (isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute)
                    and isinstance(node.value.func.value,ast.Name) and node.value.func.value.id=='receipt'
                    and any(k.arg=='training_contract' for k in node.value.keywords)):
                    return None
                return self.generic_visit(node)
            def visit_Call(self,node):
                self.generic_visit(node)
                if isinstance(node.func,ast.Name) and node.func.id=='Head':node.args=node.args[:2]
                if isinstance(node.func,ast.Attribute) and node.func.attr=='AdamW':
                    for k in node.keywords:
                        if k.arg=='lr':k.value=ast.Constant(.001)
                        if k.arg=='weight_decay':k.value=ast.Constant(.01)
                return node
        newfit=Defaults().visit(newfit)
        self.assertEqual(ast.dump(oldfit,include_attributes=False),ast.dump(newfit,include_attributes=False))
    def test_strict_strongest_base_improvement(self):
        self.assertFalse(E.choose_winner(.65,.65));self.assertFalse(E.choose_winner(.65,.64995))
        self.assertTrue(E.choose_winner(.65,.6498))


class GuardTests(unittest.TestCase):
    def test_positive_fixture_gate_and_four_fit_forecast(self):
        with Fixture():
            S.require_gate();r=S.require_resource_gate();self.assertTrue(r['admitted']);self.assertEqual(r['forecast']['maximum_new_fits'],4)
    def test_stale_PRE_packet_rejected(self):
        with Fixture() as f:
            r=S.read(f.cache/'independent-pre-review-receipt.json');r['packet_sha256']='0'*64;S.save(f.cache/'independent-pre-review-receipt.json',r)
            with self.assertRaises(RuntimeError):S.require_gate()
    def test_inherited_budget_reanchor_mutation_rejected(self):
        with Fixture() as f:
            p=f.old/'budget.json';p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaises(RuntimeError):S.check_time()
    def test_delayed_current_now_resource_gate_rejected(self):
        with Fixture():
            seconds=S.scope_forecast()['conservative_scientific_seconds']
            with self.assertRaises(RuntimeError):S.require_resource_gate(now=S.END-3600-seconds/2)
    def test_mutated_resource_forecast_rejected(self):
        with Fixture() as f:
            r=S.read(f.cache/'resource-forecast.json');r['forecast']['conservative_scientific_seconds']=0;S.save(f.cache/'resource-forecast.json',r)
            with self.assertRaises(RuntimeError):S.require_resource_gate()
    def test_config_mutation_rejected(self):
        with Fixture() as f:
            p=f.cache/'frozen-hypotheses.json';p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaises(RuntimeError):S.check_time()
    def test_review_bytes_mutation_rejected(self):
        with Fixture() as f:
            f.review.write_text('{"changed":true}',encoding='utf-8')
            with self.assertRaises(RuntimeError):S.check_time()
    def test_actual_source_bytes_mutation_rejected(self):
        with Fixture() as f:
            p=f.root/'source.py';p.write_text('x=1',encoding='utf-8')
            with patch.object(S,'ROOT',f.root),patch.object(S,'CODE',[p]):
                f.packet['code_hashes']=S.code_hashes();f.refresh();S.check_time();p.write_text('x=2',encoding='utf-8')
                with self.assertRaises(RuntimeError):S.check_time()
    def test_no_initial_or_foreign_write(self):
        with Fixture() as f:
            with self.assertRaises(RuntimeError):S.save(f.old/'new-budget.json',{})
    def test_existing_supervisor_replay_rejected_without_child(self):
        with Fixture() as f:
            S.save(f.cache/'supervisor-adaptive.json',{'status':'already_attempted'})
            with self.assertRaises(RuntimeError):E.supervised('adaptive','cpu')
    def test_all_winner_freeze_mutation_rejected(self):
        with Fixture() as f:
            S.save(f.cache/'frozen-winners.json',{'folds':[]})
            (f.cache/'winner-sha256.txt').write_text(S.digest(f.cache/'frozen-winners.json')+'\n',encoding='ascii');S.check_time()
            S.save(f.cache/'frozen-winners.json',{'folds':[{}]})
            with self.assertRaises(RuntimeError):S.check_time()
    def test_winner_freeze_published_only_after_bound_marker(self):
        with Fixture() as f:
            original=Path.replace
            observed=[]
            def checked_replace(path,target):
                if Path(target).name=='frozen-winners.json':
                    self.assertTrue((f.cache/'winner-sha256.txt').exists())
                    self.assertEqual((f.cache/'winner-sha256.txt').read_text().strip(),S.digest(path))
                    S.check_time();observed.append(True)
                return original(path,target)
            with patch.object(Path,'replace',checked_replace):E.freeze_all_winners([])
            self.assertEqual(observed,[True]);S.check_time()
            with self.assertRaises(RuntimeError):E.freeze_all_winners([])
    def test_cleanup_AST_identical_to_accepted_lifecycle(self):
        old=ast.parse((S.ROOT/'research/token_windows_experiment.py').read_text())
        new=ast.parse((S.ROOT/'research/token_windows_adaptive_experiment.py').read_text())
        for name in ('cleanup_owned','record_stop'):
            a=next(x for x in old.body if isinstance(x,ast.FunctionDef) and x.name==name)
            b=next(x for x in new.body if isinstance(x,ast.FunctionDef) and x.name==name)
            self.assertEqual(ast.dump(a,include_attributes=False),ast.dump(b,include_attributes=False))


@unittest.skipUnless(sys.platform=='win32','Native owned JobObject tests require Windows')
class OwnedCPUProcessTests(unittest.TestCase):
    def job(self):
        spec=importlib.util.spec_from_file_location('test_adaptive_job',S.JOB_SOURCE);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module.WindowsTrainingJob()
    def child(self):
        return subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],creationflags=subprocess.CREATE_NO_WINDOW|0x4)
    def test_unassigned_suspended_child_cleanup(self):
        with Fixture() as f:
            job=self.job();child=self.child();receipt={'stage':'adaptive','status':'injected_assign_failure'}
            E.cleanup_owned(job,child,receipt)
            self.assertIsNotNone(child.poll());self.assertTrue(receipt['cleanup_complete']);self.assertTrue(receipt['job_closed'])
    def test_supervisor_legacy_STOP_preserves_bytes_and_ends_owned_child(self):
        with Fixture() as f:
            job=self.job();child=self.child();receipt={'stage':'adaptive','status':'test'}
            try:
                receipt.update(job.assign_and_resume(child))
                payload=b'human STOP untouched\r\n';(f.old/'STOP').write_bytes(payload)
                state=E.wait_owned(child,S.END-3600);self.assertEqual(state['status'],'stop_requested')
            finally:E.cleanup_owned(job,child,receipt)
            self.assertEqual((f.old/'STOP').read_bytes(),payload);self.assertIsNotNone(child.poll());self.assertTrue(receipt['cleanup_complete'])


if __name__=='__main__':unittest.main()
