"""Runner contract tests with fake model/collector/Drive; no GPU or model downloads."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import tempfile
import time
import os
import signal
import subprocess
import ast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if '--process-only' in sys.argv or '--watchdog-test' in sys.argv:
    # The Linux lifecycle checks need only stdlib. Load the production helper
    # bodies verbatim so they can also run in a bare CPU environment without numpy.
    source = Path(__file__).resolve().parents[1] / 'research/_molab_runner.py'
    tree = ast.parse(source.read_text())
    names = {'stage_deadline', 'process_info', 'process_alive', 'reap_owned',
             'signal_identified', 'launch_readiness', '_watchdog'}
    namespace = {'Path': Path, 'os': os, 'time': time, 'signal': signal, 'json': json}
    import uuid
    namespace['uuid'] = uuid
    def atomic_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + '.partial')
        temp.write_text(json.dumps(value))
        os.replace(temp, path)
    namespace['atomic_json'] = atomic_json
    exec(compile(ast.Module(body=[node for node in tree.body if
        isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[]), str(source), 'exec'), namespace)
    runner = SimpleNamespace(**namespace)
else:
    import numpy as np
    from research import _molab_runner as runner


class FakeUploader:
    instances = []
    fail_commit = False

    def __init__(self, service, folder, limit):
        self.records = []
        self.__class__.instances.append(self)

    def upload(self, path, *, case_key, deadline):
        assert time.monotonic() < deadline
        data = path.read_bytes()
        receipt = {'name': path.name, 'remote_id': str(len(self.records)), 'size': len(data),
            'sha256': hashlib.sha256(data).hexdigest(),
            'remote_checksum': hashlib.sha256(data).hexdigest(), 'status': 'remote_verified'}
        self.records.append((case_key, path.name, data, receipt))
        runner.atomic_json(path.with_name(path.name + '.remote-receipt.json'), receipt)
        runner.atomic_json(path.with_name(path.name + '.upload-state.json'), {'fake': 'pending'})
        return receipt

    def commit_shard(self, path, *, case_key, manifest, deadline):
        shard = self.upload(path, case_key=case_key, deadline=deadline)
        if self.fail_commit:
            raise RuntimeError('Injected quota/backpressure')
        manifest_path = path.with_name(path.name + '.manifest.json')
        runner.atomic_json(manifest_path, {**manifest, 'shard': shard})
        covering = self.upload(manifest_path, case_key=case_key, deadline=deadline)
        commit = {'status': 'committed', 'shard': shard, 'manifest': covering}
        runner.atomic_json(path.with_name(path.name + '.commit.json'), commit)
        path.unlink()
        return commit


def config():
    cases = []
    for index in range(3):
        text = f'Original problem {index}'
        cases.append({'task_id': str(index), 'family_id': str(index), 'split_group_id': str(index),
            'original_text': text, 'original_text_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'source_provenance': [{'source_id': 'fake', 'split': 'train'}],
            'published_label_records': [{'is_robust': True}], 'label_protocol_status': 'unverified'})
    return {'models': [{'model_id': model, 'revision': rev, 'architecture': 'Fake'}
                       for model, rev in runner.COLLECTION_MODELS.items()], 'cases': cases,
        'pilot_task_ids': ['0', '1'], 'variants_enabled': False, 'buffer_limit_bytes': runner.BUFFER_LIMIT,
        'attention_backend': 'eager', 'temperature': 1., 'top_k': 40, 'top_p': .95,
        'pilot_max_new_tokens': 256, 'main_max_new_tokens': 100_000, 'chunk_tokens': 64,
        'stop_reserve_seconds': 900}


def exercise(root, cfg, statuses=None, skip=None, estimator=lambda *_: 1000, metadata_override=None):
    loaded, calls, live = [], [], []
    attempts = []
    statuses = iter(statuses or ['MAX_GENERATION_CAP'] * 8)

    def load(spec, cache):
        assert not live, 'Two models loaded concurrently'
        assert not str(cache).startswith(str(root / 'buffer'))
        live.append(spec['model_id'])
        loaded.append(spec['model_id'])
        return SimpleNamespace(), SimpleNamespace(chat_template='{{ messages }}')

    def unload(*_):
        live.clear()

    def collect(model, tokenizer, case, settings, sink, **kwargs):
        calls.append((case['model_id'], case['task_id']))
        attempts.append(kwargs['attempt_id'])
        assert settings.max_new_tokens == 256 and settings.verify_reconstruction is True
        assert case['label_protocol_status'] == 'UNVERIFIED'
        assert case['published_label_records'] == cfg['cases'][int(case['task_id'])]['published_label_records']
        assert case['model_revision'] == runner.PINNED_MODELS[case['model_id']]
        assert kwargs['deadline_monotonic'] < time.monotonic() + 7300
        for index in range(2):
            sink({'token_ids': np.arange(64, dtype=np.int64),
                  'positions': np.arange(index * 64, (index + 1) * 64, dtype=np.int64)},
                 {'chunk_index': index, 'token_count': 64,
                  'global_start_position': index * 64, 'global_end_position': (index + 1) * 64 - 1})
            assert not list(root.rglob('*.npz')), 'Sink returned before durable commit/deletion'
            assert not list(root.rglob('chunk-*')), 'Per-chunk journals grow without bound'
            ledger = next(root.rglob(f"{kwargs['attempt_id']}/case-commits.jsonl"))
            assert len(ledger.read_text().splitlines()) == index + 1
        status = next(statuses)
        return SimpleNamespace(status=status, metadata={'attempt_complete': True,
            'tokens_written': 128, 'chunks_written': 2, 'tokens_consumed_and_captured': 128,
            'prompt_token_count': 64, 'generated_tokens_sampled': 64,
            'unconsumed_pending_token_id': None, **(metadata_override or {})})

    result = runner.run_session(cfg, None, 'private', root, 'pilot', time.monotonic() + 10_000,
        loader=load, collect=collect, uploader_factory=FakeUploader,
        eos_checker=skip or (lambda *_: False), unload=unload, memory_estimator=estimator)
    assert not live
    return result, calls, attempts


def check_process_lifecycle():
    assert runner.stage_deadline('pilot', 100_000, 1000) == 6200
    assert runner.stage_deadline('pilot', 6000, 1000) == 6000
    assert runner.stage_deadline('main', 100_000, 1000) == 100_000
    if not Path('/proc/self/stat').exists():
        print('SKIP: real Linux process checks; run --process-only on Linux')
        return
    script = str(Path(__file__).resolve())
    def worker(seconds):
        child = subprocess.Popen([sys.executable, '-c', f'import time; time.sleep({seconds})'],
                                 start_new_session=True)
        info = runner.process_info(child.pid)
        assert info and info['start_ticks'] > 0
        return child, info['start_ticks']

    def watch(root, child, ticks, launch_id, deadline):
        return subprocess.Popen([sys.executable, script, '--watchdog-test', str(root), str(child.pid),
                                 str(ticks), launch_id, str(deadline)], start_new_session=True)

    children = []
    try:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child, ticks = worker(.4)
            children.append(child)
            runner.atomic_json(root / 'launch-state.json', {'pid': child.pid,
                'worker_start_ticks': ticks, 'launch_id': 'pilot'})
            watcher = watch(root, child, ticks, 'pilot', time.monotonic() + 1800)
            children.append(watcher)
            until = time.monotonic() + 5
            while runner.process_info(child.pid)['state'] != 'Z' and time.monotonic() < until:
                time.sleep(.02)
            assert runner.process_info(child.pid)['state'] == 'Z', 'Child should remain unreaped for this check'
            assert not runner.process_alive(child.pid, ticks), 'Zombie is not a live worker'
            watcher.wait(timeout=4)
            watch_info = runner.process_info(watcher.pid)
            runner.launch_readiness(root)
            try:
                os.waitpid(child.pid, os.WNOHANG)
            except ChildProcessError:
                pass
            else:
                raise AssertionError('Readiness did not reap its prior notebook child')
            child.wait(timeout=1)
            runner.atomic_json(root / 'status.json', {'phase': 'main_started'})
            assert not (root / 'STOP').exists()
            assert json.loads((root / 'status.json').read_text())['phase'] == 'main_started'
            assert not list(root.glob('watchdog-failure-*'))

            live, ticks = worker(30)
            children.append(live)
            runner.atomic_json(root / 'launch-state.json', {'pid': live.pid,
                'worker_start_ticks': ticks, 'launch_id': 'main'})
            try:
                runner.launch_readiness(root)
            except RuntimeError:
                pass
            else:
                raise AssertionError('Readiness replaced a live worker')
            assert not runner.signal_identified(live.pid, ticks + 1, signal.SIGKILL)
            assert live.poll() is None, 'Mismatched start ticks signalled an unrelated process'
            reused = watch(root, live, ticks + 1, 'main', time.monotonic() - 1)
            children.append(reused)
            reused.wait(timeout=4)
            stale = watch(root, live, ticks, 'old-pilot', time.monotonic() - 1)
            children.append(stale)
            stale.wait(timeout=4)
            assert live.poll() is None
            assert not (root / 'STOP').exists()
            assert json.loads((root / 'status.json').read_text())['phase'] == 'main_started'

            # The real watcher stops/kills exactly the identified live worker at expiry.
            hard = watch(root, live, ticks, 'main', time.monotonic() + .2)
            children.append(hard)
            hard.wait(timeout=4)
            live.wait(timeout=4)
            assert (root / 'STOP').exists()
            assert json.loads((root / 'status.json').read_text())['phase'] == 'hard_session_timeout'

            finished, old_ticks = worker(.1)
            children.append(finished)
            legacy = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)',
                'research._molab_runner', '--watchdog', '--pid', str(finished.pid), '--root', str(root)])
            children.append(legacy)
            runner.atomic_json(root / 'launch-state.json', {'pid': finished.pid,
                'watchdog_pid': legacy.pid, 'stage': 'pilot'})
            time.sleep(.2)
            runner.launch_readiness(root)
            assert not runner.process_info(finished.pid) and not runner.process_info(legacy.pid)
            finished.wait(timeout=1)
            legacy.wait(timeout=1)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=4)
    print('PASS: real Linux zombie/watchdog exit, owned-child reaping, live-worker guard, '
          'PID identity/reuse protection, stale-stage isolation, hard kill, legacy watcher retirement, '
          'pilot 2h hard deadline and 15min reserve')


def check_remote_eos(uploader):
    """Exercise the real EOS verifier with remote content/checksum stubs."""
    records = {receipt['remote_id']: (data, receipt) for _, _, data, receipt in uploader.records}
    pointer_key, _, pointer_data, pointer_receipt = next(
        record for record in uploader.records if record[1] == 'eos-complete.json')
    pointer = json.loads(pointer_data)
    expected_object = hashlib.sha256(f'{pointer_key}/eos-complete.json'.encode()).hexdigest()

    class Remote:
        def files(self):
            return self

        def get(self, fileId, **_):
            _, receipt = records[fileId]
            remote = {'id': fileId, 'size': receipt['size'], 'sha256Checksum': receipt['sha256']}
            return SimpleNamespace(execute=lambda: remote)

    remote = Remote()
    actual = SimpleNamespace(service=remote, _lookup=lambda key: [
        {'id': pointer_receipt['remote_id'], 'sha256Checksum': pointer_receipt['sha256']}]
        if key == expected_object else [])
    old_reader = runner._remote_bytes
    runner._remote_bytes = lambda service, file_id, deadline: records[file_id][0]
    try:
        deadline = time.monotonic() + 60
        assert runner.verified_eos(actual, pointer_key, deadline)
        assert not runner.verified_eos(actual, 'different-identity', deadline)
        invalidated_key = hashlib.sha256(f'{pointer_key}/invalidated.json'.encode()).hexdigest()
        invalidated = SimpleNamespace(service=remote,
            _lookup=lambda key: [{'id': 'private-invalidation'}] if key == invalidated_key else actual._lookup(key))
        assert not runner.verified_eos(invalidated, pointer_key, deadline)
        final = json.loads(records[pointer['final_receipt']['remote_id']][0])
        first_shard_id = final['commits'][0]['shard']['remote_id']
        data, receipt = records[first_shard_id]
        records[first_shard_id] = (data, {**receipt, 'sha256': 'bad'})
        try:
            runner.verified_eos(actual, pointer_key, deadline)
        except ValueError:
            pass
        else:
            raise AssertionError('Skip accepted a corrupted remote shard')
    finally:
        runner._remote_bytes = old_reader


def main():
    cfg = config()
    runner.validate_config(cfg)
    q = runner.queue(cfg, 'main')
    assert [c['task_id'] for _, c, _ in q[:3]] == ['0'] * 3
    assert [m['model_id'] for m, _, _ in q[:3]] == list(runner.COLLECTION_MODELS)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        result, calls, attempts = exercise(root / 'normal', cfg)
        assert len(calls) == 6 and len(set(attempts)) == 6
        assert result['phase'] == 'pilot_finished_requires_review'
        assert result['collected_cases'] == result['uploaded_cases'] == 6 and result['eos_cases'] == 0
        assert result['started_generation'] and len(result['history']) > 12
        assert all(row['buffer_bytes'] < runner.BUFFER_LIMIT for row in result['history'])
        actual_bytes = runner.buffer_bytes(root / 'normal/buffer')
        assert result['history'][-1]['buffer_bytes'] == actual_bytes
        # A large number of updates must never rediscover old case directories.
        old_scan = Path.rglob
        scans = []
        def counted_scan(path, pattern):
            if path == root / 'linear/buffer':
                scans.append(path)
            return old_scan(path, pattern)
        Path.rglob = counted_scan
        try:
            linear, _, _ = exercise(root / 'linear', cfg)
            assert len(scans) == 1
            assert linear['history'][-1]['buffer_bytes'] == runner.buffer_bytes(root / 'linear/buffer')
        finally:
            Path.rglob = old_scan
        finals = [json.loads(data) for _, name, data, _ in FakeUploader.instances[-1].records
                  if name == 'case-final.json']
        assert all(f['capped_diagnostic'] and not f['main_eligible_completion'] for f in finals)
        _, _, new_attempts = exercise(root / 'normal', cfg)
        assert not set(attempts) & set(new_attempts), 'Restart must use new attempts'
        result, calls, _ = exercise(root / 'skip', cfg, skip=lambda *_: True)
        assert not calls and result['skipped_verified_eos'] == 6
        result, _, _ = exercise(root / 'eos', cfg, statuses=['EOS'] * 6)
        assert result['eos_cases'] == 6
        check_remote_eos(FakeUploader.instances[-1])
        for bad_metadata in ({'chunks_written': 3}, {'tokens_written': 129},
                             {'tokens_consumed_and_captured': 127}, {'generated_tokens_sampled': 65}):
            try:
                exercise(root / ('bad-eos-' + next(iter(bad_metadata))), cfg,
                    statuses=['EOS'] * 6, metadata_override=bad_metadata)
            except ValueError:
                assert not any(name == 'eos-complete.json'
                    for _, name, _, _ in FakeUploader.instances[-1].records)
            else:
                raise AssertionError('Inconsistent EOS coverage was recorded complete')
        result, calls, _ = exercise(root / 'failure', cfg, statuses=['OOM'])
        assert len(calls) == 1 and result['phase'] == 'stopped_case_failure'
        FakeUploader.fail_commit = True
        try:
            exercise(root / 'uploadfailure', cfg)
        except RuntimeError:
            assert list((root / 'uploadfailure').rglob('*.npz')), 'Uncommitted shard must survive'
            assert list((root / 'uploadfailure').rglob('chunk-*.npz.remote-receipt.json'))
            assert list((root / 'uploadfailure').rglob('chunk-*.npz.upload-state.json'))
            status = json.loads((root / 'uploadfailure/status.json').read_text())
            assert status['phase'] == 'stopped_session_failure'
        else:
            raise AssertionError('Upload failure did not stop the queue')
        FakeUploader.fail_commit = False
        try:
            exercise(root / 'budget', cfg, estimator=lambda *_: runner.BUFFER_LIMIT + 1)
        except RuntimeError:
            assert not list((root / 'budget').rglob('*.npz'))
        else:
            raise AssertionError('Memory guard failed')
        result = runner.run_session(cfg, None, 'private', root / 'expired', 'pilot',
            time.monotonic() + 899, uploader_factory=FakeUploader,
            loader=lambda *_: (_ for _ in ()).throw(AssertionError('Loaded after soft deadline')))
        assert not result['started_generation']
    print('PASS: balanced queue, pilot settings, durable sink, new attempts, EOS-only skip gate, '
          'complete EOS coverage, bounded chunk journals, incremental exact bytes/one inventory, '
          'caps diagnostic, OOM/upload stop retaining bytes/journals, 2 GiB guard, expired budget')
    check_process_lifecycle()


if __name__ == '__main__':
    if '--watchdog-test' in sys.argv:
        offset = sys.argv.index('--watchdog-test')
        root, pid, ticks, launch_id, deadline = sys.argv[offset + 1:]
        runner._watchdog(SimpleNamespace(root=root, pid=int(pid), start_ticks=int(ticks),
                                        launch_id=launch_id, deadline=float(deadline)))
    elif '--process-only' in sys.argv:
        check_process_lifecycle()
    else:
        main()
