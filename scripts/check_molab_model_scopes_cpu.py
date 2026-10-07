"""CPU-only subset validation, identity conservation and scoped terminal resume."""
import contextlib
import copy
import io
import json
from pathlib import Path
import runpy
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
with contextlib.redirect_stdout(io.StringIO()):
    fixture = runpy.run_path(str(ROOT / 'scripts/check_molab_terminal_cpu.py'))
ns = fixture['ns']
base = fixture['cfg']
specs = base['models']
scopes = [[specs[0]], specs[1:], *[[s] for s in specs], specs]
for models in scopes:
    ns['validate_config']({**base, 'models': models})
rejects = [[], [specs[0], specs[0]], specs + [specs[0]],
           [{'model_id': 'Qwen/Qwen3.5-4B', 'revision': fixture['pins']['Qwen/Qwen3.5-4B']}],
           [{**specs[0], 'revision': 'unapproved'}],
           [{'model_id': 'unapproved/model', 'revision': specs[0]['revision']}]]
for models in rejects:
    try:
        ns['validate_config']({**base, 'models': models})
    except ValueError:
        pass
    else:
        raise AssertionError('Unapproved model scope accepted')

# Actual private originals stay local: print only aggregate counts, never text/IDs.
actual = json.loads((ROOT / '.runtime/molab/session_config.json').read_text())
ns['validate_config'](actual)
sources = fixture['sources']
tok = fixture['tok']
def identities(config):
    out = {}
    for spec, original, ordinal in ns['queue'](config, 'main'):
        case, settings, identity = ns['_prepared_case'](
            config, spec, original, ordinal, 'main', sources, tok,
            {'tokenizer': tok._molab_native})
        out[(spec['model_id'], ordinal)] = (case, fixture['asdict'](settings), identity)
    return out
full = identities(actual)
for partition in ([actual['models'][:1], actual['models'][1:]],
                  [[s] for s in actual['models']]):
    union = {}
    for models in partition:
        scoped = {**actual, 'models': models}
        ns['validate_config'](scoped)
        part = identities(scoped)
        assert not union.keys() & part.keys()
        union.update(part)
    assert union == full and len(union) == 627

# Publish real-production fake-Drive finals/markers for original 0 and 1 of
# each approved model, then resume under singleton, pair and full scopes.
drives = []
for spec in specs:
    drive = fixture['Drive']()
    config = {**base, 'models': [spec]}
    with tempfile.TemporaryDirectory() as tmp:
        result = ns['run_session'](
            config, None, 'fake', Path(tmp), 'main', time.monotonic() + 10000,
            loader=fixture['fake_load'], collect=fixture['collect_fake'],
            tokenizer_loader=lambda *_: tok, protocol_loader=fixture['protocol_loader'],
            uploader_factory=lambda *_: drive)
    assert result['uploaded_cases'] == 2 and result['technical_main_cases'] == 2
    drives.append(drive)
class AggregateDrive:
    def __init__(self):
        self.service = self
        self.active = None
    def _lookup(self, key):
        matches = []
        for drive in drives:
            found = drive._lookup(key)
            if found:
                assert self.active is None or not matches
                self.active = drive
                matches.extend(found)
        return matches
    @property
    def data(self):
        return self.active.data
    def files(self):
        return self.active.files()
for models in scopes:
    config = {**base, 'models': models}
    with tempfile.TemporaryDirectory() as tmp:
        result = ns['run_session'](
            config, None, 'fake', Path(tmp), 'main', time.monotonic() + 10000,
            loader=fixture['no_model'], tokenizer_loader=lambda *_: tok,
            protocol_loader=fixture['protocol_loader'],
            uploader_factory=lambda *_: AggregateDrive())
    expected = 2 * len(models)
    assert result['phase'] == 'main_queue_finished'
    assert result['skipped_verified_main_terminal'] == expected
    assert result['technical_main_cases'] == expected
    assert result['verified_main_terminal_counts']['EOS'] == expected
print(json.dumps({'approved_scope_checks': len(scopes), 'rejected_scopes': len(rejects),
                  'actual_original_model_identities_compared': 627,
                  'disjoint_partition_checks': 2, 'coverage_union': 627,
                  'scoped_resume_checks': len(scopes), 'models': 3,
                  'originals_per_model_markers': 2,
                  'real_generation': False, 'weights_loaded': False}))
