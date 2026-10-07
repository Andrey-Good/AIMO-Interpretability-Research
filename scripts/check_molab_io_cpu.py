"""Synthetic losslessness, interrupted upload and deletion-order checks; no GPU."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import _molab_io as io


class Result:
    def __init__(self, value):
        self.value = value

    def execute(self):
        return self.value


class MissingFile(Exception):
    resp = SimpleNamespace(status=404)


class Upload:
    def __init__(self, service, body, media):
        self.service, self.body, self.media = service, body, media

    def next_chunk(self, **kwargs):
        if self.service.fail_manifest and self.body['name'].endswith('.manifest.json'):
            raise ValueError('injected manifest failure')
        data = Path(self.media._filename).read_bytes()
        record = dict(self.body, size=str(len(data)), sha256Checksum=hashlib.sha256(data).hexdigest())
        self.service.records[record['id']] = record
        return None, record


class FakeDrive:
    def __init__(self):
        self.records = {}
        self.next_id = 0
        self.fail_manifest = False
        self.limit = 10**9

    def about(self):
        return self

    def files(self):
        return self

    def get(self, fileId=None, **kwargs):
        if fileId is None:
            return Result({'storageQuota': {'limit': str(self.limit), 'usage': '0'}})
        if fileId not in self.records:
            raise MissingFile()
        return Result(self.records[fileId])

    def list(self, q, **kwargs):
        return Result({'files': [r for r in self.records.values()
            if r['appProperties']['aimo_object_key'] in q]})

    def generateIds(self, **kwargs):
        self.next_id += 1
        return Result({'ids': [f'id_{self.next_id}']})

    def create(self, body, media_body, **kwargs):
        return Upload(self, body, media_body)


def expect_error(function, exception):
    try:
        function()
    except exception:
        return
    raise AssertionError(f'Expected {exception.__name__}')


def main():
    import torch
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        for dtype in [torch.bfloat16, torch.float16, torch.float32]:
            tensor = torch.tensor([0.0, -0.0, 1.125, -2.5], dtype=dtype)
            bits, native_dtype = io.native_bits(tensor)
            integer = torch.uint32 if dtype == torch.float32 else torch.uint16
            assert np.array_equal(bits, tensor.view(integer).numpy())
            assert native_dtype == str(dtype).split('.')[1]
        expect_error(lambda: io.native_bits(torch.tensor([float('nan')])), ValueError)
        arrays = {'native': bits, 'ids': np.arange(4, dtype=np.int64)}
        receipt = io.write_shard(directory, 0, arrays, {'test': True})
        shard = directory / receipt['name']
        with np.load(shard, allow_pickle=False) as archive:
            for name, original in arrays.items():
                assert np.array_equal(archive[name], original)
        expect_error(lambda: io.write_shard(directory, 0, arrays, {}), FileExistsError)
        drive = FakeDrive()
        uploader = io.DriveUploader(drive, 'test_folder')
        deadline = time.monotonic() + 60
        first = uploader.upload(shard, case_key='test', deadline=deadline)
        second = uploader.upload(shard, case_key='test', deadline=deadline)
        assert first['remote_id'] == second['remote_id'] and len(drive.records) == 1
        drive.records[first['remote_id']]['sha256Checksum'] = 'bad'
        expect_error(lambda: uploader.upload(shard, case_key='test', deadline=deadline), ValueError)
        assert shard.exists()
        drive.records[first['remote_id']]['sha256Checksum'] = receipt['sha256']
        drive.fail_manifest = True
        expect_error(lambda: uploader.commit_shard(shard, case_key='test', manifest={}, deadline=deadline), ValueError)
        assert shard.exists()
        drive.fail_manifest = False
        # Saved manifest identity must be reused after failed transfer.
        state = json.loads(shard.with_name(shard.name + '.manifest.json.upload-state.json').read_text())
        committed = uploader.commit_shard(shard, case_key='test', manifest={}, deadline=deadline)
        assert not shard.exists() and committed['manifest']['remote_id'] == state['remote_id']
        assert len(drive.records) == 2
        small = directory / 'small.bin'
        small.write_bytes(b'abc')
        drive.limit = 1
        expect_error(lambda: uploader.upload(small, case_key='quota', deadline=deadline), RuntimeError)
        assert small.exists()
        drive.limit = 10**9
        limited = io.DriveUploader(drive, 'test_folder', buffer_limit_bytes=2)
        expect_error(lambda: limited.upload(small, case_key='budget', deadline=deadline), RuntimeError)
    print('PASS native bits, atomic shard, dedupe, corruption refusal, manifest failure preservation, recovery, quota, buffer budget')


if __name__ == '__main__':
    main()
