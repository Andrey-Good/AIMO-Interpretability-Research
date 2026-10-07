"""Stdlib checks for explicit per-sandbox lifecycle bounds."""
from pathlib import Path
import ast,time
source=Path(__file__).resolve().parents[1]/'research/_molab_runner.py'
tree=ast.parse(source.read_text()); ns={'time':time}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='bounded_session_deadline'],type_ignores=[]),str(source),'exec'),ns)
b=ns['bounded_session_deadline']; policy='per_sandbox_12h'
assert b(50000,policy,43200,now=100)==43200
assert b(400,policy,43200,now=100)==400
assert b(90000,policy,86400,now=50000)==86400
for args in [(100,policy,43200),(50000,'global',43200)]:
    try: b(*args,now=100)
    except ValueError: pass
    else: raise AssertionError('Invalid lifecycle bound accepted')
print('Per-sandbox bounds, caller restriction, successive-session policy and fail-closed checks passed')
