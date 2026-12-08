"""Private experiment helpers. Does not extend the SDK or D115 protocol."""
import ast
import copy
import hashlib
from pathlib import Path
import threading


AGENT_SHA = 'c8ae8ddee71fbb1367ab466765d7c1b6ffcf316bd981c7926a739620ee19d1c3'
FIELDS = ('results', 'tick_data', 'command', 'command_near_xy', 'local_command_xy')


def split_agent(module):
    """Extract audited source sections, preserving their original arithmetic.

    This is a version-specific adapter, not an automatic program analyser.
    JPEG and shape-only stacking belong to the image worker. The finish
    section receives a separate agent/PID instance.
    """
    source = Path(module.__file__).read_bytes()
    assert hashlib.sha256(source).hexdigest() == AGENT_SHA
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MinddriveAgent')
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    tick = copy.deepcopy(methods['tick'])
    tick.name = 'state_tick'
    loop = next(n for n in tick.body if isinstance(n, ast.For))
    assert len(loop.body) == 4
    assert loop.body[1].value.func.attr == 'imencode' and loop.body[2].value.func.attr == 'imdecode'
    loop.body = [loop.body[0], loop.body[3]]
    original = methods['run_step']
    boundary = [i for i,n in enumerate(original.body)
                if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
                and isinstance(n.value.func,ast.Attribute) and n.value.func.attr == 'inference_only_pipeline']
    assert len(boundary) == 1
    index = boundary[0]
    shape_index = index-4
    assert original.body[shape_index].targets[0].id == 'stacked_imgs'
    shapes = ast.parse('def image_shapes(results):\n    pass').body[0]
    shapes.body = copy.deepcopy(original.body[shape_index:index]) + ast.parse('return results').body
    head = copy.deepcopy(original)
    head.name, head.decorator_list = 'state_prepare', []
    head.body = copy.deepcopy(original.body[:shape_index])
    head.body += ast.parse('return dict(' + ', '.join(k+'='+k for k in FIELDS) + ', step=self.step)').body
    tail = ast.parse('def model_finish(self, payload):\n    pass').body[0]
    tail.body = ast.parse('\n'.join(k+" = payload['"+k+"']" for k in FIELDS)
                          + "\nself.step = payload['step']").body
    tail.body += copy.deepcopy(original.body[index+1:])
    namespace = dict(vars(module))
    code = ast.fix_missing_locations(ast.Module(body=[tick, head, shapes, tail], type_ignores=[]))
    exec(compile(code, '<audited-minddrive-split>', 'exec'), namespace)
    return (namespace['state_tick'], namespace['state_prepare'],
            namespace['image_shapes'], namespace['model_finish'])


class ImageQueue:
    """One latest pending input, N working inputs, one latest completed output.

    Arrival selection may additionally pin one request until consumption.
    Late completions cannot overwrite a newer completed frame. All functions
    are called under cv, so selection and reservation are atomic.
    """
    def __init__(self):
        self.cv = threading.Condition()
        self.latest = self.pending = self.ready = self.reserved = self.resolved = None
        self.working = set()
        self.last = -1
        self.wanted = None
        self.closed = False
        self.error = None

    def arrive(self, item):
        assert self.latest is None or item['id'] > self.latest['id']
        self.latest = self.pending = item
        if item['id'] == self.wanted:
            self.reserved = item
        self.cv.notify_all()

    def claim(self):
        item = None
        if self.reserved is not None and self.resolved is None and self.reserved['id'] not in self.working:
            item = self.reserved
        elif self.pending is not None:
            item = self.pending
        if item is not None:
            if self.pending is not None and self.pending['id'] == item['id']:
                self.pending = None
            assert item['id'] not in self.working
            self.working.add(item['id'])
        return item

    def complete(self, item):
        self.working.remove(item['id'])
        if self.reserved is not None and item['id'] == self.reserved['id']:
            self.resolved = item
        if item['id'] > self.last and (self.ready is None or item['id'] > self.ready['id']):
            self.ready = item
        self.cv.notify_all()

    def take(self, policy, arrived_id=None):
        if policy == 'arrival' and self.wanted is None:
            target = arrived_id if arrived_id is not None else (self.latest['id'] if self.latest else -1)
            if target <= self.last: return None
            self.wanted = target
            if self.latest is not None and self.latest['id'] == target:
                self.reserved = self.latest
            if self.ready is not None and self.ready['id'] == target:
                self.resolved = self.ready
            self.cv.notify_all()
        value = self.resolved if policy == 'arrival' else self.ready
        if value is None or value['id'] <= self.last:
            return None
        self.last = value['id']
        if self.ready is not None and self.ready['id'] <= self.last:
            self.ready = None
        self.reserved = self.resolved = None
        self.wanted = None
        return value
