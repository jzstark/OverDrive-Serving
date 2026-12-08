"""D115 private ready/reservation RPC; the SDK submit contract is unchanged."""
import json
import socket
import threading

from avh_sdk import clock, ipc
from .prepare import ArrivalPreparer


FORMAT = 'streaming_prepared_v1'


class ReservablePreparer(ArrivalPreparer):
    def __init__(self, build, path, identity):
        super().__init__(build)
        self.identity = identity
        self.ledger = open(path, 'w')
        self.reserved = None
        self.sequence = 0
        self.epoch_ns = self.period_ns = self.count = None
        self.preparing = 0
        self.closed = False

    def event(self, kind, **fields):
        self.ledger.write(json.dumps(dict(type=kind, t_ns=clock.now_ns(), **fields))+'\n')
        self.ledger.flush()

    def start(self, *, epoch_ns, period_ns, count, **unused):
        if self.epoch_ns is not None or period_ns <= 0 or count < 1:
            raise ValueError('invalid or duplicate preparation start')
        self.epoch_ns, self.period_ns, self.count = epoch_ns, period_ns, count
        self.event('start', identity=self.identity, epoch_ns=epoch_ns, period_ns=period_ns, count=count)
        super().start(epoch_ns=epoch_ns, period_ns=period_ns, count=count,
                      policy='latest', stride=1, phase=0)

    def compute(self, index):
        with self.condition:
            if not 0 <= index < self.count or clock.now_ns() < self.epoch_ns+index*self.period_ns:
                raise ValueError('preparing an unreleased input')
            self.preparing += 1
            if self.preparing != 1:
                raise RuntimeError('multiple preparation owners')
            self.event('prepare_begin', frame_id=index, source_ns=self.epoch_ns+index*self.period_ns)
        try:
            return super().compute(index)
        finally:
            with self.condition:
                self.preparing -= 1

    def _publish(self, index, value):
        with self.condition:
            if self.cache is not None:
                self.event('overwritten', frame_id=self.cache[0])
            super()._publish(index, value)
            self.event('ready', frame_id=index, cpu_start_ns=value[1], prepared_ns=value[2])

    def reserve_latest(self, before_ns):
        with self.condition:
            if self.error is not None:
                raise RuntimeError('CPU preparation failed') from self.error
            if self.epoch_ns is None or self.closed or self.reserved is not None:
                raise RuntimeError('invalid reservation state')
            now = clock.now_ns()
            if self.cache is None or now >= before_ns:
                return None
            index, value = self.cache
            self.sequence += 1
            ticket = dict(identity=self.identity, reservation_id=self.sequence, frame_id=index,
                          source_ns=self.epoch_ns+index*self.period_ns,
                          cpu_start_ns=value[1], prepared_ns=value[2], reserved_ns=now)
            self.reserved = (ticket, value)
            self.cache = None
            self.event('reserved', **ticket)
            return dict(ticket)

    def consume(self, index, ticket):
        with self.condition:
            if self.error is not None:
                raise RuntimeError('CPU preparation failed') from self.error
            if self.reserved is None or ticket != self.reserved[0] or index != ticket['frame_id']:
                raise ValueError('reservation/frame identity mismatch')
            _, value = self.reserved
            self.reserved = None
            self.event('consumed', **ticket)
            return value

    def take(self, index):
        raise RuntimeError('reservation input must not use arrival fallback')

    def close(self):
        if self.closed:
            return
        # Base close clears the cache, so retain its identity for the final ledger.
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        with self.condition:
            for kind, item in [('unused_cache', self.cache), ('unused_reservation', self.reserved)]:
                if item is not None:
                    self.event(kind, frame_id=item[0] if kind == 'unused_cache' else item[0]['frame_id'])
            self.event('stop', produced=self.produced, overwritten=self.overwritten,
                       preparing=self.preparing, error=None if self.error is None else repr(self.error))
            self.cache = self.reserved = None
            self.closed = True
            self.ledger.close()


class PreparedServer:
    def __init__(self, preparer, config):
        self.preparer = preparer
        self.identity = config['identity']
        self.endpoint = ipc.Endpoint.connect(config['path'])
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.serve, name='streaming-prepared')
        self.thread.start()

    def serve(self):
        try:
            sequence = 0
            while not self.stop.is_set():
                try:
                    request = self.endpoint.recv(timeout=.1)
                except socket.timeout:
                    continue
                if request is None:
                    break
                sequence += 1
                try:
                    if request.get('format') != FORMAT or request.get('identity') != self.identity or request.get('sequence') != sequence:
                        raise ValueError('prepared channel identity/sequence mismatch')
                    op = request['op']
                    if op == 'start':
                        self.preparer.start(**request['timing'])
                        value = None
                    elif op == 'reserve_latest':
                        if not hasattr(self.preparer, 'reserve_latest'):
                            raise ValueError('reservations disabled for this arrival preparer')
                        value = self.preparer.reserve_latest(request['before_ns'])
                    elif op == 'stop':
                        self.preparer.close()
                        if self.preparer.error is not None:
                            raise RuntimeError('CPU preparation failed') from self.preparer.error
                        value = None
                    else:
                        raise ValueError('unsupported prepared operation')
                    reply = dict(status='ready' if value is not None else 'ok', reservation=value)
                except Exception as exc:
                    self.error = exc
                    reply = dict(status='error', message=repr(exc))
                self.endpoint.send(dict(format=FORMAT, identity=self.identity, sequence=sequence, **reply))
                if self.error is not None or request.get('op') == 'stop':
                    break
        except Exception as exc:
            self.error = exc
        finally:
            self.preparer.close()
            self.endpoint.close()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError('prepared server did not stop')
        if self.error is not None:
            raise RuntimeError('prepared server failed') from self.error


class PreparedClient:
    def __init__(self, endpoint, identity, path):
        self.endpoint, self.identity = endpoint, identity
        self.sequence = 0
        self.ledger = open(path, 'w')

    def call(self, op, **fields):
        self.sequence += 1
        begin = clock.now_ns()
        self.endpoint.send(dict(format=FORMAT, identity=self.identity, sequence=self.sequence, op=op, **fields))
        reply = self.endpoint.recv(timeout=5)
        end = clock.now_ns()
        self.ledger.write(json.dumps(dict(op=op, sequence=self.sequence, start_ns=begin, end_ns=end,
                                         request_fields=fields, reply=reply))+'\n')
        self.ledger.flush()
        if reply is None or reply.get('format') != FORMAT or reply.get('identity') != self.identity or reply.get('sequence') != self.sequence:
            raise RuntimeError('prepared response identity/sequence mismatch')
        if reply.get('status') not in ('ok', 'ready'):
            raise RuntimeError('prepared channel error: '+str(reply))
        return reply['reservation']

    def close(self):
        self.endpoint.close()
        self.ledger.close()
