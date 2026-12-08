"""Same arrival/prepare boundary, with optional bounded producer overlap."""
import queue
import threading
import time
from contextlib import nullcontext


def prepared_inputs(indices, period_ns, origin_ns, prepare, pipeline, preparations,
                    context=nullcontext):
    stop=threading.Event()
    def items():
        with context():
            for j,i in enumerate(indices):
                delay=(origin_ns+j*period_ns-time.monotonic_ns())/1e9
                if delay>0 and stop.wait(delay):return
                if stop.is_set():return
                begin=time.monotonic_ns();data=prepare(i);end=time.monotonic_ns()
                row=dict(index=i,source_ns=j*period_ns,prepare_start_ns=begin-origin_ns,
                    prepare_end_ns=end-origin_ns,prepare_ns=end-begin)
                preparations.append(row)
                yield data,row
    if not pipeline:
        for data,row in items():yield data,row,False
        return
    q=queue.Queue(maxsize=2);finished=threading.Event();errors=[]
    def produce():
        try:
            for item in items():
                while not stop.is_set():
                    try:q.put(item,timeout=.01);break
                    except queue.Full:pass
        except BaseException as error:errors.append(error)
        finally:finished.set()
    thread=threading.Thread(target=produce,daemon=True);thread.start()
    try:
        while not finished.is_set() or not q.empty():
            try:data,row=q.get(timeout=.05)
            except queue.Empty:continue
            # Callable checks current readiness AFTER ingest, matching existing policy.
            yield data,row,lambda:not q.empty()
        if errors:raise errors[0]
    finally:
        stop.set();thread.join(timeout=2)
        assert not thread.is_alive(),'preparation thread did not stop'
