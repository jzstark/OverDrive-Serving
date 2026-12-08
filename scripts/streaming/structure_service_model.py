"""CPU event models for bounded preparation and causal streaming rules."""
import heapq
from collections import deque
from itertools import count
from minddrive_period_runtime import ImageQueue


def coverage(publications,end_ms,budget_ms,trim_ms=0):
    if end_ms<=trim_ms or budget_ms<0:raise ValueError('invalid observation window')
    points=sorted(publications,key=lambda p:p[1])
    if any(b[0]<a[0] for a,b in zip(points,points[1:])):
        raise ValueError('publication source time must be monotone')
    good=0.
    for i,(source,published) in enumerate(points):
        if published<source:raise ValueError('publication before source')
        until=points[i+1][1] if i+1<len(points) else end_ms
        good+=max(0.,min(end_ms,until,source+budget_ms)-max(trim_ms,published))
    return good/(end_ms-trim_ms)


def phase_stream(period,n,prepare,ingest,generate,cadence,queue_capacity=2):
    """cadence=None is ingestion-first. First frame is a fixed-cadence output."""
    if min(period,prepare,ingest,generate)<0 or period==0 or queue_capacity<1:
        raise ValueError('invalid stage costs')
    events=[];serial=count();ready=deque();blocked=None;cpu=False;gpu=None;next_input=0;rows=[]
    def event(t,priority,kind,i):heapq.heappush(events,(t,priority,next(serial),kind,i))
    def pump(t):
        nonlocal blocked,cpu,gpu,next_input
        if gpu is None and ready:
            i=ready.popleft();gpu=dict(index=i,source_ms=i*period,start_ms=t)
            event(t+ingest,1,'ingested',i)
        if blocked is not None and len(ready)<queue_capacity:
            ready.append(blocked);blocked=None
        if not cpu and blocked is None and next_input<n:
            i=next_input;next_input+=1;cpu=True
            event(max(t,i*period)+prepare,0,'prepared',i)
        # Moving a blocked result into an empty queue may make GPU runnable.
        if gpu is None and ready:pump(t)
    pump(0.)
    while events:
        t,_,_,kind,i=heapq.heappop(events)
        if kind=='prepared':
            cpu=False
            if len(ready)<queue_capacity:ready.append(i)
            else:blocked=i
        elif kind=='ingested':
            generated=not ready if cadence is None else i%cadence==0
            gpu['generated']=generated
            event(t+(generate if generated else 0),2,'finished',i)
        else:
            rows.append(dict(gpu,publish_ms=t));gpu=None
        pump(t)
    assert len(rows)==n
    return rows


def latest_stream(period,n,image,work,state_cost,workers,policy):
    """Use the measured runtime's reservation/latest-ready state machine."""
    if min(period,image,work,state_cost)<0 or not period or workers<1:raise ValueError('invalid costs')
    events=[];serial=count();q=ImageQueue();gpu=False;rows=[];last_state=0.
    def event(t,priority,kind,item):heapq.heappush(events,(t,priority,next(serial),kind,item))
    for i in range(n):
        last_state=max(i*period,last_state)+state_cost
        event(last_state,0,'arrival',dict(id=i,source_ms=i*period))
    with q.cv:
        while events:
            t,_,_,kind,item=heapq.heappop(events)
            if kind=='arrival':q.arrive(item)
            elif kind=='prepared':q.complete(item)
            else:rows.append(dict(item,publish_ms=t));gpu=False
            if not gpu:
                selected=q.take(policy)
                if selected is not None:
                    gpu=True;event(t+work,2,'finished',selected)
            while len(q.working)<workers:
                selected=q.claim()
                if selected is None:break
                event(t+image,1,'prepared',selected)
    return rows
