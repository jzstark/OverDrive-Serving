"""Independent priority graphs with verified cross-graph release events and time budgets."""
import argparse
import ctypes
import gc
import itertools
from pathlib import Path
import statistics
import time

import torch

from crosswindow_overlap import simlingo,minddrive
from experiment_utils import compare,save,sha256
from ordered_overlap import Chain
from protection_probe import Marker

HERE=Path(__file__).resolve().parent
DRIVER=ctypes.CDLL('libcuda.so.1')


def segment(chain,lo,hi,initial=None,gate=None):
    def call(node,mapping,retained):
        def remap(v):
            if torch.is_tensor(v):return mapping.get(id(v),v)
            if isinstance(v,tuple):return tuple(remap(x) for x in v)
            return v
        y=node['fn'](*remap(node['args']));retained.append(y)
        def remember(old,new):
            if torch.is_tensor(old):mapping[id(old)]=new
            elif isinstance(old,tuple):
                for a,b in zip(old,new):remember(a,b)
        remember(node['output'],y);return y
    with torch.cuda.stream(chain.stream):
        for _ in range(3):
            warm=dict(initial or {});retained=[]
            for node in chain.nodes[lo:hi]:call(node,warm,retained)
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph();mapping=dict(initial or {});retained=[]
    markers={k:Marker() for k in ['start','gate','end']}
    with torch.cuda.graph(graph,stream=chain.stream):
        markers['start'].record(chain.stream)
        for i in range(lo,hi+1):
            if i==gate:markers['gate'].record(chain.stream)
            if i<hi:y=call(chain.nodes[i],mapping,retained)
        markers['end'].record(chain.stream)
    with torch.cuda.stream(chain.stream):graph.replay()
    chain.stream.synchronize()
    return dict(graph=graph,markers=markers,mapping=mapping,retained=retained,output=y)


def wait(stream,marker):
    assert DRIVER.cuStreamWaitEvent(ctypes.c_void_p(stream.cuda_stream),marker.event,ctypes.c_uint(0))==0


class Replay:
    def __init__(self,a,b,gate,quota):
        self.sa,self.sb=a.stream,b.stream
        self.root=torch.cuda.Stream();self.gate=gate;self.quota=quota
        self.a=segment(a,0,len(a.nodes),gate=gate)
        self.b=segment(b,0,len(b.nodes))
        self.head=self.tail=None
        if quota and quota<len(b.nodes):
            self.head=segment(b,0,quota)
            self.tail=segment(b,quota,len(b.nodes),initial=self.head['mapping'])
        self.events={k:torch.cuda.Event(enable_timing=True) for k in ['start','end','b_start','b_end']}

    def run(self,mode):
        e=self.events;begin=time.perf_counter();e['start'].record(self.root)
        self.sa.wait_event(e['start']);self.sb.wait_event(e['start'])
        with torch.cuda.stream(self.sa):self.a['graph'].replay()
        if mode!='a_only':
            wait(self.sb,self.a['markers']['gate' if mode=='candidate' and self.quota else 'end'])
            with torch.cuda.stream(self.sb):
                e['b_start'].record(self.sb)
                if mode=='candidate' and self.head is not None:
                    self.head['graph'].replay();wait(self.sb,self.a['markers']['end']);self.tail['graph'].replay()
                    self.output_b=self.tail['output']
                else:self.b['graph'].replay();self.output_b=self.b['output']
                e['b_end'].record(self.sb)
            self.root.wait_event(e['b_end'])
        wait(self.root,self.a['markers']['end']);e['end'].record(self.root)
        submitted=time.perf_counter();e['end'].synchronize()
        r=dict(total_ms=e['start'].elapsed_time(e['end']),submit_ms=1000*(submitted-begin),wall_ms=1000*(time.perf_counter()-begin))
        for k,m in self.a['markers'].items():r['a_'+k+'_ms']=m.elapsed_from(e['start'])
        if mode!='a_only':
            r['b_start_ms']=e['start'].elapsed_time(e['b_start']);r['b_end_ms']=e['start'].elapsed_time(e['b_end'])
            minimum=r['a_gate_ms'] if mode=='candidate' and self.quota else r['a_end_ms']
            assert r['b_start_ms']+.001>=minimum,('stale gate event',mode,r)
        assert 0<=r['a_start_ms']<=r['a_gate_ms']<=r['a_end_ms']<=r['total_ms']+.01,r
        return r

    def check(self,refs):
        results={}
        for mode in ['a_only','serial','candidate']:
            for pack in [self.a,self.b,self.head,self.tail]:
                if pack is not None:pack['output'].fill_(float('nan'))
            self.run(mode);results[mode]={'A':compare(refs[0],self.a['output'])}
            if mode!='a_only':results[mode]['B']=compare(refs[1],self.output_b)
            assert all(v['exact'] and v['finite'] for v in results[mode].values()),results
        return results


def costs(chain,count):
    result=[]
    for i in range(count):
        pack=segment(chain,i,i+1,gate=i);samples=[]
        for _ in range(9):
            start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            with torch.cuda.stream(chain.stream):start.record();pack['graph'].replay();end.record()
            end.synchronize();samples.append(start.elapsed_time(end))
        result.append(statistics.median(samples))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('workload',choices=['simlingo','minddrive'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--repeats',type=int,default=60)
    p.add_argument('--self-test',action='store_true');p.add_argument('--primary',choices=['expert','vision'],default='expert')
    p.add_argument('--gates',nargs='+',type=int);p.add_argument('--priorities',nargs='+',type=int,default=[0,-1])
    p.add_argument('--policies',nargs='+',default=['all','budget50','budget150'])
    p.add_argument('--trace',action='store_true')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    files=['progress_chain.py','crosswindow_overlap.py','ordered_overlap.py','protection_probe.py','experiment_utils.py']
    for n in files:(args.out/n).write_bytes((HERE/n).read_bytes())
    save(args.out/'environment.json',dict(torch=torch.__version__,cuda=torch.version.cuda,
        sources={n:sha256(HERE/n) for n in files},arguments=dict(vars(args),out=str(args.out)),
        scope='independent graphs; B time budget capped by three-unit A successor window; no hard-priority guarantee'))
    torch.set_num_threads(2);torch.manual_seed(0)
    with torch.inference_mode():
        if args.self_test:
            chains=[];refs=[];inputs=[]
            for label,v in [('A',2.),('B',5.)]:
                c=Chain(label,torch.cuda.Stream());x=torch.full((256,256),v,device='cuda');inputs.append(x)
                def work(x):torch.cuda._sleep(2000000);return x*2
                h=c.op(0,'first',work,x);y=c.op(0,'second',work,h)
                chains.append(c);refs.append(y.clone())
            owner=None
        elif args.workload=='simlingo':owner,chains,refs=simlingo(args.out,24)
        else:owner,chains,refs=minddrive(args.out,'action',args.primary)
        a,b=chains;n=len(a.nodes);rows=[];checks={};plans=[]
        gates=args.gates or (list(range(n+1)) if args.self_test or args.workload=='minddrive' else [0,5,13,90,180,270,345,360])
        # Conservative solo graph timings include launch/marker overhead; not pure kernel times.
        ac=costs(a,n);bc=costs(b,min(15,len(b.nodes)))
        save(args.out/'costs.json',dict(a_ms=ac,b_prefix_ms=bc,a_kinds=[v['kind'] for v in a.nodes],b_kinds=[v['kind'] for v in b.nodes]))
        orders=list(itertools.permutations(['a_only','serial','candidate']))
        if args.trace:torch.cuda.cudart().cudaProfilerStart()
        for priority in args.priorities:
            a.stream,b.stream=torch.cuda.Stream(priority=priority),torch.cuda.Stream(priority=0)
            for gate in gates:
                for policy in args.policies:
                    quota=len(b.nodes);budget=None
                    if policy!='all':
                        budget=min(int(policy[6:])/1000,sum(ac[gate:gate+3]));quota=0;used=0.
                        for duration in bc:
                            if used+duration>budget:break
                            quota+=1;used+=duration
                    if args.self_test and policy!='all':quota=1
                    key=str(priority)+'/'+str(gate)+'/'+policy
                    plans.append(dict(key=key,priority=priority,gate=gate,policy=policy,quota=quota,budget_ms=budget))
                    replay=Replay(a,b,gate,quota);checks[key]=replay.check(refs)
                    if args.self_test:
                        for x,v in zip(inputs,[3.,7.]):x.fill_(v)
                        checks[key+'/changed']=replay.check([torch.full_like(inputs[0],12.),torch.full_like(inputs[1],28.)])
                        for x,v in zip(inputs,[2.,5.]):x.fill_(v)
                    if args.trace:
                        for mode in ['serial','candidate']:
                            torch.cuda.nvtx.range_push('PROGRESS/'+key+'/'+mode);replay.run(mode);torch.cuda.nvtx.range_pop()
                    else:
                        for repeat in range(args.repeats):
                            row=dict(key=key,priority=priority,gate=gate,policy=policy,quota=quota,repeat=repeat)
                            for mode in orders[repeat%6]:
                                for _ in range(2):replay.run('serial')
                                row[mode]=replay.run(mode)
                            rows.append(row)
                    save(args.out/'timing.json',rows);save(args.out/'checks.json',checks);save(args.out/'plans.json',plans)
                    print('DONE',key,'quota',quota,flush=True)
                    del replay;gc.collect();torch.cuda.empty_cache()
        if args.trace:torch.cuda.cudart().cudaProfilerStop()
        print('COMPLETE',len(rows),flush=True)


if __name__=='__main__':main()
