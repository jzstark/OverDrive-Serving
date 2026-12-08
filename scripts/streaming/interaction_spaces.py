"""Finite implemented tools; shared legality, no measured performance priors."""
from itertools import product


def space(name):
    if name == 'safeauto':
        axes = dict(feature=[0,1], prefix=[0,1], precision=['fp16','nf4','fp4'], scales=[0,1], graph=[0,1])
        stages = dict(feature=['vision'],prefix=['prefill'],precision=['prefill','decode'],scales=['decode'],graph=['decode'])
    elif name == 'impromptu':
        axes = dict(precision=['bf16','fp8'],template=[0,1],spec=[0,4,16],window=['2_4','4_8'])
        stages = dict(precision=['prefill','decode'],template=['prefill','decode'],spec=['decode'],window=['decode'])
    elif name == 'minddrive':
        axes = dict(token=[0,1],camera=[0,3,6],half=[0,1],compile=[0,1])
        stages = dict(token=['cpu'],camera=['cpu'],half=['vision'],compile=['vision'])
    else:raise ValueError(name)
    rows=[];rejected=[]
    for values in product(*axes.values()):
        options=dict(zip(axes,values));reason=None
        if name=='safeauto' and options['scales'] and options['precision']=='fp16':reason='scale precompute requires quantized weights'
        if name=='impromptu' and not options['spec'] and options['window']!='2_4':reason='window has no effect with speculation disabled'
        row=dict(key='_'.join(str(v) for v in values),values=list(values),options=options)
        if reason:rejected.append(dict(**row,reason=reason))
        else:rows.append(row)
    return dict(workload=name,axes=axes,stages=stages,raw_count=len(rows)+len(rejected),
                reference=rows[0]['key'],candidates=rows,rejected=rejected)


def validate(name, options):
    for row in space(name)['candidates']:
        if row['options']==options:return row
    raise ValueError('unsupported or inapplicable complete tool combination')
