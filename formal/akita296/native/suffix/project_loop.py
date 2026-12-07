"""Project all normal paths through function 488's loop; keep both arms of every guard."""
import hashlib
import json
import lzma
from pathlib import Path
import sys

def kind(s):
    value = s['kind']
    return next(iter(value.items())) if isinstance(value, dict) else (value, None)

def call_id(c):
    return c['call']['func']['Regular']['kind']['Fun']

def compile_block(b, after, more):
    p = after
    for s in reversed(b['statements']):
        tag, x = kind(s)
        if tag in ('StorageLive','StorageDead','Drop'):
            continue
        if tag=='Assign':
            dest, rhs = x
            if dest['kind'] == {'Local':0}:
                a, _ = rhs['Aggregate']
                t,v,_ = a['Adt']
                assert (t['id'],v)==(12,1)
                p = f'(.write .early {p})'
        elif tag=='Call':
            f = call_id(x)
            if x['dest']['kind'] == {'Local':0}:
                assert f in (443,620)
                p = f'(.write {".terminal" if f==620 else ".early"} {p})'
            if f in (620,615,622):
                event={620:'terminal',615:'fold',622:'prepare'}[f]
                p=f'(.emit .{event} {p})'
            else:
                assert f in (580,617,607,609,442,443,480,621)
        elif tag=='Switch':
            arms = [compile_block(a,p,more) for a in x['branches']]
            assert len(arms)==2
            if s['id']==742458:
                assert x['data']['scrutinee']['Discriminant']['kind']=={'Local':14}
                assert [(t['Value'][1][0]['Discriminant'][1],i) for t,i in x['data']['branches']] == [(0,0),(1,1)]
                p = arms[int(more)]
            else:
                p=f'(.either {arms[0]} {arms[1]})'
        elif tag=='Continue':
            assert x==0
            p='.again'
        elif tag=='Break':
            assert x==0
            p='.ret'
        elif tag=='Return':
            p='.ret'
        else:
            raise ValueError(tag)
    return p

raw=lzma.decompress(Path(sys.argv[1]).read_bytes())
assert hashlib.sha256(raw).hexdigest()=='a3d17dbe53cc963589746e4ecd5b69de52f2a3556c034449c925395ad79e3346'
ss=json.loads(raw)['body']['Structured']['body']['statements']
ls=[(i,x) for i,s in enumerate(ss) for k,x in [kind(s)] if k=='Loop']
(i,loop), = ls
nontmp=lambda ss:[kind(s) for s in ss if kind(s)[0] not in ('StorageLive','StorageDead','Drop','Assign')]
assert [k for k,_ in nontmp(ss[:i])]==['Call']*4
assert [call_id(c) for _,c in nontmp(ss[:i])]==[480,454,262,572]
assert nontmp(ss[i+1:])==[('Return',None)]
first=nontmp(loop['statements'])[0]
assert first[0]=='Call' and call_id(first[1])==580 and first[1]['dest']['kind']=={'Local':14}
programs=[compile_block(loop,'.fall',more) for more in (False,True)]
Path(sys.argv[2]).write_text('import Fresh24SuffixLoop\n\nnamespace ProtogaLattice.Akita.Fresh24.NativeSuffix.LoopDispatch\n\n'+'\n\n'.join(f'def {name} : Program :=\n  {p}' for name,p in zip(('exhausted','hasStep'),programs))+'\n\nend ProtogaLattice.Akita.Fresh24.NativeSuffix.LoopDispatch\n')
