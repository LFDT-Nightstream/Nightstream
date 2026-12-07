"""Extract normal-continuation moves after verify_fold returns in verify_suffix."""
import hashlib
import json
import lzma
from pathlib import Path
import sys

PIN = '775b5c6803c9415bf8a5fde19f12273dba7722a0479d0dfbf34c2fb96ae6c9d1'


def blocks(node):
    yield node
    for statement in node['statements']:
        k = statement['kind']
        if isinstance(k, dict) and 'Switch' in k:
            for branch in k['Switch']['branches']:
                yield from blocks(branch)
        elif isinstance(k, dict) and 'Loop' in k:
            yield from blocks(k['Loop'])


def place(v):
    v = v['kind']
    if 'Local' in v:
        return f"(.local {v['Local']})"
    p, field = v['Projection']
    if field == 'Deref':
        return f"(.deref {place(p)})"
    tag, n = field['Field']
    if tag is not None and (tag, n, p['kind']) != (0, 0, {'Local': 59}):
        raise ValueError('Unexpected enum field on the successful branch')
    return f"(.field {place(p)} {n})"


def atom(x):
    if 'Move' in x:
        return f"(.read {place(x['Move'])})"
    if 'Copy' in x:
        return f"(.read {place(x['Copy'][0])})"
    return f"(.constant {x['Const']['Deduplicated']})"


def emit(f):
    if f['item_meta']['name'][-1] != {'Ident': ['verify_suffix', 0]}:
        raise ValueError('Expected verify_suffix')
    b, = [b['statements'] for b in blocks(f['body']['Structured']['body'])
          if any(s['id'] == 743273 for s in b['statements'])]
    idx = next(i for i,s in enumerate(b) if s['id']==743273)
    calls=[s['kind']['Call'] for s in b[:idx] if isinstance(s['kind'],dict) and 'Call' in s['kind']][-2:]
    assert [c['call']['func']['Regular']['kind']['Fun'] for c in calls] == [615,442]
    assert [c['dest']['kind']['Local'] for c in calls] == [60,59]
    assert calls[1]['call']['args'][0]['Move']['kind'] == {'Local':60}
    switch=b[idx]['kind']['Switch']
    assert switch['data']['scrutinee']['Discriminant']['kind']=={'Local':59}
    tag,branch=switch['data']['branches'][0]
    assert tag['Value'][1][0]['Discriminant'][1] == 0 and not switch['branches'][branch]['statements']
    tail=b[idx+1:]
    assert tail[-1]['kind']=={'Continue':0}
    rows=[]
    for s in tail[:-1]:
        k=s['kind']; tag,x=next(iter(k.items()))
        if tag=='StorageLive' or tag=='StorageDead':
            continue
        if tag=='Drop':
            assert x['place']['kind']=={'Local':5}
            continue
        assert tag=='Assign'
        dest,rhs=x; target=dest['kind']['Local']
        if 'Use' in rhs:
            expr='.use '+atom(rhs['Use'][0])
        else:
            a,ops=rhs['Aggregate']; ty, tag, union=a['Adt']
            assert union is None
            expr=f".aggregate {ty['id']} "+('none' if tag is None else f'(some {tag})')+' ['+', '.join(map(atom,ops))+']'
        rows.append(f'  ({target}, {expr})')
    return 'import Fresh24SuffixProjection\n\nnamespace ProtogaLattice.Akita.Fresh24.NativeSuffix\n\ndef suffixMoves : List (Nat × Rhs) := [\n'+',\n'.join(rows)+']\n\nend ProtogaLattice.Akita.Fresh24.NativeSuffix\n'


if __name__=='__main__':
    data=Path(sys.argv[1]).read_bytes()
    if hashlib.sha256(data).hexdigest()==PIN:
        body=json.loads(data)['translated']['fun_decls'][488]
        norm=json.dumps(body, separators=(',',':')).encode()
        if len(sys.argv)>3:
            Path(sys.argv[3]).write_bytes(lzma.compress(norm))
    else:
        norm=lzma.decompress(data)
        body=json.loads(norm)
    digest=hashlib.sha256(norm).hexdigest()
    print('structured function',digest)
    assert digest=='a3d17dbe53cc963589746e4ecd5b69de52f2a3556c034449c925395ad79e3346'
    Path(sys.argv[2]).write_text(emit(body))
