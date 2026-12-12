#!/usr/bin/env python3
"""Run the Lean create-envelope checker and optional targeted mutations."""
import argparse
import os
import pathlib
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
CHECK = HERE / '.lake/build/bin/pgl-piece-check'


def item(data, pos):
    if pos >= len(data):
        raise ValueError('truncated CBOR')
    start = pos
    first = data[pos]
    pos += 1
    major, ai = first >> 5, first & 31
    if ai < 24:
        value = ai
    elif 24 <= ai <= 27:
        count = 1 << (ai - 24)
        if pos + count > len(data):
            raise ValueError('truncated CBOR argument')
        value = int.from_bytes(data[pos:pos + count], 'big')
        pos += count
    elif ai == 31:
        value = None
    else:
        raise ValueError('invalid CBOR additional information')
    head_end = pos
    children = []
    if major in (2, 3) and value is not None:
        pos += value
        if pos > len(data):
            raise ValueError('truncated CBOR string')
    elif major in (2, 3, 4, 5):
        count = None if value is None else value * (2 if major == 5 else 1)
        while count is None or len(children) < count:
            if pos >= len(data):
                raise ValueError('unterminated CBOR container')
            if count is None and data[pos] == 255:
                pos += 1
                break
            child = item(data, pos)
            children.append(child)
            pos = child['end']
        if major == 5 and len(children) % 2:
            raise ValueError('unpaired CBOR map key')
    elif major == 6:
        if value is None:
            raise ValueError('invalid tag')
        child = item(data, pos)
        children.append(child)
        pos = child['end']
    elif value is None:
        raise ValueError('unexpected CBOR break')
    return dict(start=start, head_end=head_end, end=pos, major=major, value=value, children=children)


def layout(data):
    root = item(data, 0)
    if root['major'] != 4 or len(root['children']) < 5:
        raise ValueError('expected submitted proof array of five fields')
    piece = root['children'][4]
    if piece['major'] != 4 or len(piece['children']) < 3:
        raise ValueError('expected piecewise proof array')
    version, inner = piece['children'][:2]
    if inner['major'] != 4 or len(inner['children']) < 5:
        raise ValueError('expected inner proof array')
    runs = inner['children'][2]
    if runs['major'] != 4 or not runs['children']:
        raise ValueError('expected at least one run')
    claim = runs['children'][0]
    if claim['major'] != 4 or not claim['children']:
        raise ValueError('expected a claim')
    step = claim['children'][0]
    if version['major'] != 0 or step['major'] != 0:
        raise ValueError('expected unsigned version and step count')
    return (version, step, runs['children'][2]['children'][0], inner['children'][0]['children'][0]['children'][0], root['children'][0]['children'][0], root['children'][2]['children'][0],
            root['children'][1], root['children'][3]['children'][0]['children'][1]['children'][0]['children'][0])


def change_uint(data, node, value):
    result = bytearray(data)
    pos = node['start']
    ai = result[pos] & 31
    if ai < 24:
        if value >= 24:
            raise ValueError('replacement does not fit')
        result[pos] = value
    else:
        size = 1 << (ai - 24)
        result[pos + 1:pos + 1 + size] = value.to_bytes(size, 'big')
    return result


def check(path):
    return subprocess.run([str(CHECK), str(path)], text=True, capture_output=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('file', type=pathlib.Path)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    data = args.file.read_bytes()
    version, step, interleaving_step, coordinator, contract_first, argument_first, script, method_first = layout(data)
    result = check(args.file)
    print(result.stdout.strip() or result.stderr.strip(), flush=True)
    if result.returncode:
        return result.returncode
    if args.selftest:
        variants = [('version', change_uint(data, version, 1)),
                    ('trailing', data + b'\x00'),
                    ('first_wasm_steps', change_uint(data, step, 3)),
                    ('interleaving_steps', change_uint(data, interleaving_step, 2)),
                    ('coordinator', change_uint(data, coordinator, 3)),
                    ('contract', change_uint(data, contract_first, (contract_first['value'] + 1) % 256)),
                    ('argument', change_uint(data, argument_first, 1)),
                    ('method', change_uint(data, method_first, method_first['value'] + 1))]
        changed_script = bytearray(data)
        changed_script[script['head_end']] ^= 1
        variants.append(('script', changed_script))
        for name, variant in variants:
            with tempfile.NamedTemporaryFile(prefix='pgl-piece-neg-', suffix='.cbor', delete=False) as out:
                out.write(variant)
                path = pathlib.Path(out.name)
            try:
                negative = check(path)
                if negative.returncode == 0:
                    print(f'FAIL {name}: mutated envelope accepted', flush=True)
                    return 1
                print(f'pass {name}: {negative.stderr.strip()}', flush=True)
            finally:
                os.unlink(path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
