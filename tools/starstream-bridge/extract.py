import ast
import sys
from pathlib import Path


def row(forms):
    if len(forms) != 3:
        raise ValueError("expected three native R1CS forms")
    return "Row.product " + " ".join(f"⟨{c}, {ts}⟩" for c, ts in forms)


def emit(name, rows):
    print(f"private def {name} : List (Row Params.v1Modulus) := [")
    print(",\n".join("  " + row(forms) for forms in rows) + "]\n")


def translate(forms, offset):
    return tuple((c, [(i + offset, k) for i, k in ts]) for c, ts in forms)


def template(lines):
    final = [translate(ast.literal_eval(t), -100426 - 15 * 6318) for t in lines[15 * 6454:]]
    internal = []
    spans = []
    for index, forms in enumerate(final):
        if str(translate(forms, 100426)) == lines[len(internal)]:
            internal.append(forms)
        elif spans and index == spans[-1][1]:
            spans[-1][1] += 1
        else:
            spans.append([index, index + 1])
    if len(internal) != 6454 or sorted(stop - start for start, stop in spans) != [3, 9, 9] + [33] * 10:
        raise ValueError("unexpected omission pattern")
    for step in range(16):
        for index, forms in enumerate(internal if step < 15 else final):
            if str(translate(forms, 100426 + step * 6318)) != lines[step * 6454 + index]:
                raise ValueError(f"invalid native row at step {step}, row {index}")
    return final, spans


def emit_template(lines):
    final, spans = template(lines)
    groups = []

    def ordinary(start, stop):
        for offset in range(start, stop, 64):
            name = f"common{len(groups)}"
            emit(name, final[offset:min(offset + 64, stop)])
            groups.append(f"({name}, [])")

    cursor = 0
    for group, (start, stop) in enumerate(spans):
        before = start - (stop - start)
        ordinary(cursor, before)
        emit(f"input{group}", final[before:start])
        emit(f"output{group}", final[start:stop])
        groups.append(f"(input{group}, output{group})")
        cursor = stop
    ordinary(cursor, len(final))
    print("private def groups : List (List (Row Params.v1Modulus) × List (Row Params.v1Modulus)) := [")
    print(",\n".join("  " + group for group in groups) + "]\n")


def extract(text):
    lines = text.splitlines()
    pin = str(((1, []), (1, []), (0, [(100426, 1)])))
    pin_start = lines.index(pin)
    carry_start = pin_start - 15 * 37
    if carry_start <= 15 * 6454 or lines.count(pin) != 1:
        raise ValueError("unexpected carry or one-pin boundary")
    print("import PGLApplication\n\nopen ProtogaLattice ProtogaLattice.Exec.Circuit\n")
    print("namespace JointBridge\n")
    emit_template(lines[:carry_start])
    for step in range(15):
        offset = carry_start + step * 37
        emit(f"carry{step}", map(ast.literal_eval, lines[offset:offset + 37]))
    names = ", ".join(f"carry{i}" for i in range(15))
    print(f"private def carryRows := [{names}]\n")
    emit("pins", map(ast.literal_eval, lines[pin_start:pin_start + 1 + 2 * 37]))
    print("end JointBridge")


if __name__ == "__main__":
    extract(Path(sys.argv[1]).read_text())
