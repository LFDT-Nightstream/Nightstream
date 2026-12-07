from pathlib import Path
import sys
import mir_paths as mir


def calls(body):
    if isinstance(body, dict):
        if "Call" in body and isinstance(body["Call"], dict) and "call" in body["Call"]:
            yield body["Call"]["call"]["func"]["Regular"]["kind"]["Fun"]
        for x in body.values():
            yield from calls(x)
    if isinstance(body, list):
        for x in body:
            yield from calls(x)


def callee(owner, name):
    results = {i for i in calls(mir.defs[owner]["body"]) if mir.short(i) == name}
    (found,) = results
    return found


def root(name):
    (i,) = [
        i
        for i, d in enumerate(mir.defs)
        if d and mir.fn(i) == "akita_transcript::proof_stream::" + name
    ]
    return i


def atom_type(from_narg):
    result = mir.defs[from_narg]["signature"]["output"]["Untagged"]["Adt"]["id"]
    ok, err = mir.ir["type_decls"][result]["kind"]["Enum"]
    assert (ok["name"], err["name"]) == ("Ok", "Err")
    ty = ok["fields"][0]["ty"]["Untagged"]["Adt"]["id"]
    return {
        "akita_transcript::proof_stream::FieldAtom": "base",
        "akita_transcript::proof_stream::ExtensionAtom": "extension",
    }[mir.type_name(ty)]


def summary(body):
    lines = []
    for end, guards, events, returned in mir.interpret(body):
        if end == "UndefinedBehavior":
            continue
        cache = {}

        def term(x):
            if x in cache:
                return cache[x]
            if not isinstance(x, tuple):
                return str(x)
            if x[0] == "call":
                return mir.short(x[1]) + "(" + ",".join(map(term, x[3:])) + ")"
            if x[0] == "get":
                return term(x[1]) + "." + str(x[2]) + "." + str(x[3])
            if x[0] == "arg":
                return "a" + str(x[1])
            if x[0] == "new":
                return (
                    x[1].split("::")[-1]
                    + "#"
                    + str(x[2])
                    + "("
                    + ",".join(map(term, x[3:]))
                    + ")"
                )
            if x[0] == "global":
                return mir.ident(mir.ir["global_decls"][x[1]]["item_meta"]["name"])
            if x[0] == "fn":
                return mir.fn(x[1])
            return x[0] + "(" + ",".join(map(term, x[1:])) + ")"

        steps = []
        for event in events:
            if event[0] in {"loop_entry", "loop_exit"}:
                steps.append(event[0])
            else:
                steps.append(term(event))
                cache[event] = f"v{len(cache)}"
        conditions = " ".join(
            f"{term(val)}:{'/'.join(map(str, labs))}" for val, labs in guards
        )
        lines.append(f"{end} {' '.join(steps)} | {conditions} | {term(returned)}")
    return lines


def source(kind):
    public = root(
        "receive_field_group" if kind == "base" else "exchange_extension_group"
    )
    recv = callee(
        public if kind == "base" else callee(public, "exchange"), "receive_atoms"
    )
    channel = callee(recv, "prover_message_with")
    reader = callee(channel, "read_message")
    guard = callee(reader, "read_with")
    parser = callee(guard, "call_once")
    atom = callee(parser, "from_narg")
    assert atom_type(atom) == kind
    payload = callee(channel, "call_once")
    encoder = callee(payload, "encode_atoms")
    def atom_driver(name):
        (index,) = [i for i, declaration in enumerate(mir.defs)
                    if declaration and mir.fn(i) == f"native_wire::atoms::{name}"]
        return index
    read_driver = atom_driver("field_atom" if kind == "base" else "extension_atom")
    write_driver = atom_driver("field_encode" if kind == "base" else "ext_encode")
    assert atom == callee(read_driver, "from_narg"), kind
    assert callee(encoder, "encode") == callee(write_driver, "encode"), kind
    padding = callee(payload, "word_padded")
    assert mir.fn(callee(channel, "absorb")) == "spongefish::duplex_sponge::absorb"
    rows = [
        ("public", public),
        ("receive", recv),
        ("channel", channel),
        ("readMessage", reader),
        ("readWith", guard),
        ("readLoop", parser),
        ("payload", payload),
        ("encodingLoop", encoder),
        ("padding", padding),
    ]
    if kind == "base":
        public_paths = mir.interpret(public)
        functions = {
            v[1]
            for _, _, evs, _ in public_paths
            for e in evs
            if e[0] == "call"
            for v in e[3:]
            if isinstance(v, tuple) and v[0] == "fn" and mir.short(v[1]) == "into_inner"
        }
        (inner,) = functions
        rows += [("inner", inner), ("context", callee(public, "verifier_context"))]
    if kind == "extension":
        rows += [
            ("replaceSlots", callee(public, "exchange")),
            ("inner", callee(public, "into_inner")),
        ]
    return rows


out = []
roles = {}
for kind in ("base", "extension"):
    for role, body in source(kind):
        normalized = summary(body)
        if role in roles:
            if role != "public":
                assert roles[role] == normalized, (kind, role)
            if roles[role] == normalized:
                continue
        roles[role] = normalized
        dependencies = sorted(set(mir.fn(i) for i in calls(mir.defs[body]["body"])))
        out += [
            f"{kind}.{role} {mir.fn(body)}",
            " ".join(["calls", *dependencies]),
            *normalized,
            "",
        ]

here = Path(__file__).resolve().parent
constants = [
    i
    for i, d in enumerate(mir.defs)
    if d and mir.fn(i) == "akita_transcript::proof_stream::WORD_BYTES"
]
(word_bytes,) = constants
assert summary(word_bytes) == ["Return  |  | 8"]
normal = "\n".join(out)
target = Path(sys.argv[2])
(target / "normal.paths").write_text(normal)
if (
    not (here / "checked.paths").exists()
    or (here / "checked.paths").read_text() != normal
):
    raise ValueError("MIR operands, guards, calls or results differ from checked.paths")

assert roles["readLoop"] == [
    "Return into_iter(Range#None(0,a1.None.0)) loop_entry next(v0) loop_exit | tag(v1):0 | Result#0(a1.None.1)",
    "Continue into_iter(Range#None(0,a1.None.0)) loop_entry next(v0) from_narg(a2.None.0) branch(v2) push(a1.None.1,v3.0.0) | tag(v1):1 tag(v3):0 | None",
    "Return into_iter(Range#None(0,a1.None.0)) loop_entry next(v0) from_narg(a2.None.0) branch(v2) from_residual(v3.1.0) | tag(v1):1 tag(v3):1 | v4",
]
assert roles["encodingLoop"] == [
    "Return new() into_iter(a1) loop_entry next(v1) loop_exit | tag(v2):0 | v0",
    "Continue new() into_iter(a1) loop_entry next(v1) encode(v2.1.0) as_ref(v3) extend_from_slice(v0,v4) | tag(v2):1 | None",
]
assert (
    roles["channel"][0]
    == "Return read_message(a1,a2) branch(v0) call_once(a3,#None(v1.0.0.None.0)) as_ref(v2) absorb(a1.None.0,v3) | tag(v1):0 | Result#0(v1.0.0.None.0)"
)
assert roles["padding"] == [
    "Return to_vec(a1) len(a1) next_multiple_of(v1,akita_transcript::proof_stream::WORD_BYTES) resize(v0,v2,0) |  | v0"
]

generated = ["import Groups", "namespace W24.NativeWire.Pinned"]
for name, kind in [
    ("receiveFieldGroup", "base"),
    ("exchangeExtensionGroup", "extension"),
]:
    generated += [f"def {name} := onChannel AtomKind.{kind}"]
generated += ["end W24.NativeWire.Pinned"]
(target / "PinnedGroups.lean").write_text("\n".join(generated) + "\n")
