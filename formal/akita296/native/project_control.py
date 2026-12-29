"""Generate a reachability certificate for the selected Akita Charon closure."""
import lzma
import hashlib
import json
import sys
from collections import deque
from pathlib import Path

LLBC_SHA256 = "775b5c6803c9415bf8a5fde19f12273dba7722a0479d0dfbf34c2fb96ae6c9d1"
CLOSURE_SHA256 = "214aabe472d57d1e5fb3533889167538bcee0e75a763e182eff82081bbef39d8"
TRACKED = {481: "bind", 484: "outer", 487: "root", 488: "suffix", 489: "finish"}
nodes = []
by_value = {}


def node(call=None, writes=None, returns=False, edges=()):
    key = (call, writes, returns, tuple(sorted(set(edges))))
    if key not in by_value:
        by_value[key] = len(nodes)
        nodes.append(key)
    return by_value[key]


def build(block, after, loops):
    for statement in reversed(block["statements"]):
        kind = statement["kind"]
        tag, value = (kind, None) if isinstance(kind, str) else next(iter(kind.items()))
        if tag in ("StorageLive", "StorageDead", "Drop"):
            continue
        if tag == "Return":
            after = node(returns=True)
        elif tag in ("Break", "Continue"):
            after = loops[value][1 if tag == "Break" else 0]
        elif tag == "Loop":
            header = len(nodes)
            nodes.append(None)
            body = build(value, header, [(header, after), *loops])
            nodes[header] = (None, None, False, (body,))
            after = header
        elif tag == "Switch":
            edges = {build(branch, after, loops) for branch in value["branches"]}
            after = next(iter(edges)) if len(edges) == 1 else node(edges=edges)
        elif tag == "Call":
            fid = value["call"]["func"].get("Regular", {}).get("kind", {}).get("Fun")
            writes = None
            if value["dest"]["kind"] == {"Local": 0}:
                writes = {443: "residual", 489: "finish"}[fid]
            if fid in TRACKED or writes:
                after = node(TRACKED.get(fid), writes, edges=(after,))
        elif tag == "Assign":
            dest, rhs = value
            if dest["kind"] == {"Local": 0}:
                ty, variant, _ = rhs["Aggregate"][0]["Adt"]
                assert ty["id"] == 12 and variant == 1
                after = node(writes="error", edges=(after,))
        else:
            raise ValueError(tag)
    return after


def option(value):
    return f"some .{value}" if value else "none"


def state(s):
    calls, origin = s
    return "⟨[" + ",".join("." + x for x in calls) + f"], .{origin}⟩"


def generate(body):
    entry = build(body, node(), [])
    reachable = [set() for _ in nodes]
    pending = deque([(entry, ((), "unset"))])
    while pending:
        i, s = pending.pop()
        if s in reachable[i]:
            continue
        reachable[i].add(s)
        call, writes, _, edges = nodes[i]
        calls, origin = s
        updated = ((call, *calls) if call else calls, writes or origin)
        assert len(updated[0]) <= 5
        pending.extend((j, updated) for j in edges)
    mod = ["import Fresh24NativeControl", "namespace ProtogaLattice.Akita.Fresh24.NativeControl.Pinned",
           "set_option maxRecDepth 16384", "set_option maxHeartbeats 10000000", "def closure : Graph := #["]
    mod.append(",\n".join(f"⟨{option(c)}, {option(w)}, {str(r).lower()}, {list(e)}⟩" for c,w,r,e in nodes) + "]")
    mod += ["private def inv : Invariant := #["]
    mod.append(",\n".join("["+",".join(map(state,sorted(xs)))+"]" for xs in reachable) + "]")
    mod += [f"def entry := {entry}", "private theorem checked : check closure inv = true := by decide +kernel",
            "private theorem init : entry < closure.size ∧ (⟨[], .unset⟩ : State) ∈ row inv entry := by decide +kernel",
            "theorem return_paths {i s} (h : Reaches closure entry i s) (ret : (closure[i]?.getD default).returns = true) :",
            "    Permitted s := sound checked init h ret",
            "theorem finish_order {i s} (h : Reaches closure entry i s)",
            "    (ret : (closure[i]?.getD default).returns = true) (he : s.source ≠ .error) (hr : s.source ≠ .residual) :",
            "    s.source = .finish ∧ (s.calls = [.finish, .suffix, .root, .bind] ∨",
            "      s.calls = [.finish, .suffix, .root, .outer, .bind]) :=",
            "  ((return_paths h ret).resolve_left he).resolve_left hr",
            "#audit_axioms ProtogaLattice.Akita.Fresh24.NativeControl.Pinned.return_paths", "#audit_axioms ProtogaLattice.Akita.Fresh24.NativeControl.Pinned.finish_order", "end ProtogaLattice.Akita.Fresh24.NativeControl.Pinned"]
    return "\n".join(mod)+"\n"


if __name__ == "__main__":
    source = Path(sys.argv[1])
    data = lzma.decompress(source.read_bytes()) if source.suffix == ".xz" else source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest == LLBC_SHA256:
        body = json.loads(data)["translated"]["fun_decls"][372]["body"]["Structured"]["body"]
        data = json.dumps(body, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != CLOSURE_SHA256:
        raise ValueError("Expected the pinned Akita verify_on_state closure or its full LLBC snapshot")
    body = json.loads(data)
    Path(sys.argv[2]).write_text(generate(body))
    print(f"{len(nodes)} nodes in projected graph")
