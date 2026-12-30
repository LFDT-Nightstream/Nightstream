import json
import lzma
import re
import sys
from pathlib import Path

from template import FIXTURE


def check_split(whole, split):
    def data(folder, name):
        return json.loads((folder / f"{name}.json").read_text())

    for name in ("methods", "ram", "rom", "regions", "utxo", "entry", "roots", "assignments", "commitment"):
        if data(whole, name) != data(split, name):
            raise ValueError(f"16 and 8+8 differ on {name}")
    a, b = data(whole, "operations"), data(split, "operations")
    if len(a) != 1 or len(b) != 2 or a[0] != b[0] + b[1]:
        raise ValueError("split execution changed port records or ordering")
    start, end = data(whole, "states")
    first, _, last = data(split, "states")
    if (first, last) != (start, end):
        raise ValueError("split execution changed the endpoints")


def initial_data(directory, export):
    def read(name):
        return json.loads((directory / (name + ".json")).read_text())

    def words(values):
        return all(type(x) is int and 0 <= x < 2**32 for x in values)

    if read("geometry") != [9, 13, 16, 896, 8704, 1, 64]:
        raise ValueError("unexpected SMALL_DEFAULTS geometry")
    if read("layout") != [115509, 100352, 100389, 100389, 100426, 100426, 201514, 0, 100352]:
        raise ValueError("native application layout changed")
    regions = read("regions")
    names = re.findall(r'\("([a-z_]+)", ⟨[0-9]+,', (export / "StarstreamCircuit/memories0.lean").read_text())
    if len(names) != 27 or set(names) != regions.keys():
        raise ValueError("exported memory catalog changed")
    table = ",\n    ".join(f'("{name}", ⟨{regions[name][0]}, {regions[name][1]}⟩)' for name in names)
    script, args, ids = read("entry")
    uid, storage, exports = read("utxo")
    utxo_root, coord_root = read("roots")
    methods = read("methods")
    if sorted([script, *exports]) != methods:
        raise ValueError("method dictionary differs from the create statement")
    commitment = read("commitment")
    output = read("states")[-1]
    if len(output) != 37 or output[1:5] != commitment:
        raise ValueError("IO digest mismatch")
    start = read("states")[0]
    rom = read("rom")
    ram = read("ram")
    if len(rom) != 512 or len(ram) != 8192 or not words(rom) or not words(ram):
        raise ValueError("unexpected physical image")
    if len(methods) > 32 or any(len(m) != 8 or not words(m) for m in methods):
        raise ValueError("invalid method dictionary")
    if len(start) != 37 or not words(start):
        raise ValueError("unexpected initial carried state")
    if any(ram) or any(rom[8 * len(methods):]):
        raise ValueError("expected create without signers or input tokens")

    with lzma.open(FIXTURE / "history.json.xz") as history:
        coordinator, resource, _ = json.load(history)["lanes"]
    endpoints = []
    for i, record in enumerate((coordinator, resource)):
        lane = json.loads((directory / str(i) / "capture.json").read_text())
        a, b = lane["app_in"]
        first = lane["values"][a:b]
        last = record["app"]
        if any(len(state) != 47 or any(type(x) is not int or not 0 <= x < 2**64 - 59 for x in state)
               for state in (first, last)):
            raise ValueError("invalid WASM endpoint")
        endpoints.append(f"({first}, {last})")
    links = [lane["history"][0] for lane in (coordinator, resource)]
    for link in links:
        if len(link) != 4 or any(type(x) is not int or not 0 <= x < 2**64 - 59 for x in link):
            raise ValueError("invalid WASM history link")

    def vectors(vs):
        return "[" + ", ".join(f"!{v}" for v in vs) + "]"

    return f"""import TraceRefinement.Bridge.IoCommitment

open StarstreamCircuit TraceRefinement ProtogaLattice.Protocols.Memory.MemoryTrace

namespace JointBridge

private def capturedRegions : List (String × Region) :=
  [{table}]

private def createMethods : List EffectDictionary.MethodHash := {vectors(methods)}
private def createStatement : VerifierStatement :=
  ⟨[], [], ⟨!{script}, !{args}, !{ids}⟩, [⟨{uid}, !{storage}, {vectors(exports)}⟩], [], []⟩
private def createRoots : VerifierRoots := ⟨[!{utxo_root}], [], [!{coord_root}]⟩
private def createOutput : List PGLApplication.F := {output}
private def createDigest : IoRows.Digest := !{commitment}

private def createCarried : List Nat := {start}

private def createRom : List Nat := {rom[:8 * len(methods)]}

private def coordinatorLink : IoRows.Digest := !{links[0]}
private def utxoLink : IoRows.Digest := !{links[1]}
private def coordinatorEnds : List Nat × List Nat := {endpoints[0]}
private def utxoEnds : List Nat × List Nat := {endpoints[1]}

end JointBridge
"""


if __name__ == "__main__":
    whole, export, split = map(Path, sys.argv[1:])
    check_split(whole, split)
    print(initial_data(whole, export))
