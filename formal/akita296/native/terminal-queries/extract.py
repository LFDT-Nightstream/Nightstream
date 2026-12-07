import json
import lzma
import mmap
import sys
from pathlib import Path


def name(decl):
    return "::".join(p["Ident"][0] for p in decl["item_meta"]["name"] if "Ident" in p)


def constant(buf, node, kind):
    if "Value" in node:
        return node["Value"][1][0]
    index = node["Deduplicated"]
    marker = f'"Value":[{index},[{{"{kind}":'.encode()
    start = buf.find(marker)
    if start < 0 or buf.find(marker, start + len(marker)) >= 0:
        raise ValueError(f"Ambiguous {kind} constant {index}")
    encoded = buf[start + 8:start + 16384].decode("utf8", errors="ignore")
    (found, value), _ = json.JSONDecoder().raw_decode(encoded)
    if found != index:
        raise ValueError(f"Unresolved {kind} constant {index}")
    return value[0]


def extract(src):
    crate = json.loads(src.read_bytes())["translated"]
    fn, = (f for f in crate["fun_decls"] if f and
           name(f) == "akita_verifier::terminal::direct::recover_last_blocks"
           and isinstance(f["body"], dict))
    body = fn["body"]["Structured"]
    calls, types = {}, {}

    def visit(stmts, buf):
        for statement in stmts:
            k = statement["kind"]
            if "Call" in k:
                f = k["Call"]["call"]["func"]["Regular"]["kind"]["Fun"]
                calls[f] = name(crate["fun_decls"][f])
            elif "Assign" in k and "Aggregate" in k["Assign"][1]:
                agg = k["Assign"][1]["Aggregate"][0]["Adt"]
                ty = agg[0]["id"]
                decl = crate["type_decls"][ty]
                types[ty] = (name(decl), [v["name"] for v in decl["kind"].get("Enum", [])])
            elif "Switch" in k:
                switch = k["Switch"]
                data = switch["data"]
                discr = "Discriminant" in data["scrutinee"]
                for branch in data["branches"]:
                    val = constant(buf, branch[0], "Discriminant" if discr else "Bool")
                    if discr:
                        ty, variant = val["Discriminant"]
                        decl = crate["type_decls"][ty["id"]]
                        if name(decl) != "core::ops::control_flow::ControlFlow":
                            raise ValueError("Unexpected propagation type")
                        branch[0] = decl["kind"]["Enum"][variant]["name"]
                    else:
                        branch[0] = val["Bool"]
                for child in switch["branches"]:
                    visit(child["statements"], buf)

    with src.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        visit(body["body"]["statements"], buf)
    return {"body": body, "calls": calls, "types": types}


if __name__ == "__main__":
    payload = json.dumps(extract(Path(sys.argv[1])), separators=(",", ":")).encode()
    Path(sys.argv[2]).write_bytes(lzma.compress(payload))
