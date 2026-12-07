from pathlib import Path
import json, sys

ir = json.loads(Path(sys.argv[1]).read_bytes())["translated"]
defs = ir["fun_decls"]


def ident(name):
    return "::".join(part["Ident"][0] for part in name if "Ident" in part)


def fn(i):
    return ident(defs[i]["item_meta"]["name"])


def short(i):
    return fn(i).rsplit("::", 1)[-1]


def type_name(t):
    return ident(ir["type_decls"][t]["item_meta"]["name"])


def literal(x):
    x = x["Untagged"][0]
    if "Integer" in x:
        return int(next(iter(x["Integer"].values()))[1])
    if "Bool" in x:
        return x["Bool"]
    if "FnDef" in x:
        return ("fn", x["FnDef"]["kind"]["Fun"])
    if "Adt" in x and x["Adt"] == [None, []]:
        return "()"
    raise ValueError(x)


def field(term, variant, i):
    if term[0] == "new" and len(term) > i + 3:
        assert variant == term[2]
        return term[3 + i]
    return ("get", term, variant, i)


def place(p, env):
    k = p["kind"]
    if "Local" in k:
        l = k["Local"]
        return env.get(l, ("arg", l))
    base, step = k["Projection"]
    v = place(base, env)
    if step == "Deref":
        return v
    if step == "PtrMetadata":
        return ("length", v)
    var, n = step["Field"]
    return field(v, var, n)


def arg(a, e):
    if "Read" in a and "Global" in a["Read"]["kind"]:
        return ("global", a["Read"]["kind"]["Global"]["id"])
    if "Move" in a:
        return place(a["Move"], e)
    if "Copy" in a:
        return place(a["Copy"][0], e)
    if "Const" in a:
        return literal(a["Const"])
    raise ValueError(a)


def expr(rhs, e):
    if "Use" in rhs:
        return arg(rhs["Use"][0], e)
    if "Ref" in rhs:
        return place(rhs["Ref"]["place"], e)
    if "Discriminant" in rhs:
        return ("tag", place(rhs["Discriminant"], e))
    if "BinaryOp" in rhs:
        op, a, b = rhs["BinaryOp"]
        return (op, arg(a, e), arg(b, e))
    if "Aggregate" in rhs:
        ty, values = rhs["Aggregate"]
        ty, v, _ = ty["Adt"]
        return ("new", type_name(ty["id"]), v, *(arg(a, e) for a in values))
    raise ValueError(rhs)


def interpret(i):
    start = defs[i]["body"]["Structured"]["body"]

    def block(states, b):
        for node in b["statements"]:
            k = node["kind"]
            op = k if isinstance(k, str) else next(iter(k))
            if op in ("StorageLive", "StorageDead", "Drop", "Borrowck", "Nop"):
                continue
            after = []
            for regs, checks, events, stopped in states:
                if stopped:
                    after.append((regs, checks, events, stopped))
                    continue
                if op == "Assign":
                    p, rhs = k[op]
                    val = expr(rhs, regs)
                    if "Local" in p["kind"]:
                        regs[p["kind"]["Local"]] = val
                    else:
                        events = events + [("store", place(p, regs), val)]
                elif op == "Call":
                    c = k[op]["call"]
                    callee = c["func"]["Regular"]["kind"]["Fun"]
                    args = tuple(arg(a, regs) for a in c["args"])
                    res = ("call", callee, len(events), *args)
                    regs[k[op]["dest"]["kind"]["Local"]] = res
                    events = events + [res]
                elif op == "Switch":
                    sw = k[op]
                    guard = arg(sw["data"]["scrutinee"]["Value"], regs)
                    choices = sw["data"]["branches"]
                    if isinstance(guard, bool):
                        select = next(
                            (n for x, n in choices if literal(x) == guard),
                            sw["data"]["fallback"],
                        )
                    else:
                        select = None
                    for n, br in enumerate(sw["branches"]):
                        if select is not None and select != n:
                            continue
                        labels = [literal(v) for v, j in choices if j == n]
                        if n == sw["data"]["fallback"]:
                            labels += ["otherwise"]
                        if not labels:
                            continue
                        after.extend(
                            block(
                                [
                                    (
                                        regs.copy(),
                                        checks + [(guard, tuple(labels))],
                                        events.copy(),
                                        None,
                                    )
                                ],
                                br,
                            )
                        )
                    continue
                elif op == "Assert":
                    q = k[op]["assert"]
                    checks = checks + [(arg(q["cond"], regs), (q["expected"],))]
                elif op == "Loop":
                    paths = block(
                        [(regs.copy(), checks.copy(), events + [("loop_entry",)], None)], k[op]
                    )
                    for rs, cs, es, end in paths:
                        if end == "Break":
                            after.append((rs, cs, es + [("loop_exit",)], None))
                        else:
                            after.append((rs, cs, es, end))
                    continue
                elif op in ("UndefinedBehavior", "Return", "Continue", "Break"):
                    if op in ("Continue", "Break"):
                        assert k[op] == 0
                    stopped = op
                else:
                    raise ValueError(op)
                after.append((regs, checks, events, stopped))
            states = after
        return states

    return [
        (end, cs, es, rs.get(0))
        for rs, cs, es, end in block([({}, [], [], None)], start)
    ]
