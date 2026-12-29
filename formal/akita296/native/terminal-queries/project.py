import json
import lzma
import sys
from pathlib import Path


SOLVE = "akita_verifier::terminal::direct::solve"
CLOSURE = "akita_verifier::terminal::direct::recover_last_blocks"
ITER = "core::iter::traits::iterator::Iterator::"
CONTAINERS = "akita_types::proof::containers::"
HASH = "akita_transcript::proof_stream::digest::field_digest"


def call(fn, *args):
    return (fn, *args)


def field(x, index):
    return ("field", x, index)


E = call("core::result::branch", call(SOLVE, "self", "e_partial", "e_target"))
PAIRS = call(ITER + "zip", call("alloc::vec::into_iter", field("a_rows", 0)),
             field("a_rows", 1))
T = call("core::result::branch",
         call(ITER + "collect", call(ITER + "map", PAIRS, call(CLOSURE, "self"))))
E_BYTES = call("core::array::as_slice",
               call("akita_algebra::ring::cyclotomic::coefficients", field(E, 0)))
T_BYTES = call(CONTAINERS + "coeffs", call(CONTAINERS + "from_ring_elems",
                                          call("alloc::vec::deref", field(T, 0))))
QUERIES = {E_BYTES: ".e", T_BYTES: ".t"}
GUARDS = {E: ".hasE", T: ".hasT",
          call("core::array::equality::ne", call(HASH, E_BYTES), field("digests", 0)): ".digestE",
          call("core::array::equality::ne", call(HASH, T_BYTES), field("digests", 1)): ".digestT"}
RETURNS = {call("core::result::Result::Ok", field(E, 0)): True,
           call("core::result::Result::Err", call("akita_error::AkitaError::InvalidProof")): False,
           call("core::result::from_residual", field(E, 0)): False,
           call("core::result::from_residual", field(T, 0)): False}


class Function:
    def __init__(self, module):
        self.body = module["body"]
        self.names = module["calls"]
        self.types = module["types"]
        self.locals = self.body["locals"]["locals"]

    def place(self, p, env):
        shape = p["kind"]
        if "Local" in shape:
            i = shape["Local"]
            return env.get(i, self.locals[i]["name"] or i)
        base, projection = shape["Projection"]
        value = self.place(base, env)
        return value if projection == "Deref" else field(value, projection["Field"][1])

    def operand(self, v, env):
        return self.place(v["Move"] if "Move" in v else v["Copy"][0], env)

    def value(self, rhs, env):
        if "Use" in rhs:
            return self.operand(rhs["Use"][0], env)
        if "Ref" in rhs:
            return self.place(rhs["Ref"]["place"], env)
        agg, args = rhs["Aggregate"]
        ty, variant, _ = agg["Adt"]
        label, variants = self.types[str(ty["id"])]
        if variant is not None:
            label += "::" + variants[variant]
        return call(label, *(self.operand(v, env) for v in args))

    def walk(self, instructions, env, checks, asks):
        head, *rest = instructions
        k = head["kind"]
        op = k if isinstance(k, str) else next(iter(k))
        if op == "Return":
            yield (checks, asks, RETURNS[env[0]])
            return
        if op == "Switch":
            switch = k["Switch"]
            data = switch["data"]
            discr = data["scrutinee"]
            if "Discriminant" in discr:
                value = self.place(discr["Discriminant"], env)
                cases = {i: tag == "Continue" for tag, i in data["branches"]}
                if {tag for tag, _ in data["branches"]} != {"Continue", "Break"} or data["fallback"] is not None:
                    raise ValueError("Unexpected Result::branch arms")
            else:
                value = self.operand(discr["Value"], env)
                (test, target), = data["branches"]
                if type(test) is not bool or len(switch["branches"]) != 2:
                    raise ValueError("Expected a boolean digest comparison")
                cases = {target: not test, data["fallback"]: test}
            for i, blk in enumerate(switch["branches"]):
                yield from self.walk(blk["statements"] + rest, env.copy(),
                                     checks + [(GUARDS[value], cases[i])], asks)
            return
        if op == "Call":
            stmt = k["Call"]
            callee = self.names[str(stmt["call"]["func"]["Regular"]["kind"]["Fun"])]
            args = [self.operand(v, env) for v in stmt["call"]["args"]]
            env[stmt["dest"]["kind"]["Local"]] = call(callee, *args)
            if callee == HASH:
                (encoded,) = args
                asks = asks + [QUERIES[encoded]]
        elif op == "Assign":
            dest, rhs = k["Assign"]
            env[dest["kind"]["Local"]] = self.value(rhs, env)
        elif op not in ("StorageLive", "StorageDead", "Drop", "Borrowck"):
            raise ValueError(f"Unsupported MIR instruction {op}")
        yield from self.walk(rest, env, checks, asks)


HEADER = """import tests.Meta.AxiomAudit
namespace W24.NativeQueries
inductive Guard | hasE | hasT | digestE | digestT deriving DecidableEq
inductive Query | e | t deriving DecidableEq
structure Path where
  guards : List (Guard × Bool)
  asks : List Query
  ok : Bool
  deriving DecidableEq
def paths : List Path := [
"""


def render(checks, asks, ok):
    guards = ", ".join(f"⟨{g}, {str(b).lower()}⟩" for g, b in checks)
    return f"  ⟨[{guards}], [{', '.join(asks)}], {str(ok).lower()}⟩"


if __name__ == "__main__":
    machine = Function(json.loads(lzma.decompress(Path(sys.argv[1]).read_bytes())))
    paths = machine.walk(machine.body["body"]["statements"], {}, [], [])
    output = HEADER + ",\n".join(render(*p) for p in paths) + "]\nend W24.NativeQueries\n"
    Path(sys.argv[2]).write_text(output)
