import ProtogaLattice.Implementation.Circuits.Rows.Basic

/-!
# The prover's assignment as an array

`fill` is a function of the assignment before each batch, so evaluating it column by column
recomputes every column a value reads. `fillArr` writes each batch's values into an array in turn,
so each value is computed once. Like the exporters that use it (`Export.Circuit`, `Export.Package`),
it is untrusted glue: it is not proved equal to `fill`, and each exporter checks every row on its
result before it writes.
-/

namespace ProtogaLattice.Export.Circuit

open ProtogaLattice.Exec.Circuit

variable {q : ℕ} [NeZero q]

/-- The `count` values of a batch with recipe `recipe` at `env`, as `Recipe.values` gives them.
`Recipe.values` computes Poseidon2's trace for each column it is asked for; here the trace is
computed once per batch. It is not inlined, so the trace stays one argument, not a definition the
compiler moves into the per-column code. -/
@[noinline] def batchValues (recipe : Recipe q) (env : Env q) (count : ℕ) : List (Fin q) :=
  match recipe with
  | .exprs e => (List.range count).map fun j => (e j).eval env
  | .perm P xs => sboxValues (Exec.Poseidon2.traceRun P (xs.map (·.eval env))).2.toArray count
where
  /-- The S-box columns of a trace whose S-box inputs are `ins`: one seventh power per input. -/
  @[noinline] sboxValues (ins : Array (Fin q)) (count : ℕ) : List (Fin q) :=
    (List.range count).map fun j => ins.getD j 0 ^ 7

/-- `z` with `vals` written from index `i` on. -/
def writeFrom (z : Array (Fin q)) (i : ℕ) : List (Fin q) → Array (Fin q)
  | [] => z
  | v :: vs => writeFrom (z.set! i v) (i + 1) vs

/-- The prover's assignment after `ops` from `z`: each witness batch's values from the assignment
before it, written into the array. The values are computed before the writes, so the array is not
shared while it is written and `set!` writes in place. -/
def fillArr (ops : List (Op q)) (z : Array (Fin q)) : Array (Fin q) :=
  ops.foldl (fun z o => match o with
    | .witness start count recipe =>
      let vals := batchValues recipe (fun i => z.getD i 0) count
      let z := if z.size < start + count then z ++ Array.replicate (start + count - z.size) 0 else z
      writeFrom z start vals
    | .row _ => z) z

end ProtogaLattice.Export.Circuit
