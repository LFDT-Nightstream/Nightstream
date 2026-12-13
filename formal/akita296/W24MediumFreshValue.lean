import W24CreateFreshValue
import W24LinkedGamePath

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open Exec
open Exec.Memory (fieldModulus)
open Exec.IVC.DirectFresh
open Exec.IVC.DirectFresh.ThreeRunCreate (linked512)
open Compression.Lib Math
open Pieces.V2 (Registered)
open Pieces.V2.Linked (Argument Draws)
open Wire.Native (runValue)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2

/-- `compress/claim.rs::batched_fresh_value` for Medium. Supply the lane mask at `none`,
the known lane contribution at `some 0`, and known matrix contributions at `some l.succ`. -/
def freshValue (terms : Fin 5 → List (E × List (Fin 4)))
    (known : Fin 5 → Option (Fin 5) → E) (named : Fin 5 → Fin 5 → E)
    (d : Draws) (g : Fin 2) : E :=
  eqEval (List.ofFn (d.alpha g)) (List.ofFn (d.fresh g)) *
    (List.ofFn fun j : Fin (linked512.m g) =>
      let c := linked512.run g j
      d.beta g ^ j.val * runValue (terms c) (known c) (named c) (d.gamma g)).sum

noncomputable def freshTerms (r : Registered) (c : Fin 5) : List (E × List (Fin 4)) :=
  (r.lane c).dk.cs.terms.map fun t => (algebraMap (ZMod fieldModulus) E (toZ t.1), t.2)

noncomputable def freshKnown (r : Registered) (d : Draws)
    (c : Fin 5) (e : Option (Fin 5)) : E :=
  let g := linked512.group c
  mle (List.ofFn (d.fresh g)) ((r.batches g).known (linked512.localIndex c, e))

theorem freshKnown_run (r : Registered) (d : Draws)
    (g : Fin 2) (j : Fin (linked512.m g)) (e : Option (Fin 5)) :
    freshKnown r d (linked512.run g j) e =
      mle (List.ofFn (d.fresh g)) ((r.batches g).known (j, e)) := by
  fin_cases g <;> fin_cases j <;> rfl

private theorem lane_eq (r : Registered) (g : Fin 2) (j : Fin (r.batches g).members) :
    (r.batches g).lane j =
      let z := MvPolynomial.X (j, some (0 : Fin 5))
      MvPolynomial.X (j, none) * (z * (z ^ 2 - 1)) := rfl

private theorem ccs_eq (r : Registered) (g : Fin 2) (j : Fin (r.batches g).members) :
    (r.batches g).ccs j =
      ((freshTerms r (linked512.run g j)).map fun t => MvPolynomial.C t.1 *
        (t.2.map fun l => MvPolynomial.X (j, some l.succ)).prod).sum := by
  simp only [freshTerms, List.map_map, Function.comp_def]
  rfl

variable {raw : ByteArray} {widths : Fin 5 → ℕ}

theorem freshValue_eq (r : Registered) (a : Argument raw widths)
    (d : Draws) (g : Fin 2) :
    freshValue (freshTerms r) (freshKnown r d) a.named d g =
      IVC.DirectFresh.terminal (r.batches g) (a.result r d g) a.named := by
  simp only [freshValue, List.sum_ofFn, IVC.DirectFresh.terminal, Pieces.V2.Linked.Argument.result,
    DirectBatch.combination, map_mul, map_sum, MvPolynomial.eval_X, MvPolynomial.eval_C,
    map_add, MvPolynomial.eval_rename, Function.comp_def, Option.elim_none, Option.elim_some]
  apply congrArg (_ * ·)
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [lane_eq r g j, ccs_eq r g j]
  simp only [runValue, map_list_sum, map_list_prod, List.map_map, Function.comp_def,
    map_mul, map_sub, map_pow, map_one, MvPolynomial.eval_X, MvPolynomial.eval_C,
    Option.elim_none, Option.elim_some, add_zero, freshKnown_run]
  rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.freshValue
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.freshKnown_run
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.freshValue_eq

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native
