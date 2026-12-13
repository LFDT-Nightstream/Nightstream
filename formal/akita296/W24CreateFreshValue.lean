import W24Factored

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open Exec
open Exec.Memory (fieldModulus)
open Exec.IVC.DirectFresh Exec.IVC.DirectFresh.ThreeRunCreate
open Compression.Lib Math
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2

/-- Evaluate one run with the lane mask at `none`, the lane at index zero and
the four matrix evaluations at successor indices. -/
def runValue (terms : List (E × List (Fin 4))) (known : Option (Fin 5) → E)
    (named : Fin 5 → E) (γ : E) : E :=
  let z := known (some 0) + named 0
  let matrix := fun l : Fin 4 => known (some l.succ) + named l.succ
  known none * (z * (z ^ 2 - 1)) + γ *
    (terms.map fun t => t.1 * (t.2.map matrix).prod).sum

/-- `compress/claim.rs::batched_fresh_value` for Small. Supply the lane mask at `none`,
the known lane contribution at `some 0`, and known matrix contributions at `some l.succ`. -/
def freshValue (terms : Fin 3 → List (E × List (Fin 4)))
    (known : Fin 3 → Option (Fin 5) → E) (named : Fin 3 → Fin 5 → E)
    (d : DirectBytes.Draws) (g : Fin 2) : E :=
  eqEval (List.ofFn (d.alpha g)) (List.ofFn (d.fresh g)) *
    (List.ofFn fun j : Fin (small512.m g) =>
      let c := small512.run g j
      d.beta g ^ j.val * runValue (terms c) (known c) (named c) (d.gamma g)).sum

noncomputable def freshTerms (r : Early.ApplicationRows) (c : Fin 3) : List (E × List (Fin 4)) :=
  (lanes r.frame c).dk.cs.terms.map fun t => (algebraMap (ZMod fieldModulus) E (toZ t.1), t.2)

noncomputable def freshKnown (r : Early.ApplicationRows) (d : DirectBytes.Draws)
    (c : Fin 3) (e : Option (Fin 5)) : E :=
  let g := small512.group c
  mle (List.ofFn (d.fresh g)) ((r.batches g).known (small512.localIndex c, e))

theorem freshKnown_run (r : Early.ApplicationRows) (d : DirectBytes.Draws)
    (g : Fin 2) (j : Fin (small512.m g)) (e : Option (Fin 5)) :
    freshKnown r d (small512.run g j) e =
      mle (List.ofFn (d.fresh g)) ((r.batches g).known (j, e)) := by
  fin_cases g <;> fin_cases j <;> rfl

private theorem lane_eq (r : Early.ApplicationRows) (g : Fin 2) (j : Fin (r.batches g).members) :
    (r.batches g).lane j =
      let z := MvPolynomial.X (j, some (0 : Fin 5))
      MvPolynomial.X (j, none) * (z * (z ^ 2 - 1)) := rfl

private theorem ccs_eq (r : Early.ApplicationRows) (g : Fin 2) (j : Fin (r.batches g).members) :
    (r.batches g).ccs j =
      ((freshTerms r (small512.run g j)).map fun t => MvPolynomial.C t.1 *
        (t.2.map fun l => MvPolynomial.X (j, some l.succ)).prod).sum := by
  simp only [freshTerms, List.map_map, Function.comp_def]
  rfl

variable {raw : ByteArray} {widths : DirectBytes.Widths} {tails : Factored.Tails}

theorem freshValue_eq (r : Early.ApplicationRows) (a : Factored.Argument raw widths tails)
    (d : DirectBytes.Draws) (g : Fin 2) :
    freshValue (freshTerms r) (freshKnown r d) a.named d g =
      IVC.DirectFresh.terminal (r.batches g) (a.result r d g) a.named := by
  simp only [freshValue, List.sum_ofFn, IVC.DirectFresh.terminal, Factored.Argument.result,
    DirectBatch.combination, map_mul, map_sum, MvPolynomial.eval_X, MvPolynomial.eval_C,
    map_add, MvPolynomial.eval_rename, Function.comp_def, Option.elim_none, Option.elim_some]
  apply congrArg (_ * ·)
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [lane_eq r g j, ccs_eq r g j]
  simp only [runValue, map_list_sum, map_list_prod, List.map_map, Function.comp_def,
    map_mul, map_sub, map_pow, map_one, MvPolynomial.eval_X, MvPolynomial.eval_C,
    Option.elim_none, Option.elim_some, add_zero, freshKnown_run]
  rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.freshKnown_run
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.freshValue_eq

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native
