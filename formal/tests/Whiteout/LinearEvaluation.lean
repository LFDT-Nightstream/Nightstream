import tests.Whiteout.LinearForms
import tests.Whiteout.LinearAux
import tests.Whiteout.LinearMatrix
import tests.Whiteout.LinearOuter

/-! # Equality of the optimized and padded Whiteout evaluation pairs -/

namespace Whiteout.LinearEvaluation
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearTensor `Whiteout.Tensor
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearRows `Whiteout.LinearRows
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearMatrix `Whiteout.LinearMatrix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearAux `Whiteout.LinearAux
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearForms `Whiteout.LinearForms
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearOuter `Whiteout.LinearOuter
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def spike (j : ℕ) (a : E) := delta (j,a)

private theorem spike_mle (eta : Chunk 15) (j : ℕ) (a : E) (hj : j < 32768) :
    mle (List.ofFn eta) (spike j a) = eqAt (List.ofFn eta) j * a := by
  rw [spike,delta_eq]
  exact ite_eq_left hj

private theorem zSignal (x : Instance) (z : Vec slices) :
    localZ x z = fun i =>
      spike 23073 (-ev (Instance.a x) (baseMap (Instance.c x) * lin x (0,z))) i +
      spike 23074 (variablePart x z (left x)) i +
      spike 23075 (variablePart x z (right x)) i - outer z i := by
  funext i
  simp only [localZ,spike,delta,outer]
  split_ifs <;> first | omega | simp

private theorem z_mle (x : Instance) (eta : Chunk 15) (z : Vec slices) :
    mle (List.ofFn eta) (localZ x z) =
      eqAt (List.ofFn eta) 23073 * -ev (Instance.a x) (baseMap (Instance.c x) * lin x (0,z)) +
      eqAt (List.ofFn eta) 23074 * variablePart x z (left x) +
      eqAt (List.ofFn eta) 23075 * variablePart x z (right x) -
      mle (List.ofFn eta) (outer z) := by
  rw [zSignal,mle_sub,mle_add,mle_add,spike_mle _ _ _ (by decide),
    spike_mle _ _ _ (by decide),spike_mle _ _ _ (by decide)]

private def zAt (x : Instance) (eta : Chunk 15) (p : List E) :=
  let a := Instance.a x
  let pt := List.ofFn (Instance.point x)
  let e := eqAt (List.ofFn eta)
  e 23073 * -ev a (baseMap (Instance.c x) * lambdaAt x p) +
  e 23074 * mle pt (fun i => ev a (operandsAt x p i).1) +
  e 23075 * mle pt (fun i => ev a (operandsAt x p i).2) - outerAt eta p

private theorem zAt_eq (x : Instance) (eta : Chunk 15) (p : List E) :
    zAt x eta p = weighted eta (fun k => localZ x (zPoint p k)) := by
  simp only [zAt,operands_eq,product_eq,lambda_ev,outerAt_eq,weighted,z_mle]
  simp only [contract,Finset.mul_sum,Finset.sum_add_distrib,Finset.sum_sub_distrib,
    mul_sub,mul_add,mul_neg,Finset.sum_neg_distrib,
    mul_left_comm (basis _) (eqAt _ _)]

private def nonMatrix (x : Instance) (eta : Chunk 15) (p q : List E) :=
  (zAt x eta p,auxAt x eta q)

private theorem nonMatrix_eq (x : Instance) (eta : Chunk 15) (p q : List E) :
    nonMatrix x eta p q = direct x eta p q :=
  Prod.ext (zAt_eq x eta p) (auxAt_eq x eta q)

-- akita-zk-verifier/src/completion/verifier.rs, eval_verifier_linear_weights.
private def optimized (x : Instance) (eta : Chunk 15) (p q : Chunk 21)
    (answers : Option (E × E)) :=
  answers.getD (shared x eta (List.ofFn p) (List.ofFn q)) +
    nonMatrix x eta (List.ofFn p) (List.ofFn q)

private theorem optimized_eq (x : Instance) (eta : Chunk 15) (p q : Chunk 21) :
    optimized x eta p q none = dense x eta p q := by
  rw [optimized,nonMatrix_eq,split_dense]
  rfl

private def scanned (x : Instance) (eta : Chunk 15) (p q : Chunk 21) (stream : Stream) :=
  scanPair stream (Instance.a x) eta (List.ofFn p) (List.ofFn q) +
    nonMatrix x eta (List.ofFn p) (List.ofFn q)

private theorem scanned_eq (x : Instance) (eta : Chunk 15) (p q : Chunk 21) (stream : Stream)
    (key : Realizes (Instance.setup x) stream) :
    scanned x eta p q stream = dense x eta p q := by
  rw [scanned,scan_shared _ _ _ _ _ key,nonMatrix_eq,split_dense]

private theorem answer_error (x : Instance) (eta : Chunk 15) (p q : Chunk 21) (answers : E × E) :
    optimized x eta p q (some answers) - dense x eta p q =
      answers - shared x eta (List.ofFn p) (List.ofFn q) := by
  rw [optimized,nonMatrix_eq,split_dense]
  exact add_sub_add_right_eq_sub ..

private theorem answers_iff (x : Instance) (eta : Chunk 15) (p q : Chunk 21) (answers : E × E) :
    optimized x eta p q (some answers) = dense x eta p q ↔
      answers = shared x eta (List.ofFn p) (List.ofFn q) := by
  rw [← sub_eq_zero,answer_error,sub_eq_zero]

end
end Whiteout.LinearEvaluation
