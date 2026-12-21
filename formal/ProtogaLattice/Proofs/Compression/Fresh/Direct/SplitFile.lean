import ProtogaLattice.Proofs.Compression.Fresh.Direct.Producer
import ProtogaLattice.Proofs.Compression.Fresh.Direct.ScalarRounds

/-! # Substituting split gate evaluation in the registered kind-17 file -/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Compression.Lib

namespace Split

variable {E : Type} [Field E] {m n : ℕ}
  (lane : Fin m → Bool) (T : Fin m × Option (Fin 5) → ℕ → E)
  (α : Fin n → E) (γ β : E)

/-- The type of the challenge prefix rules out reading the current or future draws. -/
def prover (plan : Fin m → Schedule := fun _ => {}) : SumcheckProverC E n :=
  fun _ pre => round lane T α γ β (List.ofFn pre) plan

theorem prover_messages (draws : Fin n → E) (plan : Fin m → Schedule) (i : Fin n) (j : Fin 9) :
    ((prover lane T α γ β plan).msgs draws i).coeff j.val =
      coefficients (messages lane T α γ β draws plan) i j := by
  change (round lane T α γ β (List.ofFn (Fin.take i.val i.isLt.le draws)) plan).coeff j.val = _
  rw [Lane.CompressedArgument.ofFn_take draws i]
  unfold coefficients
  rw [messages, Vector.getElem_ofFn, message, Vector.getElem_ofFn]
  have flags : (fun k : Fin m => (Vector.ofFn plan)[k.val]) = plan := by
    funext k
    rw [Vector.getElem_ofFn]
  rw [flags]

def quotient (point : List E) (plan : Fin m → Schedule) : UPoly E :=
  let coords := List.ofFn α
  interpolate (samples lane T γ β point (coords.take point.length) (coords.drop (point.length + 1))
    (fun j => (plan j).after point.length))

/-- The seven nonconstant coefficients sent for a fresh round. -/
def tail (point : List E) (plan : Fin m → Schedule := fun _ => {}) : Vector E 7 :=
  let q := quotient lane T α γ β point plan
  Vector.ofFn fun i : Fin 7 => q.coeff (i.val + 1)

end Split

open Lane Lane.CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

namespace Joint.Registered

open RegisteredLanes

variable {draws : ℕ} (r : Registered draws) (g : Fin r.groups) (W : ℕ → ZMod Params.v1Modulus)

def plan : Fin (r.split.m g) → Split.Schedule :=
  if r.split.n g ≤ 25 then powerSchedule r.circuits r.split g else fun _ => {}

theorem plan_valid : (r.batches g).InitialSchedule (r.laneFlags g) (r.columns g W) (r.plan g) := by
  by_cases size : r.split.n g ≤ 25
  · simp only [plan, ite_eq_left size]
    exact powerSchedule_valid r.circuits r.profile r.header r.split g
      (packed_of_bounds _ _ r.packed) size W
  · simp only [plan, ite_eq_right size]
    exact DirectBatch.initial_dense _ _ _

theorem split_quotient_eq (α : Fin (r.split.n g) → E) (γ β : E)
    (point : List E) (short : point.length < r.split.n g) :
    (Split.quotient (r.laneFlags g) (r.columns g W) α γ β point (r.plan g)).toPoly =
      (Reference.atPrefix (r.laneFlags g) (r.columns g W) α γ β point).toPoly := by
  let pre := (List.ofFn α).take point.length
  let suffix := (List.ofFn α).drop (point.length+1)
  let plan := fun j => (r.plan g j).after point.length
  let B := r.batches g
  let T := r.columns g W
  let lanes := r.laneFlags g
  have valid : B.ValidSchedule lanes T point suffix plan := by
    apply DirectBatch.schedule_after _ _ _ _ _ _ (r.plan_valid g W)
    change r.split.n g - 1 = _
    simp only [suffix,List.length_drop,List.length_ofFn]
    omega
  have shape : B.PowerRows lanes := batch_powerRows r.circuits r.profile r.header r.split g (r.terms g)
  have eq : (Reference.atPrefix lanes T α γ β point).toPoly = B.quotient T γ β point pre suffix :=
    Reference.quotient_eq B lanes T shape γ β point pre suffix
  change (Split.interpolate (Split.samples lanes T γ β point pre suffix plan)).toPoly = _
  erw [Split.interpolate_eq _ _ (B.samples_eq lanes T γ β point pre suffix plan),eq]
  refine (Lagrange.eq_interpolate_of_eval_eq _ (natCast_injOn_fq2 (by decide)) ?_ (fun i _ =>
    (B.splitSample_eq lanes T shape γ β point pre suffix plan valid i).symm)).symm
  rw [card_range]
  refine degree_le_natDegree.trans_lt ?_
  exact_mod_cast Nat.lt_succ_of_le (B.quotient_degree lanes T shape γ β point pre suffix)

/-- At valid prefixes the sparse sender computes the seven transmitted coefficients. -/
def splitSend (T : ∀ i, Fin (r.split.m i) × Option (Fin 5) → ℕ → E) : r.Sender :=
  fun i α γ β point =>
    if point.length < r.split.n i then
      (Split.tail (r.laneFlags i) (T i) α γ β point (r.plan i)).get
    else r.send T i α γ β point

theorem splitSend_eq :
    r.splitSend (fun i => r.columns i W) = r.send (fun i => r.columns i W) := by
  funext i α γ β point
  unfold splitSend
  split
  · rename_i short
    funext j
    have eq := congrArg (fun p : Polynomial E => p.coeff (j.val+1))
      (r.split_quotient_eq i W α γ β point short)
    simp only [UPoly.coeff_toPoly] at eq
    change (Split.tail (r.laneFlags i) (r.columns i W) α γ β point (r.plan i))[j.val] = _
    simp only [Split.tail,Vector.getElem_ofFn]
    exact eq
  · rfl

theorem split_file {bytes : ℕ} {valid : Bytes → Bool}
    (file : DirectFile.File r.k (r.fileProfile bytes) valid) (fits : r.profile.wVars < Params.v1Modulus) :
    r.fileBy W file fits (r.splitSend (fun i => r.columns i W)) = r.withScalar W file fits := by
  rw [splitSend_eq]
  rfl

end Joint.Registered
end ProtogaLattice.Exec.IVC.DirectFresh
