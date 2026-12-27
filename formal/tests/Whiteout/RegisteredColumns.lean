import tests.Whiteout.Registered

/-! # Public and private columns of the registered circuits -/

namespace Whiteout

open ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec ProtogaLattice.Math
open Fin.CommRing
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "E" => Fq2 Q 2

noncomputable section

structure PrivateLanes {draws : ℕ} (r : Joint.Registered draws) : Prop where
  active : ∀ c, r.split.hasLane c = true
  privateColumn : ∀ c col, r.profile.isLane c (binEquiv (r.circuits.cols c) col).val = true →
    col ≠ (fun _ => false) ∧ col ∉ (r.circuits.lane c).dk.cs.pubSet

namespace PrivateLanes

variable {draws : ℕ} {r : Joint.Registered draws}

theorem lane (h : PrivateLanes r) (g : Fin r.groups) (j : Fin (r.batches g).members) :
    (r.batches g).lane j = MvPolynomial.X (j, none) *
      (MvPolynomial.X (j, some 0) * (MvPolynomial.X (j, some 0) ^ 2 - 1)) := by
  exact ite_eq_left (h.active (r.split.run g j))

theorem ccs (h : PrivateLanes r) (g : Fin r.groups) (j : Fin (r.batches g).members) :
    (r.batches g).ccs j = MvPolynomial.X (j, some 1) * MvPolynomial.X (j, some 2) -
      MvPolynomial.X (j, some 3) + MvPolynomial.X (j, some 4) ^ 7 := by
  let c := r.split.run g j
  let terms : List (Fin Q × List (Fin 4)) :=
    [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]
  change (terms.map fun t => MvPolynomial.C (algebraMap (ZMod Q) E (toZ t.1)) *
    (t.2.map fun l => MvPolynomial.X (j, some (if r.split.hasLane c then l.succ else l.castSucc))).prod).sum = _
  simp [terms, h.active, toZ_one, toZ_neg]
  ring

private theorem known_zero {k groups : ℕ} (C : RegisteredLanes k) (P : DirectProfile C.lane)
    (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c)) (S : RegisteredLanes.Grouping k groups)
    (g : Fin groups) (j : Fin (S.m g)) (active : S.hasLane (S.run g j) = true)
    (privateColumn : ∀ col, P.isLane (S.run g j) (binEquiv (C.cols (S.run g j)) col).val = true →
      col ≠ (fun _ => false) ∧ col ∉ (C.lane (S.run g j)).dk.cs.pubSet) :
    (RegisteredLanes.batch C P hdr S g).known (j, some 0) = fun _ => 0 := by
  let c := S.run g j
  funext i
  let pick := fun (col : Fin (C.cols c) → Bool) =>
    if P.isLane c i ∧ (binEquiv _ col).val = i then (1 : E) else 0
  let shift := fun (col : Fin (C.cols c) → Bool) =>
    algebraMap (ZMod Q) E (toZ (P.directZ (fun _ => 0) c (hdr c).state (binEquiv _ col)))
  change (∑ col : Fin (C.cols c) → Bool,
      (if S.hasLane c then Fin.cons (α := fun _ : Fin 5 => (Fin (C.cols c) → Bool) → E)
        pick _ else _) (0 : Fin 5) col *
        shift col) = 0
  refine Finset.sum_eq_zero fun col _ => ?_
  rw [ite_eq_left active, Fin.cons_zero]
  unfold pick
  split_ifs with used
  · obtain ⟨nz, priv⟩ := privateColumn col (used.2.symm ▸ used.1)
    simp [shift, DirectProfile.directZ, c, nz, priv, ProtogaLattice.Exec.toZ]
  · exact zero_mul _

theorem noShift (h : PrivateLanes r) (g : Fin r.groups) (j : Fin (r.batches g).members) :
    (r.batches g).known (j, some 0) = fun _ => 0 :=
  known_zero r.circuits r.profile r.header r.split g j (h.active _) (h.privateColumn _)

end PrivateLanes

def publicTable {draws : ℕ} (r : Joint.Registered draws)
    (c : Fin r.k) (e : Option (Fin 5)) : ℕ → E :=
  (r.batches (r.split.group c)).known (r.split.localIndex c, e)

theorem publicTable_run {draws : ℕ} (r : Joint.Registered draws)
    (g : Fin r.groups) (j : Fin (r.batches g).members) (e : Option (Fin 5)) :
    publicTable r ((r.batches g).run j) e = (r.batches g).known (j, e) := by
  funext i
  cases e <;> simp only [publicTable, Joint.Registered.batches, RegisteredLanes.batch,
    Option.elim_none, Option.elim_some] <;> rw [r.split.covers]
end
end Whiteout
