import ProtogaLattice.Proofs.History.Extraction.Fold.Leaf
import ProtogaLattice.Proofs.Folding.SlackFold.Count

/-! # Candidate openings and same-key discrepancies from accepted fold leaves -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

theorem three_openings {R : Type*} [CommRing R] {κ m : ℕ} {N : NormModel R}
    (Ch : ChallengeSet N) (A : Matrix (Fin κ) (Fin m) R) (B : ℕ)
    {u v : Fin κ → R} {x y z : R} {a b c : Fin m → R}
    (hx : x ∈ Ch.C) (hy : y ∈ Ch.C) (hz : z ∈ Ch.C)
    (ha : A *ᵥ a = u + x • v) (hb : A *ᵥ b = u + y • v) (hc : A *ᵥ c = u + z • v)
    (na : N.vecNorm a ≤ B) (nb : N.vecNorm b ≤ B) (nc : N.vecNorm c ≤ B) :
    let d := (x-y) • c + (y-z) • a + (z-x) • b
    d = 0 ∨ IsMSISSolution N A (6 * Ch.T * B) d := by
  intro d
  by_cases h : d = 0
  · exact Or.inl h
  refine Or.inr ⟨h, ?_, ?_⟩
  · dsimp only [d]
    rw [Matrix.mulVec_add, Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_smul,
      Matrix.mulVec_smul, ha, hb, hc]
    module
  · have h1 := vecNorm_smul_le_of_opNorm_le (Ch.opNorm_sub_le hx hy) c
    have h2 := vecNorm_smul_le_of_opNorm_le (Ch.opNorm_sub_le hy hz) a
    have h3 := vecNorm_smul_le_of_opNorm_le (Ch.opNorm_sub_le hz hx) b
    exact (vecNorm_add_le _ _).trans ((Nat.add_le_add_right (vecNorm_add_le _ _) _).trans (by
      nlinarith [h1.trans (Nat.mul_le_mul_left _ nc), h2.trans (Nat.mul_le_mul_left _ na),
        h3.trans (Nat.mul_le_mul_left _ nb)]))

theorem on_line {R V : Type*} [CommRing R] [AddCommGroup V] [Module R V]
    (x y z : R) (a b c : V) (unit : IsUnit (x-y)) :
    let v := Ring.inverse (x-y) • (a-b)
    (x-y) • c + (y-z) • a + (z-x) • b = 0 ↔ c = (a - x • v) + z • v := by
  intro v
  have cancel : (x-y) • v = a-b := by
    dsimp only [v]
    rw [smul_smul, Ring.mul_inverse_cancel _ unit, one_smul]
  have eqn : (x-y) • (c - ((a - x • v) + z • v)) = (x-y) • c + (y-z) • a + (z-x) • b := by
    rw [smul_sub, smul_add, smul_sub, smul_comm (x-y) x, smul_comm (x-y) z, cancel]
    module
  rw [← eqn, unit.smul_eq_zero, sub_eq_zero]

namespace HistoryFoldCollision

variable (a : Application) (seed : List UInt8)
local notation "R" => NegaQ Params.v1Modulus 64

noncomputable def discrepancy (f g h : FoldClaim (a.lane seed).types) : Fin (2^19) → R :=
  let ch := fun t => RqC.toRq ((a.lane seed).foldChallenge t)
  let w := fun (t : FoldClaim (a.lane seed).types) j => RqC.toRq (t.witness j)
  (ch f - ch g) • w h + (ch g - ch h) • w f + (ch h - ch f) • w g

theorem bounded_leaf (f : FoldClaim (a.lane seed).types) (ok : f.Accepted (a.scheme seed) (a.relation seed)) :
    ((a.lane seed).key.map RqC.toRq) *ᵥ (fun j => RqC.toRq (f.witness j)) =
      (fun i => RqC.toRq (f.running.cm i)) + RqC.toRq ((a.lane seed).foldChallenge f) • (fun i => RqC.toRq (f.fresh.1 i)) ∧
    (negaNorm Params.v1Modulus 64).vecNorm (fun j => RqC.toRq (f.witness j)) ≤ 16384 := by
  obtain ⟨eqn,small⟩ := accepted_leaf a seed f ok
  refine ⟨by simpa only [Fin.sum_univ_one, Fin.cons_zero, Fin.cons_succ] using eqn, small.trans ?_⟩
  change 8192 + (64 - (f.folds + 1)) * 128 ≤ 16384
  omega

noncomputable def interpolate {S : Type*} [CommRing S] {m : ℕ}
    (x y : S) (wx wy : Fin m → S) : (Fin m → S) × (Fin m → S) :=
  let fresh := Ring.inverse (x-y) • (wx-wy)
  (wx - x • fresh, fresh)

theorem interpolate_open {S : Type*} [CommRing S] {k m : ℕ} (A : Matrix (Fin k) (Fin m) S)
    {u v : Fin k → S} {x y : S} {wx wy : Fin m → S} (unit : IsUnit (x-y))
    (left : A *ᵥ wx = u + x • v) (right : A *ᵥ wy = u + y • v) :
    A *ᵥ (interpolate x y wx wy).1 = u ∧ A *ᵥ (interpolate x y wx wy).2 = v := by
  have second : A *ᵥ (interpolate x y wx wy).2 = v := by
    unfold interpolate
    rw [Matrix.mulVec_smul, Matrix.mulVec_sub, left, right, add_sub_add_left_eq_sub, ← sub_smul,
      smul_smul, Ring.inverse_mul_cancel _ unit, one_smul]
  refine ⟨?_,second⟩
  change A *ᵥ (wx - x • (interpolate x y wx wy).2) = u
  rw [Matrix.mulVec_sub, Matrix.mulVec_smul, left, second, add_sub_cancel_right]

noncomputable def candidates (f g : FoldClaim (a.lane seed).types) :
    (Fin (2^19) → R) × (Fin (2^19) → R) :=
  let x := RqC.toRq ((a.lane seed).foldChallenge f)
  let y := RqC.toRq ((a.lane seed).foldChallenge g)
  let wf := fun j => RqC.toRq (f.witness j)
  let wg := fun j => RqC.toRq (g.witness j)
  let fresh := Ring.inverse (x-y) • (wf-wg)
  (wf - x • fresh, fresh)

attribute [local irreducible] LaneIVC.foldChallenge Params.nega64ChallengeSet in
theorem candidates_open (f g : FoldClaim (a.lane seed).types)
    (hf : f.Accepted (a.scheme seed) (a.relation seed)) (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (running : g.running.cm = f.running.cm) (fresh : g.fresh.1 = f.fresh.1)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq ((a.lane seed).foldChallenge g)) :
    let pair := candidates a seed f g
    let A := (a.lane seed).key.map RqC.toRq
    A *ᵥ pair.1 = (fun i => RqC.toRq (f.running.cm i)) ∧ A *ᵥ pair.2 = (fun i => RqC.toRq (f.fresh.1 i)) := by
  obtain ⟨ef,_⟩ := bounded_leaf a seed f hf
  obtain ⟨eg,_⟩ := bounded_leaf a seed g hg
  rw [running,fresh] at eg
  have unit := Params.nega64ChallengeSet.isUnit_sub _ (challenge_mem a seed f) _ (challenge_mem a seed g) distinct
  exact interpolate_open _ unit ef eg


attribute [local irreducible] LaneIVC.foldChallenge Params.nega64ChallengeSet in
theorem consistent_iff (f g h : FoldClaim (a.lane seed).types)
    (distinct : RqC.toRq ((a.lane seed).foldChallenge f) ≠ RqC.toRq ((a.lane seed).foldChallenge g)) :
    discrepancy a seed f g h = 0 ↔ (fun j => RqC.toRq (h.witness j)) =
      (candidates a seed f g).1 + RqC.toRq ((a.lane seed).foldChallenge h) • (candidates a seed f g).2 :=
  on_line _ _ _ _ _ _ (Params.nega64ChallengeSet.isUnit_sub _ (challenge_mem a seed f)
    _ (challenge_mem a seed g) distinct)

theorem radius : 6 * Params.nega64ChallengeSet.T * 16384 ≤ Params.v1.chainMSIS := by
  change 6 * 128 * 16384 ≤ 16777216
  decide

attribute [local irreducible] LaneIVC.foldChallenge Params.nega64ChallengeSet in
set_option maxRecDepth 5000 in
/-- Three accepted leaves for a common pair of commitments either have zero discrepancy or
give a valid break for the same seeded key at the deployed chain bound. -/
theorem extracted_break (f g h : FoldClaim (a.lane seed).types)
    (hf : f.Accepted (a.scheme seed) (a.relation seed)) (hg : g.Accepted (a.scheme seed) (a.relation seed))
    (hh : h.Accepted (a.scheme seed) (a.relation seed)) (rg : g.running.cm = f.running.cm)
    (rh : h.running.cm = f.running.cm) (fg : g.fresh.1 = f.fresh.1) (fh : h.fresh.1 = f.fresh.1) :
    discrepancy a seed f g h = 0 ∨ f.Extracted (a.relation seed)
      (.inr (fun j => RqC.ofRq (discrepancy a seed f g h j))) := by
  obtain ⟨ef,nf⟩ := bounded_leaf a seed f hf
  obtain ⟨eg,ng⟩ := bounded_leaf a seed g hg
  obtain ⟨eh,nh⟩ := bounded_leaf a seed h hh
  rw [rg,fg] at eg
  rw [rh,fh] at eh
  rcases three_openings Params.nega64ChallengeSet ((a.lane seed).key.map RqC.toRq) 16384
    (challenge_mem a seed f) (challenge_mem a seed g) (challenge_mem a seed h)
    ef eg eh nf ng nh with equal | ⟨nz,ker,bound⟩
  · exact Or.inl equal
  · right
    change IsMSISSolution _ _ Params.v1.chainMSIS (fun j => RqC.toRq (RqC.ofRq _))
    simp only [RqC.toRq_ofRq]
    exact ⟨nz,ker,bound.trans radius⟩

end HistoryFoldCollision

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
