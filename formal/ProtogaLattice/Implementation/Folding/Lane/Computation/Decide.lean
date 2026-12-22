import ProtogaLattice.Implementation.Folding.Lane.Computation.Prover
import ProtogaLattice.Implementation.Folding.Stack.Computation.Acc
import ProtogaLattice.Implementation.Folding.Merged.Computation.Prover
import ProtogaLattice.Foundations.Ring.Rq.Ajtai

/-!
# DR-030: the accumulator's relation on the lane cube, decided

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, section 2. The spec is
`Spec.Folding.Lane.Acc`'s `LaneAccRel`, at the instance of `Implementation.Folding.Lane.Computation.Verifier`.

* `laneRowsC` are the stacked claim rows at the accumulator's carried point, coordinate `c` of
  `∑_l G_l · X_l(u, w) − Ŷ` with `G` from the generators and `X_l` the claims `laneValC`
  (`toRq_laneRowsC`).
* `laneDecide`: the opening `A w = cm`, the equation `∑_a pow_a(β) row_a(u, Ŷ, w) = e` and
  `‖w‖_∞ ≤ bound`. `laneDecide_iff`: it accepts exactly the accumulators in `LaneAccRel` with that
  bound, for the key read over `R_q`.
* `laneInitAcc`: every entry `0`. With the witness `0` it is in the relation with bound `0`
  (`laneInitAcc_valid`), so the final check accepts it (`laneDecide_init`).
-/

namespace ProtogaLattice.Exec

variable (radix : ℕ)

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix

variable {q r N M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-- The ring twist of `X^N + 1` (`Protocols.negaRingTwist`). -/
local notation "rtT" => negaRingTwist q N

def laneRowsCBase (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    Fin 2 → RqC q N :=
  withTab (laneValCBase radix L cs a.r a.u w) fun X =>
  stackClaimC bits (laneCfOfC idx (fun j => a.r (Fin.castAdd ℓ₁ j)) a.μ0 a.K) a.lam
    (claimOf X) - a.Y

/-- The stacked claim rows at the carried point of the accumulator `a`, for the witness `w` and
the private CCS of `cs`: coordinate `c` of `∑_l G_l · X_l(u, w) − Ŷ`, with
`G = stackCfC bits (laneCfOfC idx r_lo μ_0 K) λ⃗` and the claims `laneValC`, tabulated once. -/
def laneRowsC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    Fin 2 → RqC q N :=
  withTab (laneValC L cs a.r a.u w) fun X =>
  stackClaimC bits (laneCfOfC idx (fun j => a.r (Fin.castAdd ℓ₁ j)) a.μ0 a.K) a.lam
    (claimOf X) - a.Y

theorem laneRowsCBase_three :
    laneRowsCBase (q := q) (r := r) (N := N) (M := M) (κ := κ) (ℓ₀ := ℓ₀)
      (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s) (ℓ₂ := ℓ₂) (t := t) 3 = laneRowsC := rfl

theorem toRq_laneRowsCBase (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N)
    (c : Fin 2) :
    RqC.toRq (laneRowsCBase radix L idx bits cs a w c) =
      laneStackRow bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase radix q) (cs.toSpec.priv cs.pubSet)
        (toLaneAcc idx bits a).r (toLaneAcc idx bits a).G c (toLaneAcc idx bits a).u
        (toLaneAcc idx bits a).Y fun j => RqC.toRq (w j) := by
  have h := congrFun (stackClaimC_eq bits (laneCfOfC idx (fun j => a.r (Fin.castAdd ℓ₁ j)) a.μ0 a.K)
    a.lam (claimOf (laneValCBase radix L cs a.r a.u w))) c
  beta_reduce at h
  rw [laneRowsCBase, withTab, Pi.sub_apply, RqC.toRq_sub, h, laneCfOfC_eq, stackClaim,
    Finset.sum_apply, laneStackRow]
  simp only [claimOf, toRq_laneValCBase]
  rfl

/-- Read over `R_q`, the executable rows are DR-030's `laneStackRow` of the private CCS, at the
accumulator read over `R_q`. -/
theorem toRq_laneRowsC (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N)
    (c : Fin 2) :
    RqC.toRq (laneRowsC L idx bits cs a w c) =
      laneStackRow bF rtT (binEquiv ℓ₁) (L.span.toLayout q) (cs.toSpec.priv cs.pubSet)
        (toLaneAcc idx bits a).r (toLaneAcc idx bits a).G c (toLaneAcc idx bits a).u
        (toLaneAcc idx bits a).Y fun j => RqC.toRq (w j) :=
  toRq_laneRowsCBase 3 L idx bits cs a w c

def laneDecideBase (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (bound : ℕ)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N) : Bool :=
  decide (A *ᵥ w = a.cm) &&
    (withTab (laneRowsCBase radix L idx bits cs a w) fun rows =>
      decide (∑ c : Fin 2, pow a.β c * rows c = a.e)) &&
    (List.finRange (2 ^ ℓ₁)).all fun j => decide (RqC.infNorm (w j) ≤ bound)

/-- The final check: the opening `A w = cm`, the equation `∑_a pow_a(β) row_a(u, Ŷ, w) = e` over
the private CCS's stacked claim rows at the carried point, and `‖w‖_∞ ≤ bound`. -/
def laneDecide (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (bound : ℕ)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N) : Bool :=
  decide (A *ᵥ w = a.cm) &&
    (withTab (laneRowsC L idx bits cs a w) fun rows =>
      decide (∑ c : Fin 2, pow a.β c * rows c = a.e)) &&
    (List.finRange (2 ^ ℓ₁)).all fun j => decide (RqC.infNorm (w j) ≤ bound)

theorem laneDecideBase_three :
    laneDecideBase (q := q) (r := r) (N := N) (M := M) (κ := κ) (ℓ₀ := ℓ₀)
      (ℓ₁ := ℓ₁) (ℓz := ℓz) (s := s) (ℓ₂ := ℓ₂) (t := t) 3 = laneDecide := rfl

theorem laneDecideBase_iff (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (bound : ℕ)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    laneDecideBase radix L idx bits cs A bound a w = true ↔
      LaneAccRel bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase radix q) (negaNorm q N) (A.map RqC.toRq)
        (cs.toSpec.priv cs.pubSet) bound (toLaneAcc idx bits a) fun j => RqC.toRq (w j) := by
  have hA : A *ᵥ w = a.cm ↔
      A.map RqC.toRq *ᵥ (fun j => RqC.toRq (w j)) = (toLaneAcc idx bits a).cm := by
    refine ⟨fun h => funext fun i => ?_, fun h => funext fun i => RqC.toRq_injective ?_⟩
    · rw [← RqC.toRq_commit, RqC.commit_eq_mulVec, h]
      rfl
    · rw [← RqC.commit_eq_mulVec, RqC.toRq_commit, h]
      rfl
  have he : ∑ c : Fin 2, pow a.β c * laneRowsCBase radix L idx bits cs a w c = a.e ↔
      ∑ c : Fin 2, pow (toLaneAcc idx bits a).β c *
        laneStackRow bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase radix q) (cs.toSpec.priv cs.pubSet)
          (toLaneAcc idx bits a).r (toLaneAcc idx bits a).G c (toLaneAcc idx bits a).u
          (toLaneAcc idx bits a).Y (fun j => RqC.toRq (w j)) = (toLaneAcc idx bits a).e := by
    rw [← RqC.toRq_injective.eq_iff, ← RqC.equivRq_apply, map_sum]
    simp only [map_mul, RqC.equivRq_apply, toRq_pow, toRq_laneRowsCBase]
    rfl
  have hn : ((List.finRange (2 ^ ℓ₁)).all fun j => decide (RqC.infNorm (w j) ≤ bound)) = true ↔
      (negaNorm q N).vecNorm (fun j => RqC.toRq (w j)) ≤ bound := by
    rw [List.all_eq_true, (negaNorm q N).vecNorm_le_iff]
    simp only [List.mem_finRange, true_implies, decide_eq_true_eq, negaNorm_norm,
      RqC.infNorm_eq_negaInfNorm]
  rw [laneDecideBase, withTab, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_iff,
    decide_eq_true_iff, hA, he, hn, LaneAccRel]
  tauto

/-- The final check accepts exactly the accumulators in DR-030's relation at their carried point
with that bound, for the key read over `R_q`. -/
theorem laneDecide_iff (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) (bound : ℕ)
    (a : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) (w : Fin (2 ^ ℓ₁) → RqC q N) :
    laneDecide L idx bits cs A bound a w = true ↔
      LaneAccRel bF rtT (binEquiv ℓ₁) (L.span.toLayout q) (negaNorm q N) (A.map RqC.toRq)
        (cs.toSpec.priv cs.pubSet) bound (toLaneAcc idx bits a) fun j => RqC.toRq (w j) :=
  laneDecideBase_iff 3 L idx bits cs A bound a w

/-- The starting accumulator: every entry `0`. -/
def laneInitAcc : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N :=
  ⟨0, 0, 0, 0, 0, 0, 0, 0, 0⟩

theorem laneInitAcc_validBase (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) :
    LaneAccRel bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase radix q) (negaNorm q N) (A.map RqC.toRq)
      (cs.toSpec.priv cs.pubSet) 0
      (toLaneAcc idx bits (laneInitAcc : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N))
      fun j => RqC.toRq ((0 : Fin (2 ^ ℓ₁) → RqC q N) j) := by
  have h : toLaneAcc idx bits (laneInitAcc : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) =
      ⟨0, 0, stackCf bits (laneCfOf idx 0 0 0) 0, 0, 0, 0, 0⟩ := by
    simp only [toLaneAcc, laneInitAcc, Pi.zero_apply, RqC.toRq_zero]
    rfl
  have hw : (fun j => RqC.toRq ((0 : Fin (2 ^ ℓ₁) → RqC q N) j)) = 0 :=
    funext fun _ => RqC.toRq_zero
  rw [h, hw]
  exact laneAccRel_zero bF rtT (binEquiv ℓ₁) _ (negaNorm q N) _ _ 0 0 _

/-- The starting accumulator with the witness `0` is in DR-030's relation with bound `0`. -/
theorem laneInitAcc_valid (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) :
    LaneAccRel bF rtT (binEquiv ℓ₁) (L.span.toLayout q) (negaNorm q N) (A.map RqC.toRq)
      (cs.toSpec.priv cs.pubSet) 0
      (toLaneAcc idx bits (laneInitAcc : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N))
      fun j => RqC.toRq ((0 : Fin (2 ^ ℓ₁) → RqC q N) j) :=
  laneInitAcc_validBase 3 L idx bits cs A

theorem laneDecide_initBase (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) :
    laneDecideBase radix L idx bits cs A 0
      (laneInitAcc : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) 0 = true :=
  (laneDecideBase_iff radix L idx bits cs A 0 _ 0).mpr (laneInitAcc_validBase radix L idx bits cs A)

/-- The final check accepts the starting accumulator with the witness `0` at bound `0`. -/
theorem laneDecide_init (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) :
    laneDecide L idx bits cs A 0
      (laneInitAcc : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) 0 = true :=
  laneDecide_initBase 3 L idx bits cs A

end ProtogaLattice.Exec
