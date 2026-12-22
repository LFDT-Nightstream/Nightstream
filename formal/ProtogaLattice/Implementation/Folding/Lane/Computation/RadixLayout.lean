import ProtogaLattice.Implementation.Folding.Lane.Computation.Layout
import ProtogaLattice.Proofs.Folding.Lane.RadixLayout

/-!
# Executable balanced span weights, encoding and decoding for a variable radix
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.Protocols

variable {q N : ℕ} [Fact q.Prime] [NeZero N] {ℓz m : ℕ}

local notation "crT" => negaCoeffRep q N

namespace LaneLayoutC

variable (L : LaneLayoutC ℓz m N) (radix : ℕ)

def weightAtBase (c : Fin ℓz → Bool) (k : Fin m) (t : Fin N) : Fin q :=
  sumFin fun i : Fin (L.span.width c) =>
    if L.span.lane ⟨c, i⟩ = (k, t) then Fin.ofNat q (radix ^ (i : ℕ)) else 0

def weightCBase (c : Fin (2 ^ ℓz)) (k : Fin m) (t : Fin N) : Fin q :=
  L.weightAtBase radix ((binEquiv ℓz).symm c) k t

omit [NeZero N] in
theorem toZ_weightCBase (c : Fin ℓz → Bool) (k : Fin m) (t : Fin N) :
    toZ (L.weightCBase radix (q := q) (binEquiv ℓz c) k t) = L.span.toLayoutBase radix q c k t := by
  rw [weightCBase, Equiv.symm_apply_apply, weightAtBase, toZ_sumFin, SpanLayout.toLayoutBase]
  refine sum_congr rfl fun i _ => ?_
  split_ifs
  · rw [toZ_ofNat]
    push_cast
    rfl
  · rw [toZ_zero]

def decodeAtBase (w : Fin m → RqC q N) (c : Fin ℓz → Bool) : Fin q :=
  if c = (fun _ => false) then 1 else
    sumFin fun i : Fin (L.span.width c) =>
      Fin.ofNat q (radix ^ (i : ℕ)) * (w (L.span.lane ⟨c, i⟩).1).coeff (L.span.lane ⟨c, i⟩).2

def decodeLaneCBase (w : Fin m → RqC q N) (c : Fin (2 ^ ℓz)) : Fin q :=
  L.decodeAtBase radix w ((binEquiv ℓz).symm c)

theorem toZ_decodeLaneCBase (w : Fin m → RqC q N) (c : Fin ℓz → Bool) :
    toZ (L.decodeLaneCBase radix w (binEquiv ℓz c)) =
      decodeLane crT (L.span.toLayoutBase radix q) (fun k => RqC.toRq (w k)) c := by
  rw [decodeLaneCBase, Equiv.symm_apply_apply, decodeAtBase]
  by_cases hc : c = fun _ => false
  · rw [ite_eq_left hc, toZ_one, hc, decodeLane_zero]
  · rw [ite_eq_right hc, L.span.decodeLane_span_base crT radix _ hc, toZ_sumFin]
    refine sum_congr rfl fun i _ => ?_
    rw [toZ_mul, toZ_ofNat, coeff_rep_toRq]
    push_cast
    rfl

def encodeLaneCBase (z : Fin (2 ^ ℓz) → Fin q) (k : Fin m) : RqC q N :=
  RqC.ofFn fun t => match L.owner k t with
    | some (c, i) => ofInt (balDigit radix (radix / 2) (L.span.width c) (centre (z (binEquiv ℓz c))) i)
    | none => 0

omit [NeZero N] in
theorem coeff_encodeLaneCBase_lane (z : Fin (2 ^ ℓz) → Fin q)
    (x : Σ c : Fin ℓz → Bool, Fin (L.span.width c)) :
    (L.encodeLaneCBase radix z (L.span.lane x).1).coeff (L.span.lane x).2 =
      ofInt (balDigit radix (radix / 2) (L.span.width x.1) (centre (z (binEquiv ℓz x.1))) x.2) := by
  rw [encodeLaneCBase, RqC.coeff_ofFn, L.owner_lane]

omit [NeZero N] in
theorem decodeLaneCBase_encodeLaneCBase (z : Fin (2 ^ ℓz) → Fin q) (c : Fin ℓz → Bool)
    (hc : c ≠ fun _ => false) (hw : 1 ≤ L.span.width c) :
    L.decodeLaneCBase radix (L.encodeLaneCBase radix z) (binEquiv ℓz c) = z (binEquiv ℓz c) := by
  apply toZ_injective
  rw [decodeLaneCBase, Equiv.symm_apply_apply, decodeAtBase, ite_eq_right hc, toZ_sumFin]
  simp only [toZ_mul, toZ_ofNat, L.coeff_encodeLaneCBase_lane radix z ⟨c, _⟩, toZ_ofInt]
  obtain ⟨s, hs⟩ : ∃ s, L.span.width c = s + 1 := ⟨L.span.width c - 1, by omega⟩
  have key : ∀ n (hn : n = s + 1), ∑ i : Fin n, ((radix ^ (i : ℕ) : ℕ) : ZMod q) *
      ((balDigit radix (radix / 2) n (centre (z (binEquiv ℓz c))) i : ℤ) : ZMod q) =
      ((centre (z (binEquiv ℓz c)) : ℤ) : ZMod q) := fun n hn => by
    subst hn
    conv_rhs => rw [← sum_balDigit radix (radix / 2) s (centre (z (binEquiv ℓz c)))]
    push_cast
    rfl
  rw [key _ hs, centre_eq_valMinAbs, ZMod.coe_valMinAbs]

omit [NeZero N] in
theorem infNorm_encodeLaneCBase_le (hr : 0 < radix) (z : Fin (2 ^ ℓz) → Fin q)
    (hfit : ∀ c, 1 ≤ L.span.width c →
      |centre (z (binEquiv ℓz c))| ≤ balReach radix (radix / 2) (L.span.width c)) (k : Fin m) :
    RqC.infNorm (L.encodeLaneCBase radix z k) ≤ radix / 2 := by
  rw [RqC.infNorm_eq]
  refine Finset.sup_le fun t _ => ?_
  rw [encodeLaneCBase, RqC.zcoeff_ofFn]
  beta_reduce
  split
  · rename_i c i _
    rw [toZ_ofInt]
    refine (cabs_intCast_le _).trans ?_
    have h : |balDigit radix (radix / 2) (L.span.width c) (centre (z (binEquiv ℓz c))) i| ≤ ((radix / 2 : ℕ) : ℤ) := by
      rcases Nat.eq_zero_or_pos (L.span.width c) with h0 | hpos
      · rw [h0]
        simp [balDigit, balDigits]; omega
      · exact abs_balDigit_le hr (by omega) (hfit c hpos) i
    rw [← Int.natCast_natAbs] at h
    exact_mod_cast h
  · rw [toZ_zero, cabs_zero]
    exact Nat.zero_le _

open ProtogaLattice.Relations in
open scoped Matrix in
theorem encodeLaneCBase_fresh {B κ ℓn s : ℕ} (hr : radix = 2 * B + 1)
    (A : Matrix (Fin κ) (Fin m) (NegaQ q N)) (cs : FieldCCS (ZMod q) ℓn ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q) (z : Fin (2 ^ ℓz) → Fin q)
    (one : toZ (z (binEquiv ℓz fun _ => false)) = 1)
    (publicCols : ∀ c ∈ P, toZ (z (binEquiv ℓz c)) = x c)
    (privateCols : ∀ c, c ∉ P → c ≠ (fun _ => false) → 1 ≤ L.span.width c)
    (fit : ∀ c, 1 ≤ L.span.width c → |centre (z (binEquiv ℓz c))| ≤ balReach radix B (L.span.width c))
    (sat : cs.Sat (fun c => toZ (z (binEquiv ℓz c)))) :
    let w := fun k => RqC.toRq (L.encodeLaneCBase radix z k)
    CCSFreshRelLane crT (negaNorm q N) A (L.span.toLayoutBase radix q) cs P x B (A *ᵥ w) w := by
  intro w
  refine ⟨rfl, (negaNorm q N).vecNorm_le_iff.mpr fun k => ?_, ?_⟩
  · have half : radix / 2 = B := by omega
    have bound := L.infNorm_encodeLaneCBase_le radix (by omega) z (by rw [half]; exact fit) k
    rw [half, RqC.infNorm_eq_negaInfNorm] at bound
    exact bound
  · have decoded : pubSubst P x (decodeLane crT (L.span.toLayoutBase radix q) w) =
        fun c => toZ (z (binEquiv ℓz c)) := by
      funext c
      unfold pubSubst
      split_ifs with hc
      · exact (publicCols c hc).symm
      · by_cases zero : c = fun _ => false
        · rw [zero, decodeLane_zero, one]
        · unfold w
          rw [← L.toZ_decodeLaneCBase, L.decodeLaneCBase_encodeLaneCBase radix z c zero
            (privateCols c hc zero)]
    rw [decoded]
    exact sat

omit [NeZero N] in
theorem weightAtBase_three : L.weightAtBase (q := q) 3 = L.weightAt := rfl

omit [NeZero N] in
theorem weightCBase_three : L.weightCBase (q := q) 3 = L.weightC := rfl

omit [NeZero N] in
theorem decodeAtBase_three : L.decodeAtBase (q := q) 3 = L.decodeAt := rfl

omit [NeZero N] in
theorem encodeLaneCBase_three : L.encodeLaneCBase (q := q) 3 = L.encodeLaneC := rfl

end LaneLayoutC
end ProtogaLattice.Exec
