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

local notation "rtT" => negaRingTwist q N

variable {ℓn s : ℕ}

def entryCBase (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (y : Fin (2 ^ ℓn)) (k : Fin m) :
    RqC q N :=
  negaTwRC fun t => cs.mulVecC l (fun c => if c.val = 0 then 0 else L.weightCBase radix c k t) y

omit [NeZero N] in
theorem entryCBase_three : L.entryCBase (q := q) (ℓn := ℓn) (s := s) 3 = L.entryC := rfl

theorem toRq_entryCBase (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (y : Fin ℓn → Bool)
    (k : Fin m) :
    RqC.toRq (L.entryCBase radix cs l (binEquiv ℓn y) k) =
      laneEntry rtT (L.span.toLayoutBase radix q) cs.toSpec l y k := by
  rw [entryCBase, negaTwRC_eq, laneEntry, show (negaRingTwist q N).tw = negaTwR from rfl]
  congr 1
  funext t
  rw [FqCCS.toZ_mulVecC, FieldCCS.mulVec]
  refine sum_congr rfl fun c _ => ?_
  by_cases hc : c = fun _ => false
  · rw [ite_eq_left ((binEquiv_eq_zero_iff ℓz c).mpr hc), ite_eq_left hc, toZ_zero, mul_zero,
      zero_mul]
  · rw [ite_eq_right (fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)), ite_eq_right hc,
      L.toZ_weightCBase]

theorem toRq_entryC (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (y : Fin ℓn → Bool)
    (k : Fin m) :
    RqC.toRq (L.entryC cs l (binEquiv ℓn y) k) =
      laneEntry rtT (L.span.toLayout q) cs.toSpec l y k :=
  L.toRq_entryCBase 3 cs l y k

def rowValCBase (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (u : RqC q N) (w : Fin m → RqC q N)
    (y : Fin (2 ^ ℓn)) : RqC q N :=
  RqC.scale (cs.mulVecC l (fun c => if c.val = 0 then 1 else 0) y) u +
    ∑ k, L.entryCBase radix cs l y k * w k

theorem rowValCBase_three : L.rowValCBase (q := q) (ℓn := ℓn) (s := s) 3 = L.rowValC := rfl

theorem toRq_rowValCBase (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (u : RqC q N)
    (w : Fin m → RqC q N) (y : Fin ℓn → Bool) :
    RqC.toRq (L.rowValCBase radix cs l u w (binEquiv ℓn y)) =
      laneRowVal rtT (L.span.toLayoutBase radix q) cs.toSpec l (RqC.toRq u) (fun k => RqC.toRq (w k)) y := by
  have h0 : toZ (cs.mulVecC l (fun c => if c.val = 0 then 1 else 0) (binEquiv ℓn y)) =
      cs.toSpec.M l y fun _ => false := by
    rw [FqCCS.toZ_mulVecC, FieldCCS.mulVec, sum_eq_single (fun _ => false)
      (fun c _ hc => by rw [ite_eq_right (fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)),
        toZ_zero, mul_zero]) (fun h => absurd (mem_univ _) h),
      ite_eq_left ((binEquiv_eq_zero_iff ℓz _).mpr rfl), toZ_one, mul_one]
  rw [rowValCBase, RqC.toRq_add, RqC.toRq_scale, h0, laneRowVal]
  congr 1
  rw [← RqC.equivRq_apply, map_sum]
  refine sum_congr rfl fun k _ => ?_
  rw [map_mul, RqC.equivRq_apply, RqC.equivRq_apply, toRq_entryCBase]

theorem toRq_rowValC (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (u : RqC q N)
    (w : Fin m → RqC q N) (y : Fin ℓn → Bool) :
    RqC.toRq (L.rowValC cs l u w (binEquiv ℓn y)) =
      laneRowVal rtT (L.span.toLayout q) cs.toSpec l (RqC.toRq u) (fun k => RqC.toRq (w k)) y :=
  L.toRq_rowValCBase 3 cs l u w y

def colValCBase (u : RqC q N) (w : Fin m → RqC q N) (c : Fin (2 ^ ℓz)) : RqC q N :=
  if c.val = 0 then u else ∑ k, negaTwRC (fun t => L.weightCBase radix c k t) * w k

theorem colValCBase_three : L.colValCBase (q := q) 3 = L.colValC := rfl

def colDigCBase (u : RqC q N) (w : Fin m → RqC q N) (c : Fin (2 ^ ℓz)) : RqC q N :=
  if c.val = 0 then u else
    ∑ i : Fin (L.span.width ((binEquiv ℓz).symm c)),
      RqC.scale (Fin.ofNat q (radix ^ (i : ℕ)))
        (negaTwRC (fun t => if t = (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2 then 1 else 0) *
          w (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1)

theorem colDigCBase_three : L.colDigCBase (q := q) 3 = L.colDigC := rfl

theorem colDigC_eqBase (u : RqC q N) (w : Fin m → RqC q N) : L.colDigCBase radix u w = L.colValCBase radix u w := by
  funext c
  by_cases hc : c.val = 0
  · rw [colDigCBase, colValCBase, ite_eq_left hc, ite_eq_left hc]
  rw [colDigCBase, colValCBase, ite_eq_right hc, ite_eq_right hc]
  simp only [weightCBase, weightAtBase]
  have h1 : ∀ k, negaTwRC (fun t => sumFin fun i : Fin (L.span.width ((binEquiv ℓz).symm c)) =>
      if L.span.lane ⟨(binEquiv ℓz).symm c, i⟩ = (k, t) then Fin.ofNat q (radix ^ (i : ℕ)) else 0) =
      ∑ i : Fin (L.span.width ((binEquiv ℓz).symm c)),
        if (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1 = k then
          RqC.scale (Fin.ofNat q (radix ^ (i : ℕ))) (negaTwRC fun t =>
            if t = (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2 then 1 else 0)
        else 0 := by
    intro k
    rw [negaTwRC_sumFin]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hk : (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).1 = k
    · rw [ite_eq_left hk, ← negaTwRC_mul]
      congr 1
      funext t
      by_cases ht : t = (L.span.lane ⟨(binEquiv ℓz).symm c, i⟩).2
      · rw [ite_eq_left (Prod.ext hk ht.symm), ite_eq_left ht, mul_one]
      · rw [ite_eq_right (fun h => ht (congrArg Prod.snd h).symm), ite_eq_right ht, mul_zero]
    · rw [ite_eq_right hk, show (fun t => if L.span.lane ⟨(binEquiv ℓz).symm c, i⟩ = (k, t) then
          Fin.ofNat q (radix ^ (i : ℕ)) else 0) = fun _ => 0 from
          funext fun t => ite_eq_right fun h => hk (congrArg Prod.fst h)]
      exact negaTwRC_zero
  simp only [h1, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, RqC.scale_mul_left]

theorem colDigC_eq (u : RqC q N) (w : Fin m → RqC q N) : L.colDigC u w = L.colValC u w :=
  L.colDigC_eqBase 3 u w

theorem rowVal_foldrBase {n : ℕ} (S : List (FqCell q n (2 ^ ℓz))) (u : RqC q N)
    (w : Fin m → RqC q N) :
    RqC.scale (S.foldr (fun c acc =>
        c.val * (fun c : Fin (2 ^ ℓz) => if c.val = 0 then (1 : Fin q) else 0) c.col + acc) 0) u +
      ∑ k, negaTwRC (fun t => S.foldr (fun c acc =>
        c.val * (fun c : Fin (2 ^ ℓz) => if c.val = 0 then (0 : Fin q) else L.weightCBase radix c k t) c.col
          + acc) 0) * w k =
      S.foldr (fun c acc => RqC.scale c.val (L.colValCBase radix u w c.col) + acc) 0 := by
  induction S with
  | nil =>
    simp only [List.foldr_nil, RqC.scale_zero_left, negaTwRC_zero, zero_mul, Finset.sum_const_zero,
      add_zero]
  | cons c S ih =>
    simp only [List.foldr_cons]
    rw [← ih]
    simp only [negaTwRC_add, negaTwRC_mul, add_mul, Finset.sum_add_distrib, RqC.scale_add_left]
    have hhead : RqC.scale (c.val * if c.col.val = 0 then (1 : Fin q) else 0) u +
        ∑ k, RqC.scale c.val (negaTwRC fun t =>
          if c.col.val = 0 then (0 : Fin q) else L.weightCBase radix c.col k t) * w k =
        RqC.scale c.val (L.colValCBase radix u w c.col) := by
      by_cases h : c.col.val = 0
      · have h0 : RqC.scale c.val (0 : RqC q N) = 0 :=
          RqC.toRq_injective (by rw [RqC.toRq_scale, RqC.toRq_zero, mul_zero])
        simp only [ite_eq_left h, mul_one, negaTwRC_zero, zero_mul, h0,
          Finset.sum_const_zero, add_zero, colValCBase]
      · simp only [ite_eq_right h, mul_zero, RqC.scale_zero_left, zero_add, colValCBase,
          RqC.scale_mul_left, RqC.scale_sum]
    rw [← hhead]
    abel

theorem rowVal_foldr {n : ℕ} (S : List (FqCell q n (2 ^ ℓz))) (u : RqC q N)
    (w : Fin m → RqC q N) :
    RqC.scale (S.foldr (fun c acc =>
        c.val * (fun c : Fin (2 ^ ℓz) => if c.val = 0 then (1 : Fin q) else 0) c.col + acc) 0) u +
      ∑ k, negaTwRC (fun t => S.foldr (fun c acc =>
        c.val * (fun c : Fin (2 ^ ℓz) => if c.val = 0 then (0 : Fin q) else L.weightC c k t) c.col
          + acc) 0) * w k =
      S.foldr (fun c acc => RqC.scale c.val (L.colValC u w c.col) + acc) 0 :=
  L.rowVal_foldrBase 3 S u w

theorem rowValC_eq_mulVecRingBase (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s)
    (u : RqC q N) (w : Fin m → RqC q N) (y : Fin (2 ^ ℓn)) :
    L.rowValCBase radix cs l u w y = mulVecRing cs l (L.colValCBase radix u w) y := by
  rw [rowValCBase, mulVecRing, FqCCS.mulVecC]
  simp only [entryCBase, FqCCS.mulVecC]
  exact L.rowVal_foldrBase radix _ u w

theorem rowValC_eq_mulVecRing (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s)
    (u : RqC q N) (w : Fin m → RqC q N) (y : Fin (2 ^ ℓn)) :
    L.rowValC cs l u w y = mulVecRing cs l (L.colValC u w) y :=
  L.rowValC_eq_mulVecRingBase 3 cs l u w y

end LaneLayoutC
end ProtogaLattice.Exec
