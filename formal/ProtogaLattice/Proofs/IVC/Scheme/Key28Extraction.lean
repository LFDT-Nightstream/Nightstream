import ProtogaLattice.Proofs.FPrime.Key28Circuit
import ProtogaLattice.Proofs.Folding.Lane.Count
import ProtogaLattice.Proofs.Folding.Lane.WholeL2Extract
import ProtogaLattice.Proofs.Parameters.Adps16Gate
import ProtogaLattice.Implementation.Folding.Lane.Computation.RunSpec

/-! # Whole-witness extraction on the rank-16 lane cube -/

namespace ProtogaLattice.Exec.IVC.Key28

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Relations Circuit
open Finset

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "R" => NegaQ Q 64
local notation "E" => Fq2 Q 2

variable {ℓz : ℕ} (X : Key28Shape ℓz)

noncomputable def chain : LaneChain Q R E 64 6 64 2 18 ℓz 3 (2 ^ 18) 4 16 where
  cr := negaCoeffRep Q 64
  ctw := negaCtTwist E 64
  idx := X.idx
  bE := Fq2.basis
  rt := negaRingTwist Q 64
  pos := binEquiv 18
  lay := X.lay.span.toLayoutBase 7 Q
  bits := X.bits
  N := negaNorm Q 64
  A := X.key.map RqC.toRq
  cs := X.dk.cs.toSpec
  P := X.dk.cs.pubSet
  b := 4
  S := univ
  grid := (boxQ15ChallengeSet 27 (by decide)).C
  γmax := 24576

def key28RoundList (size : ℕ) : List (ℕ × ℕ) :=
  let p := Params.v2Key28
  let ℓ := p.logN + p.ℓn
  let kh := mergedKh p.bNC p.degCCS
  List.replicate ℓ (2, p.ncFieldSize) ++ List.replicate p.logN (2, p.ncFieldSize) ++
    [(3, p.ncFieldSize)] ++ List.replicate ℓ (kh + 1, p.ncFieldSize) ++
    List.replicate p.stackLam (2, p.ncFieldSize) ++
    [(p.ν, size), (p.ν, size), (p.stackT + 1, size), (2, size)]

theorem chain_rounds (deg : X.dk.cs.degree = 7) :
    let C := chain X
    key28RoundList C.grid.card =
      List.replicate 24 (2, C.S.card) ++ List.replicate 6 (2, C.S.card) ++ [(3, C.S.card)] ++
      List.replicate 24 (mergedKh C.b C.cs.degree + 1, C.S.card) ++
      List.replicate 3 (2, C.S.card) ++ List.replicate 4 (2, C.grid.card) := by
  have size : #(chain X).S = Q ^ 2 := card_univ.trans (Fq2.card _ _)
  have degree : (chain X).cs.degree = 7 := (FqCCS.degree_toSpec X.dk.cs).trans deg
  dsimp only
  rw [size, degree]
  rfl

theorem grid_units : laneUnits 6 18 4 7 + 3 = 227 := by decide

theorem grid_tree_size :
    RoK.treeSize (key28RoundList (boxQ15ChallengeSet 27 (by decide)).C.card) = 2 ^ 37 * 3 * 9 ^ 24 := by
  rfl

theorem grid_error :
    RoK.knowledgeError (key28RoundList (boxQ15ChallengeSet 27 (by decide)).C.card) < 1 / 2 ^ 120 := by
  rw [boxQ15ChallengeSet_card]
  have lower : (2 : ℝ) ^ 147 ≤ (boxQ15Accept 27).card :=
    le_trans (by norm_num) boxQ15Accept_27_card_ge
  have h : (2 : ℚ) ^ 147 ≤ (boxQ15Accept 27).card := by
    exact_mod_cast (show 2 ^ 147 ≤ (boxQ15Accept 27).card by exact_mod_cast lower)
  have hs : (1 - 1 / (2 : ℚ) ^ 147) ^ 4 ≤ (1 - 1 / ((boxQ15Accept 27).card : ℚ)) ^ 4 :=
    pow_le_pow_left₀ (by norm_num)
      (sub_le_sub_left (one_div_le_one_div_of_le (by norm_num) h) _) _
  change RoK.knowledgeError (List.replicate 30 (2, Q ^ 2) ++ [(3, Q ^ 2)] ++
    List.replicate 24 (9, Q ^ 2) ++ List.replicate 3 (2, Q ^ 2) ++
    List.replicate 4 (2, (boxQ15Accept 27).card)) < _
  simp only [RoK.knowledgeError, List.map_append, List.map_replicate, List.prod_append,
    List.prod_replicate, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil]
  norm_num [Params.v1Modulus] at hs ⊢
  linarith

theorem grid_card : 2 ≤ #(chain X).grid := by
  change 2 ≤ (boxQ15ChallengeSet 27 (by decide)).C.card
  rw [boxQ15ChallengeSet_card]
  have hh := boxQ15Accept_27_card_ge
  have h : (2 : ℝ) ≤ (boxQ15Accept 27).card := le_trans (by norm_num) hh
  exact_mod_cast h

def beta (j : ℕ) : ℝ := 6 * 27 * (24576 + (j : ℝ) * 27 * 3) * 4096

theorem beta_le {j : ℕ} (hj : j ≤ 64) : beta j ≤ Params.v2Key28.wholeL2MSIS.β := by
  change beta j ≤ ((19747307520 : ℕ) : ℝ)
  unfold beta
  have h : (j : ℝ) ≤ 64 := by exact_mod_cast hj
  push_cast
  linarith

open scoped Matrix

def fresh (u : X.types.Fresh) (w : X.types.FreshWitness) : Prop :=
  X.key *ᵥ w = u.1 ∧ (∀ j, RqC.infNorm (w j) ≤ 3) ∧
    X.dk.cs.satC (pubZCBase 7 X.lay X.dk.cs u.2 w) = true

theorem nc7_bound (w : X.types.FreshWitness)
    (h : ∀ y, freshNC (negaCoeffRep Q 64) X.idx (binEquiv 18) 4
      (fun j => RqC.toRq (w j)) y = 0) :
    (∀ j t, |centre ((w j).coeff t)| ≤ 3) ∧ ∀ j, RqC.infNorm (w j) ≤ 3 := by
  have hb := freshNC_coeff_bound _ _ _ (by decide : 1 ≤ 4) le_rfl _ h
  simp only [negaCoeffRep_coeff, cabs] at hb
  constructor
  · intro j t
    rw [centre_eq_valMinAbs, ← Int.natCast_natAbs]
    have ht := hb j t
    rw [RqC.cf_toRq] at ht
    change (RqC.zcoeff (w j) t).valMinAbs.natAbs ≤ 3 at ht
    simpa only [RqC.zcoeff, Nat.cast_ofNat] using (Int.ofNat_le.mpr ht)
  · intro j
    rw [RqC.infNorm_eq_negaInfNorm, negaInfNorm_le_iff]
    exact hb j

noncomputable def publicState (x : (Fin ℓz → Bool) → ZMod Q) :=
  X.dk.cs.pubOf fun j => ofZ (x ((binEquiv ℓz).symm j))

theorem fresh_of_tree (cm : Fin 16 → R) (x : (Fin ℓz → Bool) → ZMod Q)
    (w : Fin (2 ^ 18) → R)
    (h : CCSFreshRelWholeL2 (chain X).A (chain X).lay (chain X).cs (chain X).P x 12288 cm w)
    (hb : ∀ k t, (Nega.cf (ZMod Q) 64 (w k) t).valMinAbs.natAbs ≤ 3) :
    fresh X ((fun j => RqC.ofRq (cm j)), publicState X x) (fun j => RqC.ofRq (w j)) := by
  refine ⟨funext fun i => RqC.toRq_injective ?_, fun j => ?_, ?_⟩
  · rw [← RqC.commit_eq_mulVec, RqC.toRq_commit]
    simp only [RqC.toRq_ofRq]
    exact congrFun h.1 i
  · rw [RqC.infNorm_eq_negaInfNorm, RqC.toRq_ofRq, negaInfNorm_le_iff]
    exact hb j
  · rw [FqCCS.satC_iff, toZ_pubZCBase]
    simp only [RqC.toRq_ofRq]
    have he : ∀ c ∈ X.dk.cs.pubSet, X.dk.cs.pubVals (publicState X x) c = x c := by
      intro c hc
      rw [FqCCS.pubSet, mem_filter] at hc
      rw [FqCCS.pubVals, publicState, FqCCS.pubAt_pubOf _ _ hc.2, Equiv.symm_apply_apply, toZ_ofZ]
    have eq : ∀ z, pubSubst X.dk.cs.pubSet (X.dk.cs.pubVals (publicState X x)) z =
        pubSubst X.dk.cs.pubSet x z := by
      intro z
      funext c
      unfold pubSubst
      split
      · exact he c ‹_›
      rfl
    rw [eq]
    exact h.2.2

def FreshTree (st : List (StackTuple R E 6 24 3) → StackPick R E 6 24 3) :
    {L : ℕ} → List (StackTuple R E 6 24 3) → StackAccInst R E 16 24 4 64 2 1 →
    LaneTree Q R E 16 6 18 ℓz 3 (2 ^ 18) 6 2 1 L → Prop
  | _, _, _, .leaf _ => True
  | _, h, inst, .fold cm x fe F G next =>
      let C := chain X
      let w := bindExtract (stackNodeProver fe F G fun y =>
        laneExt C st (y :: h) (laneNext C inst cm fe F G y) (next y))
        (st h).τ (st h).δ (st h).α (st h).c (st h).c' 1
      fresh X ((fun j => RqC.ofRq (cm j)), publicState X x) (fun j => RqC.ofRq (w j)) ∧
        ∀ y, C.Leaf y → FreshTree st (y :: h) (laneNext C inst cm fe F G y) (next y)

theorem freshTree_of_whole (st : List (StackTuple R E 6 24 3) → StackPick R E 6 24 3)
    {L : ℕ} (tr : LaneTree Q R E 16 6 18 ℓz 3 (2 ^ 18) 6 2 1 L)
    (h : List (StackTuple R E 6 24 3)) (inst : StackAccInst R E 16 24 4 64 2 1)
    (ok : FreshOKWholeL2 (chain X) st 12288 h inst tr) : FreshTree X st h inst tr := by
  induction tr generalizing h inst with
  | leaf => trivial
  | fold cm x fe F G next ih =>
    rw [FreshOKWholeL2] at ok
    rw [FreshTree]
    exact ⟨fresh_of_tree X cm x _ ok.1 ok.2.1, fun y hy => ih y _ _ (ok.2.2 y hy)⟩

def Extraction : Prop :=
  ∀ (st : List (StackTuple R E 6 24 3) → StackPick R E 6 24 3), (chain X).ValidStrategy st →
  ∀ {L : ℕ} (tr : LaneTree Q R E 16 6 18 ℓz 3 (2 ^ 18) 6 2 1 L)
    (h : List (StackTuple R E 6 24 3)) (inst : StackAccInst R E 16 24 4 64 2 1),
    (chain X).Accepts inst tr →
    CollOKWholeL2 (chain X) st beta h inst tr ∧
      ((chain X).AllZero st h inst tr →
        LaneAccRelWholeL2 (chain X).bE (chain X).rt (chain X).pos (chain X).lay (chain X).A
          ((chain X).cs.priv (chain X).P) (100663296 + (L : ℝ) * 27 * 12288)
          inst (laneExt (chain X) st h inst tr) ∧
        FreshOKWholeL2 (chain X) st 12288 h inst tr ∧ FreshTree X st h inst tr)

theorem extraction (deg : X.dk.cs.degree = 7) : Extraction X := by
  intro st hst L tr h inst accepted
  have size : #(chain X).S = Q ^ 2 := (card_univ.trans (Fq2.card _ _))
  have hd : (chain X).cs.degree = 7 := (FqCCS.degree_toSpec X.dk.cs).trans deg
  have hs : 3 ≤ #(chain X).S := by rw [size]; decide
  have hsd : max (2 * (chain X).b) ((chain X).cs.degree + 1) < #(chain X).S := by
    rw [size, hd]
    change max (2 * 4) (7 + 1) < Q ^ 2
    decide
  have a := (accepts_iff_leafInfBound (chain X) rfl inst tr).mp accepted
  have result := wholeL2_lane_chain_extract_of_linf_leaf (chain X) rfl
    (by change 1 ≤ 4; decide) le_rfl (by decide : 2 ≤ 2 ^ 1)
    (boxQ15ChallengeSet 27 (by decide)) (fun _ h => h) (grid_card X) (grid_card X) hs hsd hst tr h inst a
  have root : Real.sqrt (64 * ((2 ^ 18 : ℕ) : ℝ)) = 4096 := by
    rw [Real.sqrt_eq_iff_mul_self_eq_of_pos (by norm_num)]
    norm_num
  simp only [root, show (chain X).γmax = 24576 from rfl, show (chain X).b = 4 from rfl,
    show (boxQ15ChallengeSet 27 (by decide)).T = 27 from rfl, Nat.reduceSub, Nat.cast_ofNat,
    show (4096 : ℝ) * 3 = 12288 by norm_num,
    show (24576 : ℝ) * 4096 = 100663296 by norm_num] at result
  exact ⟨result.1, fun hz => ⟨(result.2 hz).1, (result.2 hz).2,
    freshTree_of_whole X st tr h inst (result.2 hz).2⟩⟩

end ProtogaLattice.Exec.IVC.Key28
