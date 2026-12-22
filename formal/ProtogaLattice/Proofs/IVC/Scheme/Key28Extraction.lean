import ProtogaLattice.Proofs.FPrime.Key28Circuit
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

def gridRounds (size : ℕ) : List (ℕ × ℕ) :=
  List.replicate 30 (2, Params.v1Modulus ^ 2) ++ [(3, Params.v1Modulus ^ 2)] ++
  List.replicate 24 (9, Params.v1Modulus ^ 2) ++
  List.replicate 3 (2, Params.v1Modulus ^ 2) ++ List.replicate 4 (2, size)

theorem grid_error :
    RoK.knowledgeError (gridRounds (boxQ15ChallengeSet 27 (by decide)).C.card) < 1 / 2 ^ 120 := by
  rw [boxQ15ChallengeSet_card]
  have lower : (2 : ℝ) ^ 147 ≤ (boxQ15Accept 27).card :=
    le_trans (by norm_num) boxQ15Accept_27_card_ge
  have h : (2 : ℚ) ^ 147 ≤ (boxQ15Accept 27).card := by
    exact_mod_cast (show 2 ^ 147 ≤ (boxQ15Accept 27).card by exact_mod_cast lower)
  have hs : (1 - 1 / (2 : ℚ) ^ 147) ^ 4 ≤ (1 - 1 / ((boxQ15Accept 27).card : ℚ)) ^ 4 :=
    pow_le_pow_left₀ (by norm_num)
      (sub_le_sub_left (one_div_le_one_div_of_le (by norm_num) h) _) _
  simp only [gridRounds, RoK.knowledgeError, List.map_append, List.map_replicate, List.prod_append,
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
        FreshOKWholeL2 (chain X) st 12288 h inst tr)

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
  exact result

end ProtogaLattice.Exec.IVC.Key28
