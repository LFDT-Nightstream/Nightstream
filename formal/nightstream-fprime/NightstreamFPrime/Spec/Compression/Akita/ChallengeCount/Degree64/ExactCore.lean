import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.PrunedHistogramProof

/-! The count of the assignments of the family `(31, 11)` above a score, read from the pruned
packed histogram. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ExactCore

open NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram
open NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.PackedTail
open Finset

attribute [local irreducible] assignments score pruned

def coordinates {d : ℕ} (ws : List Weights) (width : ws.length = d) (j : Fin d) : Weights :=
  ws.get (Fin.cast width.symm j)

theorem transport {d : ℕ} (ws : List Weights) (width : ws.length = d) (cut : ℕ) :
    ((assignments ws.length 31 11).filter (fun f => cut ≤ score ws.get f)).card =
    ((assignments d 31 11).filter (fun f => cut ≤ score (coordinates ws width) f)).card := by
  subst d
  rfl

theorem noCarry (n : ℕ) (width : n = 64) : (assignments n 31 11).card < 2^131 - 1 := by
  rw [width, assignments_card, card_sparseFamily]
  decide +kernel

theorem exactTail (ws : List Weights) (width : ws.length = 64)
    (cut shift value : ℕ) (shift_eq : 131 * cut = shift)
    (numeric : ((((pruned 131 31 11 0 ws)[31]!).getD 11 0) >>> shift)
      % ((1 <<< 131) - 1) = value) :
    ((assignments 64 31 11).filter (fun f => cut ≤ score (coordinates ws width) f)).card = value := by
  have model := pruned_models 131 31 11 0 ws 31 le_rfl 11 le_rfl (by decide)
  have h := tail (assignments ws.length 31 11) (2^131) cut (score ws.get) (noCarry _ width)
  rw [← shift_eq, Nat.shiftRight_eq_div_pow, Nat.one_shiftLeft, pow_mul, model, packed] at numeric
  exact (transport ws width cut).symm.trans (h.symm.trans numeric)

theorem complement (ws : Fin 64 → Weights)
    (above : ((assignments 64 31 11).filter (fun f => 1920 ≤ score ws f)).card =
      1511594161096133058496066228360431038068) :
    ((assignments 64 31 11).filter (fun f => score ws f < 1920)).card =
      1035582852147550908485350857186185612 := by
  classical
  have split := Finset.card_filter_add_card_filter_not
    (s := assignments 64 31 11) (p := fun f => 1920 ≤ score ws f)
  simp only [not_le] at split
  rw [above, assignments_card, card_sparseFamily] at split
  have family : (64).choose 31 * ((64-31).choose 11 * 2^(31+11)) =
      1512629743948280609404551579217617223680 := by decide +kernel
  rw [family] at split
  have total : 1512629743948280609404551579217617223680 =
      1511594161096133058496066228360431038068 + 1035582852147550908485350857186185612 := by
    decide +kernel
  exact Nat.add_left_cancel (split.trans total)

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ExactCore
