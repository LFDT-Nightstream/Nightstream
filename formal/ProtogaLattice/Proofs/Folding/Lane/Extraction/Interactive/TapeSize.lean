import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Extraction

/-!
# Randomness required by the full private-tape representation of the v1 rewind
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.RoK Finset Fintype

theorem path_count : paths.card = (Params.v1Modulus ^ 2) ^ 60 * (5 ^ 64) ^ 4 := by
  change (stepTuples (stackPaths fieldChallenges 6 25 3 ×ˢ Params.nega64ChallengeSet.C)
    Params.nega64ChallengeSet.C).card = _
  simp only [stepTuples, card_product, card_stackPaths, card_fieldChallenges,
    Params.nega64ChallengeSet_C, Params.card_nega64Challenges]
  ring

theorem path_entropy : 2 ^ 8072 ≤ paths.card := by
  have q : 2 ^ 126 ≤ Params.v1Modulus ^ 2 := by decide
  have c : 2 ^ 128 ≤ 5 ^ 64 := by decide
  rw [path_count]
  calc
    (2 : ℕ) ^ 8072 = (2^126)^60 * (2^128)^4 := by rw [← pow_mul, ← pow_mul, ← pow_add]
    _ ≤ _ := Nat.mul_le_mul (Nat.pow_le_pow_left q 60) (Nat.pow_le_pow_left c 4)

theorem product_tape_entropy {m k s n bits : ℕ} (card : m = k * s^n) (positive : 0 < k)
    (entropy : 2^bits ≤ s) : bits * n ≤ Nat.log 2 m := by
  have count : 2^(bits*n) ≤ m := by
    rw [card, pow_mul]
    exact (Nat.pow_le_pow_left entropy n).trans (Nat.le_mul_of_pos_left _ positive)
  exact (Nat.le_log_iff_pow_le (by decide) (by have := Nat.two_pow_pos (bits*n); omega)).mpr count

theorem array_entropy {α β : Type} (orders : Finset α) (choices : Finset β) (n bits : ℕ)
    (nonempty : orders.Nonempty) (size : 2^bits ≤ choices.card) :
    bits*n ≤ Nat.log 2 (orders ×ˢ piFinset (fun _ : Fin n => choices)).card := by
  apply product_tape_entropy (k := orders.card) (s := choices.card) _ (card_pos.mpr nonempty) size
  rw [card_product, card_piFinset, prod_const, card_univ, Fintype.card_fin]

theorem private_tape_entropy : 8072 * Params.v1BindCap ≤ Nat.log 2 privateTapes.card :=
  array_entropy (colOrders Params.nega64ChallengeSet.C) paths Params.v1BindCap 8072
    (colOrders_nonempty _) path_entropy

/-- The fixed random input used by rewindRun includes a whole capped array of independently
sampled alternative paths. This lower bound already follows from the array alone. -/
theorem rewind_tape_bits : 2 ^ 140 < sampleWidth privateTapes.card 128 := by
  have scale : 2 ^ 140 < 8072 * Params.v1BindCap := by decide
  have grow (d : ℕ) : Nat.log 2 d ≤ sampleWidth d 128 := by unfold sampleWidth; omega
  exact scale.trans_le (private_tape_entropy.trans (grow _))

theorem rewind_budget_lower (wire : Wire) (enumerate : Fin privateTapes.card ≃ privateTapes)
    {bits : ℕ → ℕ} (A : Prover bits) (p : MachineProfile)
    (adm : p.Admits (fun _ => sampleWidth privateTapes.card 128) (rewindRun wire A enumerate)) (n : ℕ) :
    2 ^ 140 < p.tape.eval n :=
  rewind_tape_bits.trans_le (adm.1 n)

end ProtogaLattice.Exec.IVC.InteractiveGame
