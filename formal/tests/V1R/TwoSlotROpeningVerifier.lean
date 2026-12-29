import ProtogaLattice.Proofs.Compression.Opening.Verifier
import tests.Meta.AxiomAudit

/-!
# The opening verifier as steps: small instances and the axiom audit

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, sections 3, 5 and 7.

* `coin`, `coin_avoids`, `coin_cost`: a game of one item and one draw, with a bad set of one
  of two values: off the bad set the check passes, and the cost is one half.
* `fair`, `fair_accepts`, `strict`, `strict_refuses`: on a transcript whose squeezed word is
  0 the verifier accepts every encoding that passes the check, and on one whose word is odd a
  proof of work of one bit refuses every string.
* `level_slots`, `row_terminal_cap`: the items of a level, and the cap of the terminal's
  payload at the response of the row `f29_p25`, 24,576 bytes.
* `nonce_sizes`, `pass_share`, `covers_example`, `session_size`: the sizes of the two kinds of
  nonce, the passing words at 8 bits, a covered site, and the 64 bytes of a session.
-/

namespace ProtogaLattice.Tests.TwoSlotROpeningVerifier

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.Lane.OpeningStream
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier ProtogaLattice.Compression
  ProtogaLattice.Exec.IVC.Lane.CompressedArgument

def coin : List Step := [.recv (.fields 1), .draw Bool]

def coinBad : Bad coin := fun _ => ({true}, fun _ => ())

def coinCheck : Trace coin → Bool := fun t => !t.2.1

theorem coin_avoids : (game coin coinBad coinCheck).Avoids (· = true) := by
  intro m c off
  cases c
  · rfl
  · exact absurd (Finset.mem_singleton_self true) off

theorem coin_cost : (game coin coinBad coinCheck).CostLe (1 / 2) := by
  intro m
  refine ⟨0, ?_, fun c => le_refl (0 : ℝ)⟩
  simp [coinBad]

noncomputable def fair : Channel ℕ :=
  ⟨fun st _ _ => st + 1, fun st C _ _ => (Classical.arbitrary C, st + 1), fun st => (0, st)⟩

noncomputable def strict : Channel ℕ :=
  ⟨fun st _ _ => st + 1, fun st C _ _ => (Classical.arbitrary C, st + 1), fun st => (1, st)⟩

def work : List Step := [.grind 1 (grindSlot 1), .recv (.fields 1)]

theorem fair_accepts (v : Values (slots work)) :
    verify fair work (fun _ => true) 0 ((stream (slots work)).encode v) = true :=
  (verify_iff _ _ _ _ _).mpr ⟨v, (v.1, v.2.1, ()), rfl, rfl, rfl⟩

theorem strict_refuses (proof : Bytes) : verify strict work (fun _ => true) 0 proof = false := by
  cases h : verify strict work (fun _ => true) 0 proof with
  | false => rfl
  | true =>
    obtain ⟨v, t, -, played, -⟩ := (verify_iff _ _ _ _ _).mp h
    exact absurd played (by simp [work, replay, strict, grindAccepts])

theorem level_slots (bits : ℕ) :
    slots (levelSteps bits [.draw Bool] [.fields 3] []) =
      [responseSlot, grindSlot bits, .fields 3] := rfl

theorem row_terminal_cap (bits : ℕ) :
    payloadCap (slots (terminalSteps [] 256 bits [.draw Bool] 24576 (by decide))) = 24576 :=
  terminal_payloadCap [] 256 bits [.draw Bool] 24576 (by decide)

theorem nonce_sizes :
    responseSlot.maxBytes = 2 ∧ (grindSlot 20).maxBytes = 4 ∧ nonceBound 20 = 2 ^ 27 ∧
      ∀ bits, (grindSlot bits).maxBytes = (bits + 13) / 7 :=
  ⟨rfl, rfl, rfl, fun _ => rfl⟩

theorem pass_share :
    ((Finset.range (2 ^ 64)).filter fun w => grindAccepts 8 w = true).card = 2 ^ 56 :=
  grind_passes 8 (by decide)

theorem covers_example : GrindCovers (2 ^ 127) (2 ^ 19) 20 ∧ ¬ GrindCovers (2 ^ 127) (2 ^ 19) 19 := by
  unfold GrindCovers
  constructor <;> norm_num

theorem session_size (words : Fin 4 → CompressedPrefix.Field) :
    sessionLabel.length = 32 ∧ (sessionBytes words).length = 64 := by
  have label : sessionLabel.length = 32 := by decide
  refine ⟨label, ?_⟩
  rw [sessionBytes, List.length_append, label, (word.vector 4).size]
  rfl

end ProtogaLattice.Tests.TwoSlotROpeningVerifier

#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningVerifier.verify_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningVerifier.replay_values
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningVerifier.grind_passes
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningVerifier.nonceBound_fits
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningVerifier.grind_error
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningVerifier.groundCost_le
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningVerifier.slots_append
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningVerifier.terminal_payloadCap
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningVerifier.sessionBytes_injective
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningVerifier.coin_avoids
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningVerifier.coin_cost
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningVerifier.fair_accepts
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningVerifier.strict_refuses
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningVerifier.level_slots
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningVerifier.row_terminal_cap
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningVerifier.nonce_sizes
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningVerifier.pass_share
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningVerifier.covers_example
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningVerifier.session_size
