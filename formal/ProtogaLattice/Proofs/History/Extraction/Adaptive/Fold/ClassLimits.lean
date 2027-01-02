import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput

/-!
# Limits of a machine class: the empty class and the range of the two chances

A proposition that bounds every machine of a class holds at every error, a negative one
included, when the class is empty. The open propositions on a machine class therefore state
that the class has a machine (`MachineProfile.HasMachine`) and that the error is not negative.

* `MachineProfile.HasMachine`: some machine is within the profile.
* `MachineProfile.not_admits_of_no_control`, `MachineProfile.not_hasMachine_of_no_control`: a
  profile with no control admits no machine, since every machine has a label.
* `MachineProfile.hasMachine_of_budget`: a profile with 14 units of control and `n + 2`
  transitions at every input length `n` has the machine that writes nothing.
* `advantage_nonneg`, `advantage_le_one`, `evidenceChance_nonneg`, `evidenceChance_le_one`: both
  chances are in the unit interval.
* `HonestWithin`, `HonestWithin.hasMachine`, `not_honestWithin_of_no_control`: one machine
  within a profile whose output is good at every 32-byte seed and every tape, which a profile
  with no control does not have.
-/

namespace ProtogaLattice.Protocols.IVC

/-- Some machine is within the profile, on some tape widths. -/
def MachineProfile.HasMachine (p : MachineProfile) : Prop :=
  ∃ (bits : ℕ → ℕ) (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool),
    p.Admits bits run

/-- A profile with no control admits no machine: every machine has a label. -/
theorem MachineProfile.not_admits_of_no_control (tape time : Polynomial ℕ) (bits : ℕ → ℕ)
    (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool) :
    ¬ (⟨0, tape, time⟩ : MachineProfile).Admits bits run := by
  rintro ⟨-, cert, cost⟩
  have states : 0 < Nat.card cert.machine.tm.Λ :=
    Nat.card_pos_iff.mpr ⟨⟨cert.machine.tm.main⟩, @Finite.of_fintype _ cert.machine.tm.ΛFin⟩
  have size : controlSize cert.machine.tm ≤ 0 := cost
  unfold controlSize at size
  omega

/-- The class of a profile with no control is empty. -/
theorem MachineProfile.not_hasMachine_of_no_control (tape time : Polynomial ℕ) :
    ¬ (⟨0, tape, time⟩ : MachineProfile).HasMachine :=
  fun ⟨bits, run, admits⟩ => MachineProfile.not_admits_of_no_control tape time bits run admits

end ProtogaLattice.Protocols.IVC

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Protocols.IVC

/-- A profile with 14 units of control and `n + 2` transitions at every input length `n` has a
machine: the one that writes nothing. -/
theorem _root_.ProtogaLattice.Protocols.IVC.MachineProfile.hasMachine_of_budget
    (p : MachineProfile) (space : 14 ≤ p.control) (time : ∀ n, n + 2 ≤ p.time.eval n) :
    p.HasMachine :=
  ⟨fun _ => 0, fun _ _ => [], ConstantOutput.admitted_within [] p (by simpa using space) time⟩

/-- **A profile's class holds a machine whose every output is good.** One machine within `p`
writes, on every 32-byte seed and every tape, an output of which `good` holds at that seed. The
open propositions on a prover's class take it with `good` the outputs that their verifier
accepts and that have what their extractor is asked to return, so the class holds an honest
prover. A profile with no control has no such machine (`not_honestWithin_of_no_control`), and
neither has a `good` that holds of no output at some seed. -/
def HonestWithin (p : MachineProfile) (good : List UInt8 → List Bool → Prop) : Prop :=
  ∃ (bits : ℕ → ℕ) (A : Run bits), p.Admits bits A ∧
    ∀ (z : Fin 32 → UInt8) (r : Fin (bits (seedBits (List.ofFn z)).length) → Bool),
      good (List.ofFn z) (A (seedBits (List.ofFn z)) r)

theorem HonestWithin.hasMachine {p : MachineProfile} {good : List UInt8 → List Bool → Prop}
    (honest : HonestWithin p good) : p.HasMachine :=
  let ⟨bits, A, admits, _⟩ := honest
  ⟨bits, A, admits⟩

/-- A profile with no control has no honest machine, whatever is good. -/
theorem not_honestWithin_of_no_control (tape time : Polynomial ℕ)
    (good : List UInt8 → List Bool → Prop) : ¬ HonestWithin ⟨0, tape, time⟩ good :=
  fun honest => MachineProfile.not_hasMachine_of_no_control tape time honest.hasMachine

theorem loss_nonneg {aBits eBits : ℕ → ℕ} (event : List UInt8 → List Bool → List Bool → Prop)
    (A : Run aBits) (E : Run eBits) (seed : List UInt8)
    (r : Fin (aBits (seedBits seed).length) → Bool) : 0 ≤ loss event A E seed r := by
  simp only [loss]
  positivity

theorem loss_le_one {aBits eBits : ℕ → ℕ} (event : List UInt8 → List Bool → List Bool → Prop)
    (A : Run aBits) (E : Run eBits) (seed : List UInt8)
    (r : Fin (aBits (seedBits seed).length) → Bool) : loss event A E seed r ≤ 1 := by
  classical
  simp only [loss]
  refine div_le_one_of_le₀ ?_ (by positivity)
  refine (Nat.cast_le.mpr (Finset.card_filter_le _ _)).trans (le_of_eq ?_)
  simp

/-- The chance of an event of the two machines is not negative. -/
theorem advantage_nonneg {aBits eBits : ℕ → ℕ} (n : ℕ)
    (event : List UInt8 → List Bool → List Bool → Prop) (A : Run aBits) (E : Run eBits) :
    0 ≤ advantage n event A E := by
  unfold advantage
  refine div_nonneg (Finset.sum_nonneg fun z _ => div_nonneg
    (Finset.sum_nonneg fun r _ => loss_nonneg event A E _ r) (by positivity)) (by positivity)

/-- The chance of an event of the two machines is at most one. -/
theorem advantage_le_one {aBits eBits : ℕ → ℕ} (n : ℕ)
    (event : List UInt8 → List Bool → List Bool → Prop) (A : Run aBits) (E : Run eBits) :
    advantage n event A E ≤ 1 := by
  unfold advantage
  refine div_le_one_of_le₀ ?_ (by positivity)
  refine (Finset.sum_le_sum fun z _ => div_le_one_of_le₀ ?_ (by positivity)).trans
    (le_of_eq (by simp))
  exact (Finset.sum_le_sum fun r _ => loss_le_one event A E _ r).trans (le_of_eq (by simp))

/-- The chance that a machine's output wins is not negative. -/
theorem evidenceChance_nonneg {bits : ℕ → ℕ} (n : ℕ) (A : Run bits)
    (wins : List UInt8 → List Bool → Prop) : 0 ≤ evidenceChance n A wins := by
  simp only [evidenceChance]
  positivity

/-- The chance that a machine's output wins is at most one. -/
theorem evidenceChance_le_one {bits : ℕ → ℕ} (n : ℕ) (A : Run bits)
    (wins : List UInt8 → List Bool → Prop) : evidenceChance n A wins ≤ 1 := by
  classical
  simp only [evidenceChance]
  refine div_le_one_of_le₀ ?_ (by positivity)
  refine (Finset.sum_le_sum fun z _ => div_le_one_of_le₀ ?_ (by positivity)).trans
    (le_of_eq (by simp))
  exact (Nat.cast_le.mpr (Finset.card_filter_le _ _)).trans (le_of_eq (by simp))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
