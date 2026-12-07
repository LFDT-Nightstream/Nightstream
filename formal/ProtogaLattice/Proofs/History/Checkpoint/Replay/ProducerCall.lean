import ProtogaLattice.Implementation.Machines.Bytecode.PrivateInput
import ProtogaLattice.Proofs.History.Checkpoint.Replay.GeneratedQueue

/-! # Executing the seeded producer from a public seed and shared private tape -/

namespace ProtogaLattice.Exec.IVC.CheckpointProducerCall
open AdaptiveFoldGame Protocols.IVC Kind14History CheckpointArgumentStateRecord
open Finset Fintype
open scoped BigOperators Classical

variable {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits) {budget : Polynomial ℕ} (S : ExpectedTime budget bits A)

def input (z : Seed) (t : Fin (bits 256) → Bool) := seedBits (List.ofFn z) ++ List.ofFn t

theorem private_bits (z : Seed) (t : Fin (bits 256) → Bool) : List.ofFn (producerCoins bits z t) = List.ofFn t := by
  have castBits {a b : ℕ} (h : a = b) (x : Fin a → Bool) :
      List.ofFn (Equiv.cast (congrArg (fun k => Fin k → Bool) h) x) = List.ofFn x := by
    subst b; rfl
  exact castBits (show bits 256 = bits (seedBits (List.ofFn z)).length by rw [seedBits_length,List.length_ofFn]) t

abbrev machine := PrivateInput.machine S.machine 256 (bits 256)

theorem call (z : Seed) (t : Fin (bits 256) → Bool) :
    PhysicalPolynomial.Runs (machine A S) (input z t) (produced A t z) (generationSteps A S t z+2) := by
  obtain ⟨r⟩ := S.computes (seedBits (List.ofFn z)) (producerCoins bits z t)
  have h := PrivateInput.outputs S.machine (seedBits (List.ofFn z)) (List.ofFn (producerCoins bits z t)) (produced A t z) r
  let timed (n b : ℕ) (coins : List Bool) :=
    PhysicalPolynomial.Runs (PrivateInput.machine S.machine n b) (seedBits (List.ofFn z) ++ coins)
      (produced A t z) (generationSteps A S t z+2)
  change timed (seedBits (List.ofFn z)).length (List.ofFn (producerCoins bits z t)).length (List.ofFn (producerCoins bits z t)) at h
  change timed 256 (bits 256) (List.ofFn t)
  rwa [private_bits,List.length_ofFn,seedBits_length,List.length_ofFn] at h

theorem finite (k) : Finite ((machine A S).tm.Γ k) := by
  rcases k with k | u
  · exact S.finiteAlphabet k
  · exact inferInstanceAs (Finite Bool)

theorem clocked (limit : ℕ) :
    ∃ run : List Bool → List Bool,
      (ClockedOutput.profile (controlSize (machine A S).tm) (limit+2) 0).Admits
        (fun _ => 0) (fun x _ => run x) ∧
      (∀ z t, generationSteps A S t z ≤ limit → run (input z t) = produced A t z) ∧
      ∀ z, (𝔼 t, if run (input z t) = produced A t z then (0:ℝ) else 1) ≤
        ((budget.eval 256 : ℕ) : ℝ)/(limit+1) := by
  let m := machine A S
  let run x := ClockedOutput.output m (limit+2) (machineInput x [])
  have agrees (z t) (room : generationSteps A S t z ≤ limit) : run (input z t) = produced A t z :=
    ClockedOutput.agrees m (call A S z t).some (by omega)
  refine ⟨run,?_,agrees,?_⟩
  · simpa only [List.ofFn_zero] using ClockedOutput.admits m (controlSize m.tm) (limit+2) 0 (fun _ => 0)
      le_rfl (finite A S) (fun _ => Nat.zero_le _)
  intro z
  apply (le_div_iff₀ (by positivity)).mpr
  rw [Finset.expect_mul]
  apply le_trans _ (generation_mean A S z)
  apply expect_le_expect fun t _ => ?_
  split
  · simp
  · rename_i miss
    have late : limit+1 ≤ generationSteps A S t z := by
      by_contra! room
      exact miss (agrees z t (by omega))
    rw [one_mul]
    exact_mod_cast late

end ProtogaLattice.Exec.IVC.CheckpointProducerCall
