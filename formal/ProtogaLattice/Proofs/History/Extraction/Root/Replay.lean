import ProtogaLattice.Proofs.History.Extraction.Physical.Packing
import ProtogaLattice.Proofs.History.Extraction.Physical.ExtractorReplay

/-! # Replaying an admitted attacker on its original history root -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryRootReplay

open Protocols.IVC HistoryChainExperiment PhysicalBitProgram PhysicalRecursiveStage
open PhysicalOpeningParts (drop take)
open PhysicalHistoryPacking (root_layout rootPrefix prefix_size)
open FoldProjectionMachine (frame)
open Polynomial (X C)

noncomputable def seedSlice : Expr := take 256 (drop 257 .input)
noncomputable def packet : Expr := (drop 513 .input).frame seedSlice

theorem seedSlice_eval {a : ℕ → ℕ} (u : Root a) :
    seedSlice.eval (rootFrame u) = seedBits (List.ofFn u.1) := by
  simp only [seedSlice,take,drop,Expr.eval,root_layout,List.append_assoc]
  rw [← prefix_size, List.drop_left]
  simpa only [seedBits_length, List.length_ofFn] using
    List.take_left (l₁ := seedBits (List.ofFn u.1)) (l₂ := List.ofFn u.2)

theorem packet_eval {a : ℕ → ℕ} (u : Root a) :
    packet.eval (rootFrame u) = frame (List.ofFn u.2) (seedBits (List.ofFn u.1)) := by
  have headWidth : (rootPrefix ++ seedBits (List.ofFn u.1)).length = 513 := by
    simp only [List.length_append,prefix_size,seedBits_length,List.length_ofFn]
  rw [packet, Expr.eval, seedSlice_eval]
  simp only [drop,Expr.eval,root_layout,← headWidth,List.drop_left]

noncomputable def profile (p : MachineProfile) : MachineProfile :=
  ⟨packet.cost.control + (p.control + 33) + 43, 0,
    C (packet.cost.slope + 6) * X + C (packet.cost.fixed + 8 + p.time.eval 256)⟩

attribute [local irreducible] packet rootFrame seedBits in
/-- Repack the original root and run the attacker on its exact seed and coins.
The running-time budget charges the attacker's seed-input mean once. -/
theorem replay {a : ℕ → ℕ} (A : Run a) {p : MachineProfile} (admitted : p.Admits a A) :
    Nonempty (TapeMachine (profile p) (rootEncoding a) raw (attackOutput A)) := by
  obtain ⟨_,cert,bounded⟩ := admitted
  obtain ⟨prep⟩ := packet.compileAtCost
  let exec := PhysicalExtractorReplay.machine cert.machine
  let original (u : Root a) := cert.steps (seedBits (List.ofFn u.1)) (attackerCoins a u.1 u.2)
  let extra (u : Root a) := (packet.cost.slope + 6) * (rootFrame u).length + (packet.cost.fixed + 8)
  refine ⟨⟨PhysicalTapeSequence.machine prep.machine exec,?_,?_,fun u => extra u + original u,?_,?_⟩⟩
  · intro k
    rcases k with k | (k | k)
    · exact prep.finiteAlphabet k
    · cases k with
      | none => exact inferInstanceAs (Finite Bool)
      | some j => exact cert.finiteAlphabet j
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · rw [PhysicalTapeSequence.control]
    exact Nat.add_le_add_right (Nat.add_le_add prep.controlBound
      ((PhysicalExtractorReplay.control cert.machine).trans_le (Nat.add_le_add_right bounded 33))) _
  · intro u
    let seed := seedBits (List.ofFn u.1)
    obtain ⟨left⟩ := prep.computes (rootFrame u)
    simp only [raw, id_eq] at left
    rw [packet_eval] at left
    obtain ⟨att⟩ := cert.computes seed (attackerCoins a u.1 u.2)
    rw [coin_bytes] at att
    obtain ⟨right⟩ := PhysicalExtractorReplay.outputs cert.machine seed (List.ofFn u.2) _ att
    obtain ⟨both⟩ := PhysicalTapeSequence.outputs prep.machine exec left right
    refine ⟨{both with steps_le_m := both.steps_le_m.trans ?_}⟩
    dsimp only [extra, original, PhysicalExtractorReplay.overhead]
    simp only [root_layout,List.length_append,prefix_size, List.length_ofFn, seed, seedBits_length,
      FramedMSIS.frame_length, Nat.add_mul]
    omega
  · intro n size
    have mean (z : SeededRecursiveUpdate.Seed) : (∑ r, original (z,r)) ≤ p.time.eval 256 * 2^(a 256) := by
      dsimp only [original]
      rw [Equiv.sum_comp (attackerCoins a z)]
      have h := cert.expected (seedBits (List.ofFn z))
      simpa only [seedBits_length,List.length_ofFn] using h
    have attackSum : (∑ u, original u) ≤ p.time.eval 256 * Fintype.card (Root a) := by
      rw [Fintype.sum_prod_type,Fintype.card_prod, Fintype.card_fun (α := Fin (a 256)),Fintype.card_bool,Fintype.card_fin]
      exact (Finset.sum_le_sum fun z _ => mean z).trans_eq (by simp [mul_left_comm])
    have overheadSum : (∑ u, extra u) ≤
        ((packet.cost.slope + 6)*n + (packet.cost.fixed + 8)) * Fintype.card (Root a) :=
      (Finset.sum_le_sum fun u _ => Nat.add_le_add_right (Nat.mul_le_mul_left _ (size u)) _).trans_eq
        (by simp [mul_comm])
    rw [Finset.sum_add_distrib]
    refine (Nat.add_le_add overheadSum attackSum).trans_eq ?_
    simp only [profile,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X]
    ring

noncomputable def seedProfile : MachineProfile :=
  ⟨seedSlice.cost.control, 0, C seedSlice.cost.slope * X + C seedSlice.cost.fixed⟩

noncomputable def framedProfile (p : MachineProfile) : MachineProfile :=
  PhysicalChildFanout.profile seedProfile (profile p)

attribute [local irreducible] seedSlice rootFrame seedBits in
theorem seedReader (a : ℕ → ℕ) :
    Nonempty (TapeMachine seedProfile (rootEncoding a) raw (fun u => seedBits (List.ofFn u.1))) := by
  obtain ⟨m⟩ := seedSlice.compileAtCost
  refine ⟨⟨m.machine,m.finiteAlphabet,m.controlBound,fun u =>
    seedSlice.cost.slope * (rootFrame u).length + seedSlice.cost.fixed,?_,?_⟩⟩
  · intro u
    have r := m.computes (rootFrame u)
    simp only [raw,id_eq,seedSlice_eval] at r
    exact r
  · intro n size
    calc
      _ ≤ ∑ _ : Root a, (seedSlice.cost.slope * n + seedSlice.cost.fixed) :=
        Finset.sum_le_sum fun u _ => Nat.add_le_add_right (Nat.mul_le_mul_left _ (size u)) _
      _ = _ := by simp [seedProfile,mul_comm]

/-- The parser receives the public setup seed and the attacker's actual output in one frame. -/
theorem framed {a : ℕ → ℕ} (A : Run a) {p : MachineProfile} (admitted : p.Admits a A) :
    Nonempty (TapeMachine (framedProfile p) (rootEncoding a) raw
      (fun u => frame (seedBits (List.ofFn u.1)) (attackOutput A u))) := by
  obtain ⟨seed⟩ := seedReader a
  obtain ⟨attack⟩ := replay A admitted
  obtain ⟨m⟩ := PhysicalChildFanout.pair seed attack
  exact ⟨⟨m.machine,m.finiteAlphabet,m.control,m.steps,m.computes,m.expected⟩⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryRootReplay
