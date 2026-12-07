import ProtogaLattice.Spec.Security.StateHash.KeyedStateHash
import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupEvidenceLimit

/-!
# Witness recovery charged to the seeded Module-SIS table
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BreakOnly

open Protocols.IVC OutputSupport
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable def select (wire : Wire) (seed : List UInt8) (raw : List Bool) : List Bool :=
  match (wire.statement seed).decode raw with
  | none => []
  | some ⟨a,c⟩ =>
    if c.steps = 0 then (wire.history seed a).encode []
    else (wire.solution seed).encode ⟨a, (FixedSetupKernel.exists_break a seed).choose⟩

theorem select_covers (wire : Wire) (depth : ℕ) (seed : List UInt8) (raw : List Bool)
    (miss : missingHistory wire depth seed raw (select wire seed raw)) :
    solutionWins wire seed (select wire seed raw) := by
  obtain ⟨a,c,decoded,_,accepted,absent⟩ := miss
  by_cases zero : c.steps = 0
  · simp only [select, decoded, ite_eq_left zero] at absent
    have holds := ((a.lane seed).verifyAccepts c.steps c.z0 c.zn c.proof).mp accepted
    have eq : c.zn = c.z0 := by
      cases h : c.proof with
      | none => simpa [Scheme.Accepts,h,zero] using holds
      | some p => simp [Scheme.Accepts,h,zero] at holds
    exact False.elim (absent ⟨[], ((wire.history seed a).canonical _ _).mpr rfl, by
      exact ⟨zero.symm, trivial, eq.symm⟩⟩)
  · simp only [select, decoded, ite_eq_right zero]
    exact ⟨a,_,((wire.solution seed).canonical _ _).mpr rfl,
      (FixedSetupKernel.exists_break a seed).choose_spec⟩

noncomputable def width (wire : Wire) (attack : MachineProfile) : ℕ :=
  Finset.univ.sup fun z : Seed => (strings (cap attack)).sup fun raw =>
    (select wire (List.ofFn z) raw).length

set_option maxRecDepth 4000 in
theorem select_le (wire : Wire) (attack : MachineProfile) (z : Seed) (raw : List Bool)
    (size : raw.length ≤ cap attack) :
    (select wire (List.ofFn z) raw).length ≤ width wire attack :=
  (Finset.le_sup (f := fun x => (select wire (List.ofFn z) x).length)
    ((mem_strings raw _).mpr size)).trans
    (Finset.le_sup (f := fun z : Seed => (strings (cap attack)).sup fun x =>
      (select wire (List.ofFn z) x).length) (Finset.mem_univ z))

/-- At any width covering the selected reports, the history miss probability is bounded by
the admitted Module-SIS reporter's success. The table charges its full pre-setup control. -/
theorem reduction (depth : ℕ) (wire : Wire) (attack : MachineProfile) (m : ℕ)
    (fits : width wire attack ≤ m) (bits : ℕ → ℕ) (A : Run bits) (adm : attack.Admits bits A) :
    ∃ E : Run (fun _ => 0), (TerminalTable.extractProfile attack 0 m).Admits (fun _ => 0) E ∧
      (TerminalTable.jointProfile attack 0 m).Admits (jointBits bits (fun _ => 0))
        (jointOutput A E reportEvidence) ∧
      advantage 32 (missingHistory wire depth) A E ≤
        evidenceChance 32 (jointOutput A E reportEvidence) (solutionWins wire) := by
  let f : TerminalTable.Renderer bits 0 := fun z r _ => select wire (List.ofFn z) (A (seedBits (List.ofFn z)) r)
  have size (z : Seed) (r : Coins (bits (seedBits (List.ofFn z)).length)) :
      (A (seedBits (List.ofFn z)) r).length ≤ cap attack :=
    output_le adm _ List.length_ofFn r
  obtain ⟨E,cost,joint,exactRun⟩ := TerminalTable.machines attack A adm 0 m f
    (fun z r _ => (select_le wire attack z _ (size z r)).trans fits)
  refine ⟨E,cost,joint,?_⟩
  rw [joint_output_chance]
  apply KeyedStateHash.advantage_mono_tapes
  intro z r v
  dsimp only [reportEvidence]
  rw [exactRun z r v]
  exact select_covers wire depth (List.ofFn z) _

/-- When the width covers the selected reports, the Module-SIS advantage bound at the
charged reporter profile also bounds the history miss probability. -/
theorem adaptive_history (depth : ℕ) (wire : Wire) (attack : MachineProfile) (m : ℕ) (δ : ℚ)
    (fits : width wire attack ≤ m)
    (msis : BoundedSuccess (solutionWins wire) (TerminalTable.jointProfile attack 0 m) δ) :
    ∀ (b : ℕ → ℕ) (A : Run b), attack.Admits b A → ∃ (eb : ℕ → ℕ) (E : Run eb),
      (TerminalTable.extractProfile attack 0 m).Admits eb E ∧
        advantage 32 (missingHistory wire depth) A E ≤ δ := by
  intro bits A adm
  obtain ⟨E,cost,joint,bound⟩ := reduction depth wire attack m fits bits A adm
  exact ⟨_,E,cost,bound.trans (msis _ _ joint)⟩

/-- A positive decoded statement for one framed application puts that application's
constant-sized solution frame inside the table's output cap. The joint profile therefore
admits one valid solution per seed, independently of whether the decoded claim verifies. -/
theorem framed_limit (base : Wire) (app : Encoding Application) (attack : MachineProfile)
    (z : Seed) (raw : List Bool) (size : raw.length ≤ cap attack)
    (a : Application) (c : TerminalReduction.ClaimAt a (List.ofFn z))
    (read : (base.statement (List.ofFn z)).decode raw = some ⟨a,c⟩)
    (positive : 0 < c.steps) (m : ℕ) (δ : ℚ)
    (fits : width (FramedMSIS.wire base app) attack ≤ m)
    (hard : BoundedSuccess (solutionWins (FramedMSIS.wire base app))
      (TerminalTable.jointProfile attack 0 m) δ) : 1 ≤ δ := by
  let wire := FramedMSIS.wire base app
  have selected : select wire (List.ofFn z) raw = FixedSetupEvidenceLimit.evidence wire a z := by
    have decoded : (wire.statement (List.ofFn z)).decode raw = some ⟨a,c⟩ := read
    simp only [select, decoded, ite_eq_right (Nat.ne_of_gt positive), FixedSetupEvidenceLimit.evidence]
  have length : (FixedSetupEvidenceLimit.evidence wire a z).length =
      2 * (app.encode a).length + 2147483649 := by
    unfold wire FixedSetupEvidenceLimit.evidence FramedMSIS.wire FramedMSIS.encode FramedMSIS.encodeAt
    rw [FramedMSIS.frame_length, seedBits_length, RqC.length_encodeVec]
    change 2 * (app.encode a).length + 1 + ((2^19)*512)*8 = _
    omega
  have room : FixedSetupEvidenceLimit.evidenceWidth wire a ≤ m := by
    rw [FixedSetupEvidenceLimit.framed_width, ← length, ← selected]
    exact (select_le wire attack z raw size).trans fits
  obtain ⟨C, admitted, success⟩ := FixedSetupEvidenceLimit.full_probability wire a
    (256 + 1 + attack.tape.eval 256 + 0) m (attack.tape + Polynomial.C 0) (by omega) room
  exact success.symm.le.trans (hard _ C admitted)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.BreakOnly
