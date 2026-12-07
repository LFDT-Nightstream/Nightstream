import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupKernel
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Terminal.Reduction
import ProtogaLattice.Proofs.Security.Evidence.Lane

/-!
# Seeded Module-SIS evidence at a finite-table budget

DR-018 A3. The mathematical existence of a short kernel element at each setup gives a
nonuniform table for the complete 32-byte seed space. Its quoted profile depends on the
maximum bit length of the chosen canonical evidence across all seeds.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FixedSetupEvidenceLimit

open Protocols.IVC

abbrev Seed := Fin 32 → UInt8

noncomputable def evidence (wire : Wire) (a : Application) (z : Seed) : List Bool :=
  (wire.solution (List.ofFn z)).encode ⟨a,(FixedSetupKernel.exists_break a (List.ofFn z)).choose⟩

noncomputable def evidenceWidth (wire : Wire) (a : Application) : ℕ :=
  Finset.univ.sup fun z : Seed => (evidence wire a z).length

theorem wins (wire : Wire) (a : Application) (z : Seed) :
    solutionWins wire (List.ofFn z) (evidence wire a z) :=
  ⟨a,_,((wire.solution _).canonical ..).mpr rfl,(FixedSetupKernel.exists_break a _).choose_spec⟩

theorem framed_width (base : Wire) (app : Encoding Application) (a : Application) :
    evidenceWidth (FramedMSIS.wire base app) a = 2 * (app.encode a).length + 2147483649 := by
  have each (z : Seed) : (evidence (FramedMSIS.wire base app) a z).length =
      2 * (app.encode a).length + 2147483649 := by
    unfold evidence FramedMSIS.wire FramedMSIS.encode FramedMSIS.encodeAt
    rw [FramedMSIS.frame_length,seedBits_length,RqC.length_encodeVec]
    change 2 * (app.encode a).length + 1 + ((2^19)*512)*8 = _
    omega
  unfold evidenceWidth
  simp only [each,Finset.sup_const,Finset.univ_nonempty]

theorem public_injective : Function.Injective (fun z : Seed => seedBits (List.ofFn z)) := by
  intro u v eq
  have h := congrArg readOctets eq
  rw [readOctets_seedBits,readOctets_seedBits] at h
  exact List.ofFn_injective (Option.some.inj h)

/-- One profile is fixed over all setups. Its finite table may depend on the application
and wire; the seed selects the row after setup. -/
theorem full_probability (wire : Wire) (a : Application) (limit m : ℕ) (p : Polynomial ℕ)
    (room : 257 ≤ limit) (width : evidenceWidth wire a ≤ m) :
    ∃ A : Run (fun _ => 0), (TerminalTable.profile limit m p).Admits (fun _ => 0) A ∧
      evidenceChance 32 A (solutionWins wire) = 1 := by
  classical
  let f : Run (fun _ => 0) := fun x _ =>
    if h : ∃ z : Seed, seedBits (List.ofFn z) = x then evidence wire a h.choose else []
  have atSeed (z : Seed) (r : Fin 0 → Bool) : f (seedBits (List.ofFn z)) r = evidence wire a z := by
    have h : ∃ y : Seed, seedBits (List.ofFn y) = seedBits (List.ofFn z) := ⟨z,rfl⟩
    simp only [f,dite_eq_left h,public_injective h.choose_spec]
  refine ⟨f,TerminalTable.admits f limit m p (fun _ => Nat.zero_le _) ?_ ?_,?_⟩
  · intro x r
    unfold f
    split
    next h => exact (Finset.le_sup (f := fun z : Seed => (evidence wire a z).length) (Finset.mem_univ h.choose)).trans width
    next => exact Nat.zero_le _
  · intro x r long
    unfold f
    split
    next h =>
      obtain ⟨z,rfl⟩ := h
      simp only [machineInput,List.length_append,List.length_map,List.length_singleton,List.length_ofFn,seedBits_length] at long
      omega
    next => rfl
  · have all (z : Seed) : (Finset.univ.filter fun r : Fin 0 → Bool =>
        solutionWins wire (List.ofFn z) (f (seedBits (List.ofFn z)) r)) = Finset.univ :=
      Finset.filter_true_of_mem fun r _ => atSeed z r ▸ wins wire a z
    simp only [evidenceChance,all,Finset.card_univ,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,
      pow_zero,Nat.cast_one,div_one,Finset.sum_const,nsmul_eq_mul,mul_one]
    exact div_self (by positivity)

theorem table_limit (wire : Wire) (a : Application) (δ : ℚ)
    (hard : BoundedSuccess (solutionWins wire) (TerminalTable.profile 257 (evidenceWidth wire a) 0) δ) :
    1 ≤ δ := by
  obtain ⟨A,admitted,one⟩ := full_probability wire a 257 (evidenceWidth wire a) 0 le_rfl le_rfl
  exact one.symm.le.trans (hard _ A admitted)

theorem joint_limit (depth : ℕ) (wire : Wire) (attack : MachineProfile) (a : Application) (δ : ℚ)
    (fits : evidenceWidth wire a ≤ TerminalReduction.bound depth wire attack)
    (hard : BoundedSuccess (solutionWins wire) (TerminalReduction.jointProfile depth wire attack) δ) : 1 ≤ δ := by
  obtain ⟨A,admitted,one⟩ := full_probability wire a (256 + 1 + attack.tape.eval 256 + 0)
    (TerminalReduction.bound depth wire attack) (attack.tape + Polynomial.C 0) (by omega) fits
  exact one.symm.le.trans (hard _ A admitted)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FixedSetupEvidenceLimit
