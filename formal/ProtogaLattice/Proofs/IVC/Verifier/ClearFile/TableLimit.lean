import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Machines
import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupEvidenceLimit
import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.Family
import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Advance

/-! # Full-seed lookup machines and the obstruction to seeded hardness at their price -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Protocols.IVC Kind14History FiniteStageAdvance CheckpointPrimitiveReports
  CheckpointChosenTape Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable def tablePrice (width : ℕ) : ℕ :=
  price (TabulatedControl.translated (boundedProfile 256 width))

theorem table_writes (out : Report) (width : ℕ) (fits : ∀ z, (out z).length ≤ width) :
    Writes (tablePrice width) out := by
  let table (x : Prefix 256) : List Bool :=
    if h : ∃ z : Seed, seedBits (List.ofFn z) = x.val then out h.choose else []
  have bounded (x : Prefix 256) : (table x).length ≤ width := by
    dsimp [table]
    split
    · exact fits _
    · exact Nat.zero_le _
  let run : Run (fun _ => 0) := fun x _ => table (take 256 x)
  obtain ⟨tape,cert,cost⟩ := table_admitted table
  have adm : (boundedProfile 256 width).Admits (fun _ => 0) run :=
    ⟨tape,cert,cost.trans (control_bound _ _ bounded)⟩
  refine ⟨_,run,le_rfl,TabulatedControl.admits_translated adm,?_⟩
  intro z
  let x := take 256 (seedBits (List.ofFn z))
  have eqn : x.val = seedBits (List.ofFn z) := List.take_of_length_le (input_length z).le
  have hit : ∃ y : Seed, seedBits (List.ofFn y) = x.val := ⟨z,eqn.symm⟩
  change table x = out z
  simp only [table,dite_eq_left hit,FixedSetupEvidenceLimit.public_injective (hit.choose_spec.trans eqn)]

theorem kernel_table_limit {w : ℕ} {δ : ℝ} (room : tablePrice (2^31) ≤ w)
    (hard : Hard kernelTest w δ) : 1 ≤ δ := by
  have valid (z : Seed) : ∃ out : List Bool, out.length ≤ 2^31 ∧ kernelTest z out := by
    obtain ⟨v,h⟩ := SeededKernelCoverage.exists_for_seed z
    exact ⟨seedBits (RqC.encodeVec v),by rw [seedBits_length,RqC.length_encodeVec]; decide,
      v,vectorRoundtrip (by decide) v,h⟩
  choose out width wins using valid
  obtain ⟨p,run,fit,adm,eqn⟩ := table_writes out _ width
  have bound := hard out ⟨p,run,fit.trans room,adm,eqn⟩
  simpa only [wins,ite_true,Fintype.expect_const] using bound

noncomputable def maxWidth {α β : Type} [Fintype α] [Fintype β] (out : α → β → Report) :=
  univ.sup fun t => univ.sup fun h => univ.sup fun z => (out t h z).length

theorem finite_writes {α β : Type} [Fintype α] [Fintype β] (out : α → β → Report) (t : α) (h : β) :
    Writes (tablePrice (maxWidth out)) (out t h) := by
  apply table_writes
  intro z
  unfold maxWidth
  apply Finset.le_sup_of_le (mem_univ t)
  apply Finset.le_sup_of_le (mem_univ h)
  apply Finset.le_sup_of_le (mem_univ z)
  exact le_rfl

variable {a : ℕ → ℕ} {A : Run a} (b : ReplayBudget) (src : ReplaySource A)

noncomputable def fullPrices : ReporterPrices where
  state _ := tablePrice (maxWidth (primitiveOutput b src hashBytes))
  accumulator _ := tablePrice (maxWidth (accumulatorOutput b src))
  kernel _ := tablePrice (2^31)

theorem full_machines : Machines b src (fullPrices b src) := by
  refine ⟨finite_writes _,finite_writes _,?_⟩
  intro t h
  apply table_writes _ (2^31)
  intro z
  unfold primitiveOutput program
  rw [RoK.OracleComp.run_map]
  generalize RoK.OracleComp.run _ _ = report
  rcases report with _ | ⟨key,pair|v⟩
  · exact Nat.zero_le _
  · exact Nat.zero_le _
  · simp only [vectorBytes,seedBits_length,RqC.length_encodeVec]
    decide

theorem full_price_limit (l : LossBudget) (bounds : PrimitiveBounds b (fullPrices b src) l) :
    1 ≤ l.kernelAt b.primitiveCalls :=
  kernel_table_limit le_rfl bounds.2.2

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
