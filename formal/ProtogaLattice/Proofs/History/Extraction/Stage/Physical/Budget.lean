import ProtogaLattice.Proofs.History.Extraction.Adaptive.ScopedClosure
import ProtogaLattice.Proofs.History.Extraction.Stage.Indexed.Realization
import ProtogaLattice.Proofs.History.Extraction.Stage.Reach.Saturation

/-! # One stage-machine budget at every depth for singleton extractor coins

HyperNova Lemma 18 and DR-018 A4. On the indexed wire, a zero private-tape cap leaves
the tape width unchanged. The admitted root machine bounds the possible initial records,
and `Pending.advance` reaches a finite closed set from those records.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StagePhysicalBudget

open Protocols.IVC StageReachBudget

variable (a : Application) (seed : List UInt8) (base : StageWire (a.lane seed).types)

def rootWidth (p : MachineProfile) (bits : ℕ) : ℕ :=
  (Finset.range (bits+1)).sup (meanOutputBudget p)

open Classical in
noncomputable def initial (p : MachineProfile) (bits : ℕ) : Finset (Record a seed) :=
  (OutputSupport.strings (rootWidth p bits)).biUnion fun bs => (base.stage.decode bs).toFinset

theorem root_support (p : MachineProfile) (bits : ℕ) (st : State a seed)
    (card : Fintype.card st.Tape ≤ 2^bits) (admitted : stageAdmitted p (StageIndexedTape.wire base) st)
    (t : st.Tape) : record a seed st t ∈ initial a seed base p bits := by
  classical
  obtain ⟨run,budget,result⟩ := admitted
  let x := (StageIndexedTape.codec st.Tape).encode t
  let y := base.stage.encode (record a seed st t)
  have size : x.length ≤ bits := (StageIndexedTape.length_eq _ _).trans_le (Nat.clog_le_of_le_pow card)
  have computes : run x Fin.elim0 = y := result t
  have one := Finset.single_le_sum (s := Finset.univ) (f := fun r => (run x r).length)
    (fun _ _ => Nat.zero_le _) (Finset.mem_univ (Fin.elim0 : Fin 0 → Bool))
  have length : y.length ≤ meanOutputBudget p x.length := by
    simpa only [computes,pow_zero,mul_one] using one.trans (output_sum_le budget x)
  have capped := length.trans (Finset.le_sup (f := meanOutputBudget p)
    (Finset.mem_range.mpr (Nat.lt_succ_of_le size)))
  exact Finset.mem_biUnion.mpr ⟨y,(OutputSupport.mem_strings y _).mpr capped,
    Option.mem_toFinset.mpr ((base.stage.canonical _ _).mpr rfl)⟩

noncomputable def profile (p : MachineProfile) (bits : ℕ) : MachineProfile :=
  let roots := initial a seed base p bits
  let out := width a seed base roots (StageReachSaturation.limit a seed roots)
  FiniteStageAdvance.boundedProfile bits (max out (max bits (StageIndexedRealization.openingWidth a seed base)))

/-- A single profile chosen from the root machine's budget and the root tape bound
realizes each stage, fold claim, parent projection and extractor answer at arbitrary
depth. The original extractor coin types may be any types witnessed by their charged machines. -/
theorem all_depths (rootCost extractorCost : MachineProfile) (bits : ℕ)
    (zero : extractorCost.tape.eval 0 = 0) {st : State a seed}
    (root : stageAdmitted rootCost (StageIndexedTape.wire base) st) (card : Fintype.card st.Tape ≤ 2^bits)
    {n : ℕ} (ch : Chain (a.scheme seed) (a.relation seed) st n)
    (efficient : ch.Efficient (extractorEfficient extractorCost base)) :
    FiniteStageChain.AdmitsChain (StageIndexedTape.wire base) (profile a seed base rootCost bits) ch := by
  let roots := initial a seed base rootCost bits
  let source := StageIndexedRealization.stageProfile a seed base extractorCost roots bits n
  let target := profile a seed base rootCost bits
  have stages : FiniteStageChain.AdmitsChain (StageIndexedTape.wire base) source ch :=
    (StageIndexedRealization.calibrated a seed base extractorCost roots bits n ch efficient card le_rfl
      (root_support a seed base rootCost bits st card root)).1
  have control : source.control ≤ target.control := by
    simp only [source,target,StageIndexedRealization.stageProfile,StageIndexedRealization.inputWidth,
      zero,mul_zero,add_zero,profile,FiniteStageAdvance.boundedProfile,roots]
    gcongr
    exact StageReachSaturation.width_le a seed base _ n
  have lift {α β : Type} {input : Encoding α} {output : Encoding β} {f : α → β}
      (h : realizes source input output f) : realizes target input output f :=
    AdaptiveScopedClosure.realizes_control input output f source target rfl rfl control h
  exact ⟨fun i => lift (stages.stage i),fun i => lift (stages.nifs i),
    fun i => lift (stages.parent i),fun i => lift (stages.opening i)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StagePhysicalBudget
