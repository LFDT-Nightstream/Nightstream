import ProtogaLattice.Proofs.History.Extraction.Stage.ExtractorTable
import ProtogaLattice.Proofs.History.Extraction.Stage.Indexed.Tape
import ProtogaLattice.Proofs.History.Extraction.Stage.Reach.Budget

/-!
# Uniform machine budgets for the original typed extractors on indexed tapes

HyperNova Lemma 18 and DR-018 A4. The profiles use the initial record support, a bound
on the root tape cardinality and a horizon. They apply before selecting the chain.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageIndexedRealization

open Protocols.IVC FiniteStageChain

variable (a : Application) (seed : List UInt8) (base : StageWire (a.lane seed).types)

noncomputable local instance : Fintype (RqC Params.v1Modulus 64) :=
  Fintype.ofInjective (fun x : RqC Params.v1Modulus 64 => x.coeff)
    (fun _ _ h => RqC.ext_coeff (congrFun h))

noncomputable def openingWidth : ℕ :=
  maxLength (fun o : Opening (2^19) => base.opening.encode o)

theorem opening_le (o : Opening (2^19)) : (base.opening.encode o).length ≤ openingWidth a seed base :=
  length_le_max _ o

def inputWidth (p : MachineProfile) (B depth : ℕ) := B + depth * p.tape.eval 0

noncomputable def stageProfile (p : MachineProfile) (s : Finset (StageReachBudget.Record a seed))
    (B depth : ℕ) : MachineProfile :=
  FiniteStageAdvance.boundedProfile (inputWidth p B depth)
    (max (StageReachBudget.width a seed base s depth) (max (inputWidth p B depth) (openingWidth a seed base)))

noncomputable def extractProfile (p : MachineProfile) (B depth : ℕ) : MachineProfile :=
  StageExtractorTable.profile (inputWidth p B depth) (openingWidth a seed base) (p.tape.eval 0)

theorem efficient_of_edges {T : Types} {S : Scheme T} {R : Relations T} {st : Stage T T.RunningWitness}
    {k : ℕ} (ch : Chain S R st k) (eff : (A : NifsAdversary T) → NifsExtractor A → Prop)
    (edges : ∀ i, eff (edgeAt ch i).parent.nifs (edgeAt ch i).extractor) : ch.Efficient eff := by
  induction ch with
  | nil => trivial
  | cons st e rest ih => exact ⟨edges 0,ih fun i => edges i.succ⟩

/-- The deterministic machines output each stage record, its fold claim, the exact parent
tape or the paired-tape opening. The randomized machines reproduce the original typed
extractor's outputs on the same parent tape and private coins. -/
theorem calibrated (p : MachineProfile) (s : Finset (StageReachBudget.Record a seed)) (B depth : ℕ)
    {st : StageReachBudget.State a seed} {k : ℕ} (ch : Chain (a.scheme seed) (a.relation seed) st k)
    (eff : ch.Efficient (extractorEfficient p base)) (root : Fintype.card st.Tape ≤ 2^B)
    (fits : k ≤ depth) (support : ∀ t, StageReachBudget.record a seed st t ∈ s) :
    AdmitsChain (StageIndexedTape.wire base) (stageProfile a seed base p s B depth) ch ∧
      ch.Efficient (extractorEfficient (extractProfile a seed base p B depth) (StageIndexedTape.wire base)) := by
  let w := StageIndexedTape.wire base
  let input := inputWidth p B depth
  let outputs := StageReachBudget.width a seed base s depth
  let opening := openingWidth a seed base
  let fitsTape (v : StageReachBudget.State a seed) := ∀ t : v.Tape, ((w.tape _).encode t).length ≤ input
  have tape (i : Fin (k+1)) : fitsTape (stageAt ch i) :=
    StageIndexedTape.width_le p base ch eff B root depth fits i
  have parent (i : Fin k) : fitsTape (edgeAt ch i).parent :=
    (congrArg fitsTape (parent_at ch i)).mpr (tape i.castSucc)
  have child (i : Fin k) : fitsTape ((edgeAt ch i).parent.next (a.scheme seed) (a.relation seed)
      (edgeAt ch i).extractor) :=
    (congrArg fitsTape (child_at ch i)).mpr (tape i.succ)
  have data (i : Fin (k+1)) := StageReachBudget.chain_outputs a seed base ch s depth fits support i
  have data_le : outputs ≤ max outputs (max input opening) := Nat.le_max_left ..
  have parent_le : input ≤ max outputs (max input opening) := (Nat.le_max_left ..).trans (Nat.le_max_right ..)
  have opening_le' : opening ≤ max outputs (max input opening) := (Nat.le_max_right ..).trans (Nat.le_max_right ..)
  constructor
  · constructor
    · intro i
      exact FiniteStageAdvance.realizes_with_bounds _ _ _ _ _ (tape i) fun t => ((data i t).1).trans data_le
    · intro i
      exact FiniteStageAdvance.realizes_with_bounds _ _ _ _ _ (tape i) fun t => ((data i t).2).trans data_le
    · intro i
      exact FiniteStageAdvance.realizes_with_bounds _ _ _ _ _ (child i) fun t => (parent i t.1).trans parent_le
    · intro i
      exact FiniteStageAdvance.realizes_with_bounds _ _ _ _ _ (child i) fun t => (opening_le a seed base _).trans opening_le'
  · apply efficient_of_edges
    intro i
    obtain ⟨n,repr,run,adm,_⟩ := efficient_at _ ch eff i
    exact StageExtractorTable.efficient w _ _ input opening (p.tape.eval 0) n (adm.1 0) repr
      (parent i) (fun _ _ => opening_le a seed base _)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageIndexedRealization
