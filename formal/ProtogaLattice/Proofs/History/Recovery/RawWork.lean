import ProtogaLattice.Proofs.History.Recovery.OutputBudget

/-! # Work and history extraction for a caller supplying only kind-14 proof bytes -/

namespace ProtogaLattice.Exec.IVC.Kind14RawWork
open Protocols.IVC AdaptiveFoldGame Kind14History Kind14Verifier
attribute [local instance] Circuit.fact_nonSquare_v1

variable (app : Application) (steps : UInt32) (start finish : List (Fin Params.v1Modulus))

def caller : Caller := fun _ bits => ⟨app,steps,start,finish,readOctets bits⟩

def falseFile (seed : List UInt8) (bits : List Bool) : Prop :=
  ∃ z : Seed, List.ofFn z = seed ∧
    let s := caller app steps start finish seed bits
    verifyV1 (s.key z) steps start finish s.file = some () ∧ ¬Kind14Work.hasRun s z

theorem on_bytes (z : Seed) (file : List UInt8) :
    falseFile app steps start finish (List.ofFn z) (seedBits file) ↔
      let s : Submission := ⟨app,steps,start,finish,some file⟩
      verifyV1 (s.key z) steps start finish (some file) = some () ∧ ¬Kind14Work.hasRun s z := by
  simp only [falseFile,caller,readOctets_seedBits,List.ofFn_inj,exists_eq_left]

def width := 8 * (30549 + 512 * FreshSpanPrefix.count app)

theorem length_eq (seed : List UInt8) (bits : List Bool) (hit : falseFile app steps start finish seed bits) :
    bits.length = width app := by
  obtain ⟨z,rfl,accepted,absent⟩ := hit
  let s := caller app steps start finish (List.ofFn z) bits
  obtain ⟨file,read⟩ := Option.isSome_iff_exists.mp (Kind14Work.file_present s z accepted absent)
  change readOctets bits = some file at read
  change verifyV1 (s.key z) steps start finish (readOctets bits) = some () at accepted
  rw [read] at accepted
  rw [← seedBits_readOctets read,seedBits_length,Kind14OutputBudget.accepted_length _ _ _ _ _ accepted,Nat.mul_comm]
  rfl

theorem work_floor (fits : ℕ → MachineProfile → Prop) (target : ℚ) :
    (⨅ w : {w : ℕ // ∃ p, fits w p ∧ target * width app ≤ (meanOutputBudget p 256 : ℚ)}, (w.val : ℕ∞)) ≤
      SeededWork.minimum (falseFile app steps start finish) fits target :=
  output_work_floor _ (width app) (by unfold width; omega)
    (fun seed out hit => (length_eq app steps start finish seed out hit).ge) fits target

theorem history_bound {a e : ℕ → ℕ} (A : Run a) (E : Run e) :
    evidenceChance 32 A (falseFile app steps start finish) ≤
      advantage 32 (missing (caller app steps start finish) 64) A E := by
  rw [← FoldSelection.ignores_extractor A E]
  apply advantage_mono
  rintro seed bits history ⟨z,rfl,accepted,absent⟩
  let s := caller app steps start finish (List.ofFn z) bits
  obtain ⟨z0,zn,p,_,_,_,accept⟩ := (acceptsV1 ..).mp accepted
  have cap := ClearVerifierDepth.accepted_steps s.app (List.ofFn z) ⟨s.steps.toNat,z0,zn,p⟩
    (((s.key z).lane.verifyAccepts ..).mpr accept)
  refine ⟨z,rfl,cap,accepted,?_⟩
  intro recovered
  obtain ⟨ws,initial,_,beginning,len,valid,last⟩ := (Kind14Arguments.returned_iff s z history accepted).mp recovered
  exact absent ⟨ws,initial,beginning,len,valid,last⟩

open HistoryChainLoss HistoryChainExperiment CompactRecursiveChain HistoryOpeningChain in
theorem chain_bound {a : ℕ → ℕ} (A : Run a)
    (ch : ExperimentChain (root (caller app steps start finish) A) 64) :
    let eligible := fun u => accepted 64 (root (caller app steps start finish) A u)
    evidenceChance 32 A (falseFile app steps start finish) ≤ firstFailureSum ch eligible +
      mass (fun t => eligible (origin ch t) ∧ PhysicalHistoryOutput.Evidence (ch.finalState.record t)) :=
  (history_bound app steps start finish A _).trans (history_loss (caller app steps start finish) A ch)

end ProtogaLattice.Exec.IVC.Kind14RawWork
