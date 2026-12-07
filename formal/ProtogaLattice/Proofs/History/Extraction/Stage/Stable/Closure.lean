import ProtogaLattice.Proofs.History.Extraction.Stage.Bounded.Closure
import ProtogaLattice.Proofs.History.Extraction.Stage.Reach.Saturation
import ProtogaLattice.Proofs.Folding.Lane.Extraction.FoldEvidence
import ProtogaLattice.Proofs.IVC.Verifier.Clear.VerifierDepth

/-!
# Unbounded iteration on a finite pool with deterministic extractors

DR-018 A4 and HyperNova Lemma 18. The initial pending records bound how often
any reverse run can change its record. A singleton extractor coin type also
preserves the cardinality of the stage tape after each product.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StableStageClosure

open Protocols.IVC StageReachBudget

variable (a : Application) (seed : List UInt8) (initial : Finset (Record a seed)) (rootBits : ℕ)

noncomputable def scope : BoundedStageClosure.Scope (Record a seed) :=
  ⟨records a seed initial (StageReachSaturation.limit a seed initial), rootBits, 0⟩

def Supported (st : State a seed) : Prop :=
  Fintype.card st.Tape ≤ 2^rootBits ∧ ∀ t, record a seed st t ∈ (scope a seed initial rootBits).initial

variable (base : StageWire (a.lane seed).types) (extract : MachineProfile)

theorem admitted (st : State a seed) (h : Supported a seed initial rootBits st) :
    BoundedStageClosure.Admitted (scope a seed initial rootBits) extract 0 st :=
  BoundedStageClosure.start _ extract st h.1 h.2

/-- One stage and fold profile suffices for all iterations from the supported records.
Every efficient extractor in this closure uses zero private bits. -/
theorem closed (noCoins : extract.tape.eval 0 = 0) :
    Closed (a.scheme seed) (a.relation seed)
      (foldAdmitted (BoundedStageClosure.budget (scope a seed initial rootBits) base extract)
        (StageIndexedTape.wire base))
      (Supported a seed initial rootBits) (extractorEfficient extract (StageIndexedTape.wire base)) := by
  refine ⟨fun st h => BoundedStageClosure.nifs _ base extract (admitted a seed initial rootBits extract st h),?_⟩
  intro st E supported eff
  have coins := StageIndexedTape.coins_le extract (StageIndexedTape.wire base) E eff
  rw [noCoins,pow_zero] at coins
  constructor
  · change Fintype.card (st.Tape × E.Coins) ≤ 2^rootBits
    rw [Fintype.card_prod]
    simpa only [Nat.mul_one] using Nat.mul_le_mul supported.1 coins
  · intro t
    exact StageReachSaturation.closed a seed initial (supported.2 t.1) (E.run t.1 t.2)

theorem stage (st : State a seed) (h : Supported a seed initial rootBits st) :
    stageAdmitted (BoundedStageClosure.budget (scope a seed initial rootBits) base extract)
      (StageIndexedTape.wire base) st :=
  BoundedStageClosure.stage _ base extract (admitted a seed initial rootBits extract st h)

theorem initial_stage (st : State a seed) (card : Fintype.card st.Tape ≤ 2^rootBits)
    (supports : ∀ t, record a seed st t ∈ initial) : Supported a seed initial rootBits st := by
  refine ⟨card,fun t => ?_⟩
  exact (mem_records ..).mpr ⟨_,supports t,[],Nat.zero_le _,rfl⟩

theorem supported_at (noCoins : extract.tape.eval 0 = 0) {st : State a seed} {n : ℕ}
    (ch : Chain (a.scheme seed) (a.relation seed) st n)
    (eff : ch.Efficient (extractorEfficient extract (StageIndexedTape.wire base)))
    (start : Supported a seed initial rootBits st) (i : Fin (n+1)) :
    Supported a seed initial rootBits (FiniteStageChain.stageAt ch i) := by
  induction ch with
  | nil => exact start
  | cons st e rest ih =>
    refine Fin.cases start (fun j => ih eff.2 ?_ j) i
    exact (closed a seed initial rootBits base extract noCoins).next st e start eff.1

theorem clear_evidence (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness)
    (card : Fintype.card A.Tape ≤ 2^rootBits)
    (supports : ∀ t, record a seed (A.stage (a.scheme seed) fun _ _ w => w) t ∈ initial) :
    let wire := StageIndexedTape.wire (FoldEvidence.canonical seed a base)
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) 64,
      ch.Efficient (extractorEfficient (ConstantOutput.profile 2147483656) wire) ∧
      (∀ i, stageAdmitted (BoundedStageClosure.budget (scope a seed initial rootBits)
        (FoldEvidence.canonical seed a base) (ConstantOutput.profile 2147483656)) wire (FiniteStageChain.stageAt ch i)) ∧
      (ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card ≤
        (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card := by
  let w := FoldEvidence.canonical seed a base
  let p := ConstantOutput.profile 2147483656
  have closure := closed a seed initial rootBits w p (by simp [p,ConstantOutput.profile])
  have a1 := FoldEvidence.fixed seed a (StageIndexedTape.wire base)
    (BoundedStageClosure.budget (scope a seed initial rootBits) w p)
  obtain ⟨ch,eff,loss⟩ := FiniteDepthKnowledge.clearWitnessBoundOfAccepted a seed (StageAdmittedAt := fun _ => Supported a seed initial rootBits) a1
    (fun _ => closure.nifs) (fun _ => closure.next) A 64
    (initial_stage a seed initial rootBits _ card supports)
    (fun t => ClearVerifierDepth.accepted_steps a seed (A.claim t))
  refine ⟨ch,eff,fun i => stage a seed initial rootBits w p _
    (supported_at a seed initial rootBits w p (by simp [p, ConstantOutput.profile]) ch eff
      (initial_stage a seed initial rootBits _ card supports) i),?_⟩
  simp only [mul_zero,zero_mul,zero_add] at loss
  exact_mod_cast loss

abbrev Prover (a : Application) (seed : List UInt8) :=
  Adversary (a.lane seed).types (a.lane seed).types.RunningWitness

open Classical in
noncomputable def initialRecords (A : Prover a seed) : Finset (Record a seed) :=
  Finset.univ.image (record a seed (A.stage (a.scheme seed) fun _ _ w => w))

noncomputable def stageBudget (A : Prover a seed) : MachineProfile :=
  BoundedStageClosure.budget (scope a seed (initialRecords a seed A) (Nat.clog 2 (Fintype.card A.Tape)))
    (FoldEvidence.canonical seed a base) (ConstantOutput.profile 2147483656)

open Classical in
theorem history (A : Prover a seed) :
    let wire := StageIndexedTape.wire (FoldEvidence.canonical seed a base)
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) 64,
      ch.Efficient (extractorEfficient (ConstantOutput.profile 2147483656) wire) ∧
      (∀ i, stageAdmitted (stageBudget a seed base A) wire (FiniteStageChain.stageAt ch i)) ∧
      (ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card ≤
        (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card :=
  clear_evidence a seed (initialRecords a seed A) (Nat.clog 2 (Fintype.card A.Tape)) base A
    (Nat.le_pow_clog (by decide) _) (fun t => Finset.mem_image_of_mem _ (Finset.mem_univ t))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StableStageClosure
