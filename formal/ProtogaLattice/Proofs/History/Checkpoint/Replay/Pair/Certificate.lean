import ProtogaLattice.Proofs.History.Checkpoint.Tree.FixedRow
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Comparison

/-! # Binding evidence from two forward replays of one final challenge -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairCertificate
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockFamily
  CheckpointNestedBlock CheckpointPhysicalPair CheckpointPairProgram CheckpointBlockLeaf
open RoK.SelectedCheckpoint RoK.PermQuery OracleComp OracleSpec
variable (a : Application) (seed : List UInt8)

noncomputable def leaf (r : Row a seed) (w : Words) : Leaf :=
  (RqC.toRq (CheckpointFinalEntry.decode w), fun j => RqC.toRq (r.2 j))

noncomputable abbrev first (v : Reading a seed) := leaf a seed v.original (finalWords v.old)
noncomputable abbrev second (v : Reading a seed) := leaf a seed v.alternate v.replacement

theorem support (p : World) (A : Producer a seed) (slack n : ℕ) (bits : Retry.Tape (Coin slack) n)
    (v : Reading a seed) (hit : (CheckpointPairProgram.run a seed A slack n bits).run p = some v) :
    Bounded a seed v.original.1 (first a seed v) ∧ Bounded a seed v.alternate.1 (second a seed v) ∧
      (first a seed v).1 ≠ (second a seed v).1 ∧
      (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) = some v.original ∧
      (CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p →
        HistoryAdaptiveFork.checkpoint a seed v.original.1 = HistoryAdaptiveFork.checkpoint a seed v.alternate.1) := by
  rw [CheckpointPairProgram.value] at hit
  obtain ⟨pair,ret,rfl⟩ := Option.map_eq_some_iff.mp hit
  let B := forward (checkedProgram a seed A)
  unfold counted at ret
  dsimp only at ret
  split at ret
  next => contradiction
  next orig raw =>
    split at ret <;> try contradiction
    next s site =>
      split at ret
      next live =>
        let x := finalInput a seed orig.1 p
        let read := report a seed x s.next s.before
        let base : Completion s.before := ⟨p,live.1⟩
        change (trial base live.2.1 live.2.2 read slack n bits).1.map (fun v => (orig,v)) = some pair at ret
        obtain ⟨⟨q,alt⟩,got,rfl⟩ := Option.map_eq_some_iff.mp ret
        obtain ⟨yes,agree,_,distinct⟩ := attempt_result base live.2.1 live.2.2 read n (trialTape base live.2.2 slack n bits) q alt got
        obtain ⟨suffix,address,_⟩ := (report_iff a seed x s.next s.before q alt).mp yes
        have loc : (locate x B []).run (RoK.PermQuery.answer p) = .found s := by simpa [inspect] using site
        have whole := ((located x B [] p (by simp [RoK.Agrees]) (by simp) s loc).2.2 q agree).1
        have checked (w : World) (r : Row a seed) (h : B.run (RoK.PermQuery.answer w) = some r) :
            Bounded a seed r.1 (leaf a seed r (finalWords (fileOutput a seed w r.1))) := by
          have ok := CheckpointLeaf.bounded a seed _ r (verified_check a seed w A r (CheckpointFixedRow.verified_output a seed w A r h))
          have eqn : CheckpointLeaf.read a seed (leafOracle a seed w) r = leaf a seed r (finalWords (fileOutput a seed w r.1)) :=
            Prod.ext (leaf_challenge a seed w r) rfl
          exact eqn ▸ ok
        refine ⟨checked p orig raw,?_,fun eqn => distinct (RqC.toRq_injective eqn.symm),raw,?_⟩
        · have b := checked q alt (whole.trans suffix)
          change Bounded a seed alt.1 (leaf a seed alt (finalWords (q x)))
          simpa only [fileOutput,address] using b
        · intro clean
          have ok := CheckpointFixedRow.verified_output a seed p A orig raw
          exact (CheckpointBlockOpening.attempt_match a seed A orig s base ok clean site live.2.1 live.2.2 n
            (trialTape base live.2.2 slack n bits) q alt got).2.2.2.1
      next => contradiction

def Matches (f g : File a seed) : Prop := f.running.cm = g.running.cm ∧ f.fresh.1 = g.fresh.1

attribute [local irreducible] Params.nega64ChallengeSet

theorem transport {f g : File a seed} {l : Leaf} (eqn : Matches a seed f g)
    (b : Bounded a seed g l) : Bounded a seed f l :=
  ⟨b.1,by rw [eqn.1,eqn.2]; exact b.2.1,b.2.2⟩

noncomputable def evidence (v u : Reading a seed) :=
  CheckpointKernelCheck.difference (first a seed v) (second a seed v) (second a seed u)

theorem binding (p : World) (A : Producer a seed) (slack n : ℕ)
    (left right : Retry.Tape (Coin slack) n) (v u : Reading a seed)
    (hv : (CheckpointPairProgram.run a seed A slack n left).run p = some v)
    (hu : (CheckpointPairProgram.run a seed A slack n right).run p = some u)
    (same : Matches a seed v.original.1 v.alternate.1)
    (other : Matches a seed v.original.1 u.alternate.1)
    (off : ¬CheckpointTreeRows.OnLine (first a seed v) (second a seed v) (second a seed u)) :
    CheckpointKernelCheck.kernel a seed (evidence a seed v u) = true := by
  obtain ⟨bl,bv,ne,_⟩ := support a seed p A slack n left v hv
  have bz := (support a seed p A slack n right u hu).2.1
  exact (CheckpointPairComparison.third a seed _ _ _ _ bl (transport a seed same bv)
    (transport a seed other bz) ne).resolve_left off

variable (A : Producer a seed) (slack n L : ℕ) (left right : Retry.Tape (Coin slack) n)

noncomputable abbrev attemptPair (bits : Retry.Tape (Coin slack) n) :=
  CheckpointPairFuel.cutoff L (CheckpointPairProgram.run a seed A slack n bits)

noncomputable def reportKernel :=
  (attemptPair a seed A slack n L left).bind fun
    | none => .pure none
    | some v => (fun result => result.bind fun u =>
        let w := evidence a seed v u
        if CheckpointKernelCheck.kernel a seed w then some w else none) <$> attemptPair a seed A slack n L right

theorem calls : (reportKernel a seed A slack n L left right).QueryBound (L+L) := by
  apply (CheckpointPairFuel.cutoff_bound L _).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro result _
  cases result with
  | none => exact .pure _ _
  | some v => exact (CheckpointPairFuel.cutoff_bound L _).map

theorem uncapped (p : World) (b : Retry.Tape (Coin slack) n) (r : Reading a seed)
    (h : (attemptPair a seed A slack n L b).run p = some r) :
    (CheckpointPairProgram.run a seed A slack n b).run p = some r := by
  by_cases fits : ((CheckpointPairProgram.run a seed A slack n b).trace p).length ≤ L
  · exact (CheckpointPairFuel.cutoff_value p L _ fits).symm.trans h
  · have absurd := (CheckpointCappedStage.exhausted p L _ (lt_of_not_ge fits)).symm.trans h
    cases absurd

theorem reports (p : World) (v u : Reading a seed)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (hu : (attemptPair a seed A slack n L right).run p = some u)
    (same : Matches a seed v.original.1 v.alternate.1)
    (other : Matches a seed v.original.1 u.alternate.1)
    (off : ¬CheckpointTreeRows.OnLine (first a seed v) (second a seed v) (second a seed u)) :
    let w := evidence a seed v u
    (reportKernel a seed A slack n L left right).run p = some w ∧ (a.relation seed).breaks w := by
  have win := binding a seed p A slack n left right v u (uncapped a seed A slack n L p left v hv) (uncapped a seed A slack n L p right u hu) same other off
  exact ⟨by simp only [reportKernel,RoK.OracleComp.run_bind,hv,RoK.OracleComp.run_map,hu,Option.bind_some,win,ite_true],
    (CheckpointKernelCheck.kernel_iff a seed _).mp win⟩

end ProtogaLattice.Exec.IVC.CheckpointPairCertificate
