import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Compare

/-! # Bounding a returned pair at the retained initial address by checkable binding evidence -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayMatch
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockFamily
  CheckpointNestedBlock CheckpointPairCertificate CheckpointPairProgram CheckpointBlockLeaf CheckpointReplayResidual
  CheckpointPhysicalReport CheckpointBlockMatch CheckpointReplayCompare
open RoK.SelectedCheckpoint
variable (a : Application) (seed : List UInt8) (v u : Reading a seed)

def digestBytes (f g : File a seed) := encode (.digest f.running g.running)

theorem checked_digest (f g : File a seed) (hit : CheckpointTerminalRows.DigestCollision a seed f g) :
    checkBytes a seed (digestBytes a seed f g) = true :=
  (checkBytes_encode ..).trans ((digest_iff ..).mpr hit)

theorem pair_match (r : Reading a seed)
    (key : HistoryAdaptiveFork.checkpoint a seed r.original.1 = HistoryAdaptiveFork.checkpoint a seed r.alternate.1) :
    Matches a seed r.original.1 r.alternate.1 ∨ checkBytes a seed (digestBytes a seed r.original.1 r.alternate.1) = true := by
  obtain ⟨digest,fresh⟩ := HistoryAdaptiveFork.checkpoint_commitments a seed _ _ key
  by_cases same : r.original.1.running = r.alternate.1.running
  · exact Or.inl ⟨congrArg _ same,fresh⟩
  · exact Or.inr (checked_digest a seed _ _ ⟨same,digest⟩)

variable (A : Producer a seed) (slack n L : ℕ)
  (p q : World) (left right : Retry.Tape (Coin slack) n)
  (hv : (attemptPair a seed A slack n L left).run p = some v)
  (hu : (attemptPair a seed A slack n L right).run q = some u)

def digestReports := [digestBytes a seed v.original.1 v.alternate.1,digestBytes a seed u.original.1 u.alternate.1,
  digestBytes a seed v.original.1 u.original.1]

include hv hu in
theorem matching (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (s : Site Block (Option (Row a seed)))
    (site : (inspect (initialAddress a seed p v) (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (sameAddr : initialAddress a seed p v = initialAddress a seed q u) :
    (fileStatement a seed v.original.1 = fileStatement a seed u.original.1 ∧ compatible a seed v u) ∨
      ∃ b ∈ digestReports a seed v u, checkBytes a seed b = true := by
  obtain ⟨rawP,keyP⟩ := (support a seed p A slack n left v (uncapped a seed A slack n L p left v hv)).2.2.2
  obtain ⟨rawQ,keyQ⟩ := (support a seed q A slack n right u (uncapped a seed A slack n L q right u hu)).2.2.2
  have one := CheckpointFixedRow.verified_output a seed p A v.original rawP
  have two := CheckpointFixedRow.verified_output a seed q A u.original rawQ
  rcases pair_match a seed v (keyP cleanP) with m | win
  · rcases pair_match a seed u (keyQ cleanQ) with k | win
    · rcases (CheckpointInitialBlock.matching a seed A p q v.original u.original s one two cleanP cleanQ site agree sameAddr).2 with st | collision
      · have run : v.original.1.running = u.original.1.running := congrArg (fun z => z.acc) st
        have cm : v.original.1.running.cm = u.original.1.running.cm := congrArg _ run
        have fr : v.original.1.fresh.1 = u.original.1.fresh.1 := congrArg (fun z => z.fresh) st
        exact Or.inl ⟨st,m,⟨cm,fr⟩,cm.trans k.1,fr.trans k.2⟩
      · exact Or.inr ⟨_,by simp [digestReports],checked_digest a seed _ _ collision⟩
    · exact Or.inr ⟨_,by simp [digestReports],win⟩
  · exact Or.inr ⟨_,by simp [digestReports],win⟩

open Finset Fintype CheckpointInitialWalk CheckpointInitialResample
open scoped Classical BigOperators

noncomputable def retainedRoot (o : Option (Reading a seed)) : ℝ :=
  match o with
  | none => 0
  | some y => if Clean a seed (guardedRun a seed A) q ∧ initialAddress a seed p v = initialAddress a seed q y then
      vanishes a seed y q else 0

noncomputable def report (v u : Reading a seed) :=
  ((digestReports a seed v u).find? (checkBytes a seed)).orElse (fun _ => compareReport a seed v u)

theorem report_checked (b : List UInt8) (returned : report a seed v u = some b) :
    checkBytes a seed b = true := by
  unfold report at returned
  cases h : (digestReports a seed v u).find? (checkBytes a seed) with
  | none =>
    rw [h,Option.orElse_none] at returned
    exact List.find?_some (p := checkBytes a seed) returned
  | some found =>
    rw [h,Option.orElse_some] at returned
    cases Option.some.inj returned
    exact List.find?_some h

noncomputable def reportRate (o : Option (Reading a seed)) : ℝ :=
  if (o.bind (report a seed v)).isSome then 1 else 0

include hv in
theorem pointwise (clean : Clean a seed (guardedRun a seed A) p)
    (s : Site Block (Option (Row a seed)))
    (site : (inspect (initialAddress a seed p v) (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) :
    let out := (attemptPair a seed A slack n L right).run q
    retainedRoot a seed v A p q out ≤ vanishes a seed v q + reportRate a seed v out := by
  intro out
  have bounds (y) : 0 ≤ vanishes a seed y q ∧ vanishes a seed y q ≤ 1 := by
    dsimp only [vanishes]; split <;> norm_num
  have lo : 0 ≤ reportRate a seed v out := by unfold reportRate; split <;> norm_num
  cases h : out with
  | none => rw [h] at lo; exact add_nonneg (bounds v).1 lo
  | some y =>
    have hu : (attemptPair a seed A slack n L right).run q = some y := h
    simp only [retainedRoot]
    split
    next kept =>
      by_cases hit : (report a seed v y).isSome
      · simp only [reportRate,Option.bind_some,ite_eq_left hit]; linarith [(bounds y).2,(bounds v).1]
      · have empty := Option.not_isSome_iff_eq_none.mp hit
        change ((digestReports a seed v y).find? (checkBytes a seed)).orElse _ = none at empty
        have none : (digestReports a seed v y).find? (checkBytes a seed) = none := by
          cases d : (digestReports a seed v y).find? (checkBytes a seed) with
          | none => rfl
          | some val => simp [d] at empty
        rw [none,Option.orElse_none] at empty
        rcases matching a seed v y A slack n L p q left right hv hu clean kept.1 s site agree kept.2 with compatible | found
        · have noWin : ∀ b ∈ [kernelBytes a seed v (first a seed y),kernelBytes a seed v (second a seed y)], checkBytes a seed b ≠ true :=
            List.find?_eq_none.mp empty
          rcases changing a seed v y A slack n L p q left right hv hu compatible.2 with eqn | one | two
          · rw [h] at lo
            rw [same_residual a seed v y q compatible.1 eqn]
            exact le_add_of_nonneg_right lo
          · exact (noWin _ (List.mem_cons_self ..) one).elim
          · exact (noWin _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)) two).elim
        · obtain ⟨b,mem,yes⟩ := found
          exact (List.find?_eq_none.mp none b mem yes).elim
    next => rw [h] at lo; linarith [(bounds v).1]

attribute [local irreducible] retainedRoot reportRate vanishes withRates sample CheckpointPairProgram.run
include hv in
theorem resampled_rerun (clean : Clean a seed (guardedRun a seed A) p)
    (miss : ¬v.original.1.Extracted (a.relation seed) (asOpening (CheckpointReplayResidual.recovered a seed v)))
    (padding : ℕ) (retry : CheckpointWalkTrial.Coin padding → Retry.Tape (Coin slack) n) :
    let x := initialAddress a seed p v
    let cs := profile p x
    ∃ s, (inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ agree : RoK.Agrees p s.before, ∀ ok : FreshProfile s.before x cs,
        checkBytes a seed (digestBytes a seed v.original.1 v.alternate.1) = true ∨
        let world := fun b => (withRates ok ⟨p,agree,rfl⟩ (sample padding b)).val
        let out := fun b => (attemptPair a seed A slack n L (retry b)).run (world b)
        (𝔼 b, retainedRoot a seed v A p (world b) (out b)) ≤ 27/(Params.v1Modulus:ℝ)^2 + 1/2^padding +
          𝔼 b, reportRate a seed v (out b) := by
  intro x cs
  obtain ⟨s,site,agree,law⟩ := resampled a seed A slack n L p left v hv clean miss padding
  refine ⟨s,site,agree,fun ok => ?_⟩
  rcases law ok with coll | small
  · exact Or.inl coll
  right
  intro world out
  let base : CheckpointInitialResample.Completion s.before x cs := ⟨p,agree,rfl⟩
  have shared b : RoK.Agrees (world b) s.before := (realized ok base (sample padding b)).1
  have all := expect_le_expect (s := univ) (fun b _ => pointwise a seed v A slack n L p (world b) left (retry b) hv clean s site (shared b))
  change (𝔼 b, retainedRoot a seed v A p (world b) (out b)) ≤ (𝔼 b, (vanishes a seed v (world b) + reportRate a seed v (out b))) at all
  rw [expect_add_distrib] at all
  exact all.trans (add_le_add_left small _)

end ProtogaLattice.Exec.IVC.CheckpointReplayMatch
