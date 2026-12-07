import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.WordCredit

/-! # Loss from truncating a returned opening at the deployed permutation -/

namespace ProtogaLattice.Exec.IVC.CheckpointDeployedCutoff
open AdaptiveFoldGame CheckpointHistoryReplay CheckpointReachedPair CheckpointBlockWork
  CheckpointLimitedPath CheckpointPhysicalPair CheckpointDeployedMass LaneCost Finset Fintype
open scoped BigOperators Classical
open HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockFamily CheckpointSiteLaw
  CheckpointNestedBlock CheckpointBlockSampling CheckpointBlockVisit CheckpointUnusedSampler CheckpointPathProbe

def late {α : Type} (r : ℕ) (out : Option α × ℕ) : ℝ :=
  if r < out.2 ∧ out.1.isSome then 1 else 0

theorem first_tail {S V : Type} [Fintype S] [Nonempty S] (one : S → Option (Option V)) (r m : ℕ) :
    (𝔼 xs : Retry.Tape S (m+r), let v := firstValue one (m+r) xs; late r (v.1.join,v.2)) =
      reject one ^ r * (𝔼 xs : Retry.Tape S m, let v := firstValue one m xs; late 0 (v.1.join,v.2)) := by
  induction r with
  | zero => simp
  | succ r ih =>
    rw [Nat.add_succ,Retry.mean_step]
    have step (x : S) (xs : Retry.Tape S (m+r)) :
        (let v := firstValue one (m+r+1) (x,xs); late (r+1) (v.1.join,v.2)) =
        (if (one x).isNone then (1:ℝ) else 0) *
          (let v := firstValue one (m+r) xs; late r (v.1.join,v.2)) := by
      cases h : one x with
      | some v => simp [firstValue,h,late]
      | none => simp [firstValue,h,late]
    simp_rw [step,←mul_expect,←expect_mul,ih]
    change reject one * _ = _
    rw [pow_succ]
    ring

theorem map_first {S T V : Type} (probe : T → Option V) (draw : S → T) (n : ℕ) (xs : Retry.Tape S n) :
    firstValue probe n (mapTape draw n xs) = firstValue (probe ∘ draw) n xs := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨x,xs⟩ := xs
    cases h : probe (draw x) <;> simp [mapTape,firstValue,h,ih,Function.comp_apply]

theorem trial_tail {α : Type} {x : CheckpointPermutation.Block} {h : CheckpointBlockVisits.History}
    (p : Completion h) (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
    (read : World → Option α) (slack r m : ℕ) :
    (𝔼 bits, late r (trial p fresh room read slack (m+r) bits)) ≤
      reject (proposal p fresh room read slack) ^ r := by
  let b := key x h p
  let extra := padding b h slack
  let drawOne := draw b h room extra
  let one := proposal p fresh room read slack
  let n := m+r
  have law := Fintype.expect_equiv (coinsEquiv b h room slack n)
    (fun bits => late r (trial p fresh room read slack n bits))
    (fun raw => late r (attemptRun p fresh room read n (mapTape drawOne n raw))) (fun _ => rfl)
  rw [law]
  have mapped (raw : Retry.Tape _ n) :
      late r (attemptRun p fresh room read n (mapTape drawOne n raw)) =
        let v := firstValue one n raw; late r (v.1.join,v.2) := by
    unfold attemptRun cached
    dsimp only
    rw [map_first]
    rfl
  simp_rw [mapped]
  rw [first_tail]
  apply mul_le_of_le_one_right (pow_nonneg (expect_nonneg fun _ _ => by split <;> norm_num) _)
  apply expect_le univ_nonempty
  intro xs _
  dsimp only [late]
  split <;> norm_num

variable (setup : KeyInput) (c : Limits) (stage : Stage setup)
local notation "world" => CheckpointDeployedWorld.world
local notation "seed" => List.ofFn setup.seed
local notation "A" => submit setup stage
local notation "program" => CheckpointPairOpening.program setup.app seed A c.slack c.inner
local notation "count" => counted setup.app seed A c.slack c.inner

noncomputable def lateReturn (r : ℕ) : ℝ :=
  𝔼 b : c.Tape, if r < (count b world).2 ∧ ((program b).run world).isSome then (1:ℝ) else 0

theorem cutoff_tail (S L r : ℕ) (budget : MixedBound stage S)
    (fits : CheckpointPairFuel.limit (checkedBudget setup S) r ≤ L) :
    cutoffCorrection setup c stage L ≤ lateReturn setup c stage r := by
  apply expect_le_expect
  intro bits _
  split
  next changed =>
    obtain ⟨over,returned⟩ := (CheckpointCappedStage.changed_iff setup c stage L bits world).1 changed
    have cost := CheckpointPairMean.program_stops setup.app seed A (checkedBudget setup S) world c.slack c.inner bits
      (CheckpointReachedBudget.checked setup stage S budget)
    have late : r < (count bits world).2 := by
      by_contra! short
      exact (not_lt_of_ge ((cost.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ short) _)).trans fits)) over
    rw [ite_eq_left ⟨late,returned⟩]
    unfold score
    dsimp only
    split <;> split <;> norm_num
  next => split <;> norm_num

theorem tail_zero : lateReturn setup c stage c.inner = 0 := by
  unfold lateReturn
  have bound := fun bits => retries_le setup.app seed A c.slack c.inner bits world
  simp [Nat.not_lt_of_ge (bound _)]

open CheckpointBlockExposure CheckpointPermutation CheckpointFinalBlock RoK.SelectedCheckpoint
  RoK.PermQuery CheckpointWordCredit Protocols.IVC

attribute [local instance] Circuit.fact_nonSquare_v1
variable (f : File setup.app (List.ofFn setup.seed))
local notation "addr" => finalAddress setup f
local notation "P" => checkedTrace setup stage

noncomputable def rejectRate {α : Type} {x : CheckpointPermutation.Block} {h : CheckpointBlockVisits.History}
    (p : Completion h) (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
    (read : World → Option α) (slack : ℕ) : ℝ := reject (proposal p fresh room read slack)

noncomputable def siteRate (s : Site Block (Option (Row setup.app seed))) (agree : RoK.Agrees world s.before)
    (fresh : addr ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5) : ℝ :=
  rejectRate (x := addr) (h := s.before) ⟨world,agree⟩ fresh room (report setup.app seed addr s.next s.before) c.slack

theorem reached (S L r : ℕ) (budget : MixedBound stage S) (fits : CheckpointPairFuel.limit (checkedBudget setup S) r ≤ L)
    (tries : r ≤ c.inner) (pending : (StageProjection.split (stateAt setup stage world).2).2 = some f)
    (accepted : f.Accepted setup.lane.scheme (setup.app.relation seed))
    (space : ((P).trace (RoK.PermQuery.answer world)).length ≤ Params.v1Modulus^5) :
    ∃ s, (RoK.SelectedCheckpoint.inspect (CheckpointWordCredit.finalAddress setup f) (CheckpointWordCredit.checkedTrace setup stage) []).run (RoK.PermQuery.answer world) = .found s ∧
      ∃ (agree : RoK.Agrees world s.before) (fresh : addr ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5),
        stageMass setup c stage L ≤ 1 - openingCredit setup f c s agree fresh room +
          (if r = c.inner then 0 else siteRate setup c f s agree fresh room ^ r) := by
  obtain ⟨s,site,agree,fresh,room,bound⟩ := reached_bound setup stage f pending accepted c L space
  refine ⟨s,site,agree,fresh,room,?_⟩
  apply bound.trans
  apply add_le_add_right
  apply (cutoff_tail setup c stage S L r budget fits).trans
  split
  next eqn => simpa only [eqn,tail_zero] using (le_refl (0:ℝ))
  next =>
    obtain ⟨_,_,_,_,_,raw⟩ := CheckpointLiveMass.live setup stage f pending accepted
    let base : Completion s.before := ⟨world,agree⟩
    let read := report setup.app seed addr s.next s.before
    have point (bits : c.Tape) :
        (if r < (count bits world).2 ∧ ((program bits).run world).isSome then (1:ℝ) else 0) =
          late r (trial base fresh room read c.slack c.inner bits) := by
      have selected : count bits world =
          CheckpointPhysicalPair.resume base fresh room read c.slack c.inner bits (f,f.witness) := by
        unfold counted
        dsimp only
        rw [raw]
        dsimp only
        rw [site]
        exact dite_eq_left ⟨agree,fresh,room⟩
      simp only [CheckpointPairOpening.value,CheckpointPhysicalPair.run,selected,CheckpointPhysicalPair.resume,Option.isSome_map,late]
    unfold lateReturn
    simp_rw [point]
    let bound := fun n => (𝔼 bits, late r (trial base fresh room read c.slack n bits)) ≤
      reject (proposal base fresh room read c.slack) ^ r
    have smaller : bound (c.inner-r+r) := trial_tail base fresh room read c.slack r (c.inner-r)
    exact (congrArg bound (Nat.sub_add_cancel tries)).mp smaller

end ProtogaLattice.Exec.IVC.CheckpointDeployedCutoff
