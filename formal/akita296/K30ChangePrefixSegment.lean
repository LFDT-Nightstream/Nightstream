import K30ChangePrefixReads

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open NightstreamFPrime.Spec.Compression.Akita.Extract.Prefix
local notation "observe" => NightstreamFPrime.Spec.Compression.Akita.Extract.view
attribute [local instance] fieldAlgebra quadratic
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable {W : Type} {p : Path E W maxStages} {r : ℕ → Reply}

def Recorded (p : Path E W maxStages) (r : ℕ → Reply) :=
  ∀ k < 165, (p.reply k).map observe = some (r k)

theorem segment (recorded : Recorded p r) (k n : ℕ) (small : k+n ≤ 165) :
    (((p.rest.take (k+n)).drop k).map fun m => (observe m.1, m.2)) = moves p.wire r k n := by
  have size : 165 ≤ p.rest.length := by
    by_contra short
    have h := recorded 164 (by decide)
    simp [reply, List.getElem?_eq_none (show p.rest.length ≤ 164 by omega)] at h
  apply List.ext_getElem
  · simp only [List.length_map, List.length_drop, List.length_take, moves, List.length_ofFn]
    omega
  intro i hi hj
  simp only [moves, List.length_ofFn] at hj
  have lt : k+i < p.rest.length := by
    simp only [List.length_map, List.length_drop, List.length_take] at hi
    omega
  have h := recorded (k+i) (by omega)
  simp only [reply, List.getElem?_eq_getElem lt, Option.map_some, Option.some.injEq] at h
  simp only [moves, List.getElem_map, List.getElem_drop, List.getElem_take, List.getElem_ofFn,
    wire, List.getElem?_eq_getElem lt, Option.map_some, Option.getD_some, h]

variable (d : Deployment) {ends : Ends} (f : File ends) {Msg : Type} (parse : Reader Msg)
  (s : Supply) (point : Path E (Word d Msg) maxStages) (replies : ℕ → Reply)

abbrev track := ((decoder d parse).format s).track d.plan

def acceptsPages : Prop :=
  ∀ k, (page d f k).isSome → ∀ M : Type, ∀ [Nonempty M],
    parse.message M (point.wire k).body 0 = (reader d).message M (page d f k) 0

theorem finish : (track d parse s).front.finish = 109 := by
  change 0 + (List.replicate (27*4+1) rate).length = 109
  rw [List.length_replicate]

theorem root : (track d parse s).root = 165 :=
  (decoder d parse).start s d.plan

def middle : PrefixGame.Middle d.plan.setup d.steps :=
  (statement d f, (path d f).aggregate.tau)

theorem led (ok : Checks d f) (answers : Answers d f replies) (recorded : Recorded point replies)
    (pages : acceptsPages d f parse point)
    (first : (point.wire 0).state = signals d (state d () f)) :
    (track d parse s).front.game 0 point = .pure (some (middle d f)) := by
  let read := (decoder d parse).read
  have run := front d f ok (frontReads (a := input read point.wire replies) answers pages) 0
  change position read (Early.game (PrefixGame.lead d.plan.setup d.steps (fun _ _ => True)
    (deciderRuns d ((point.take 0).wire 0).state) 0)) (point.wire 0)
      (((point.rest.take (track d parse s).front.finish).drop 0).map fun m => (observe m.1, m.2)) = _
  rw [wire_take le_rfl, first, finish, segment recorded 0 109 (by decide)]
  exact run.position read point.wire replies 109 rfl

def result : Requests E :=
  claims f.arg (path d f).aggregate (d.plan.setup.vf d.steps) rfl

theorem result_weights (answers : Answers d f replies) :
    claims f.arg (withWeights (path d f).aggregate (weights d replies))
      (d.plan.setup.vf d.steps) rfl = result d f := by
  unfold result claims Split.request withWeights
  dsimp only
  rw [← answers.weights]
  rfl

theorem ended (ok : Checks d f) (answers : Answers d f replies) (recorded : Recorded point replies)
    (pages : acceptsPages d f parse point)
    (first : (point.wire 0).state = signals d (state d () f)) :
    (track d parse s).back.game (fun _ _ => 0) point = .pure (some (result d f)) := by
  let read := (decoder d parse).read
  have w : f.arg.rounds.1.val = 29 := ok.aggregate.witnessCount.trans d.plan.witness
  have t : f.arg.keyRounds.1.val = 25 := ok.aggregate.keyCount.trans d.plan.rounds
  have run := post _ _ _ rfl _ _ _ rfl (aggregate d f ok _ answers.weights) w t
    (postReads (a := input read point.wire replies) answers pages w t) 0 0
  rw [result_weights d f replies answers] at run
  let C := track d parse s
  have h : C.ran (point.take C.front.finish) = some (middle d f) := by
    rw [Track.ran_take, Track.ran, led d f parse s point replies ok answers recorded pages first]
    rfl
  change position read (C.backCheck (fun _ _ => 0) (C.ran (point.take C.front.finish)))
    (point.wire C.front.finish)
    (((point.rest.take C.root).drop C.front.finish).map fun m => (observe m.1, m.2)) = _
  rw [h, show C.front.finish = 109 from finish d parse s, show C.root = 165 from root d parse s,
    segment recorded 109 56 (by decide)]
  exact run.position read point.wire replies 56 rfl

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.segment
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.finish
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.root
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.led
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.result_weights
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.ended
