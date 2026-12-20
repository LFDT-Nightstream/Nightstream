import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObservedRow
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicDraw

/-! # Private replay from a public log using independent finite packets -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost
open CheckpointFullOutput
open CheckpointPairFuel (limit)
open Delivery (publicWords chunks)
open CheckpointBlockChosen (record_calls)

structure Profile where
  retries : ℕ
  bits : ℕ

def budget := 978961 + 69615
def Profile.fuel (c : Profile) := limit budget c.retries
def Profile.width (c : Profile) := c.bits + publicWords c.fuel 6

variable (c : Profile)
abbrev Packets := Lazy.Tape 1024 6 c.fuel
def unpack : Word c.width ≃ Word c.bits × Packets c :=
  (Source.splitBits c.bits (publicWords c.fuel 6)).trans
    ((Equiv.refl _).prodCongr (chunks 6 c.fuel))

variable (key : KeyInput) (stage : Stage key) (i : Fin 64)
local notation "seed" => List.ofFn key.seed
local notation "a" => key.app
local notation "A" => atFold key stage i
local notation "obs" => observation key stage i
local notation "P" => evidencePlan a seed A 16 c.retries c.retries budget 4
local notation "h" => fun p : World => RoK.OracleComp.trace (obs) p

noncomputable def replay (log : Hist Block) (u : Word c.bits) (b : Packets c) :=
  (Lazy.run blockCodec 6 (P u) log c.fuel b).bind Prod.fst

noncomputable def respond (log : Hist Block) (w : Word c.width) :=
  replay c key stage i log (unpack c w).1 (unpack c w).2

noncomputable def emitted (p : World) (w : Word c.width) :=
  respond c key stage i ((h) p) w

variable (p : World)
def compatible : CheckpointFullOutput.Completion ((h) p) :=
  ⟨p,fun _ he => (RoK.OracleComp.eq_of_mem_trace he).symm⟩

theorem emitted_valid (w : Word c.width) :
    Delivery.FromRow (result A (environment a seed p)) (emitted c key stage i p w) := by
  intro e hit
  obtain ⟨out,got,eq⟩ := Option.bind_eq_some_iff.mp hit
  obtain ⟨_,q,real⟩ := realized blockCodec 6 (P (unpack c w).1) (compatible key stage i p)
    c.fuel (unpack c w).2 out got
  have same := observed_result key stage i p q.val q.property
  rw [same]
  have law := congrArg Prod.fst real
  rw [Lazy.record,Prod.fst, evidence_value] at law
  exact Delivery.delivered_valid a seed A 16 c.retries c.retries budget 4 c.bits q.val (unpack c w).1 e
    (law.trans eq)

theorem observed_length (bound : MixedBound stage 978961) :
    ((h) p).length ≤ budget :=
  (CheckpointPermutation.trace_bound p (observation_bound key stage i 978961 bound)).trans
    (by decide +kernel)

theorem evidence_length (u : Word c.bits) (bound : MixedBound stage 978961) :
    ((P u).trace p).length ≤ c.fuel := by
  rw [evidencePlan,RoK.OracleComp.trace_map,record_calls]
  exact plan_size a seed A 16 c.retries budget u p
    (projection_budget a seed _ 978961 (pending_budget key stage _ bound) i)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
