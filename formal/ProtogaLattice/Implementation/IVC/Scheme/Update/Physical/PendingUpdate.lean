import ProtogaLattice.Proofs.History.Extraction.Stage.CanonicalStageWire
import ProtogaLattice.Implementation.Machines.Tapes.FramedEqual
import ProtogaLattice.Proofs.History.Extraction.Physical.ChildFanout
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.Tape

/-!
# Computing the successor of a physical extraction stage

HyperNova Appendix H.3, Lemma 18. The record update consumes the parent record and
extractor answer on the same tape. Its input distribution is induced by those two machines.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalPendingUpdate

open Protocols.IVC PhysicalRecursiveStage PhysicalChildFanout PhysicalTapeUpdate Turing

def bit : Encoding Bool where
  encode b := [b]
  decode
    | [b] => some b
    | _ => none
  canonical bs b := by
    cases bs with
    | nil => simp
    | cons h t => cases t <;> simp [eq_comm]

theorem comparison {α : Type} [DecidableEq α] (enc : Encoding α) :
    Nonempty (AffineMachine (controlSize FramedEqual.machine.tm) 2 1 (pairEncoding enc enc) bit
      (fun p => decide (p.1 = p.2))) := by
  refine ⟨⟨FramedEqual.machine, ?_, le_rfl, ?_⟩⟩
  · intro k
    change Finite (FramedEqual.Γ k)
    cases k <;> dsimp [FramedEqual.Γ] <;> infer_instance
  · rintro ⟨a,b⟩
    have eq : (enc.encode a = enc.encode b) ↔ a = b := (StageTapeExtent.encode_injective enc).eq_iff
    let bits := FoldProjectionMachine.frame (enc.encode a) (enc.encode b)
    change Nonempty (TM2OutputsInTime FramedEqual.machine.tm ((machineInput bits []).map id)
      (some ([decide (a=b)].map id)) (2*bits.length+1))
    rw [List.map_id, List.map_id]
    simpa only [bits, eq] using FramedEqual.outputs (enc.encode a) (enc.encode b)

def recordUpdate {T : Types} (S : Scheme T) (R : Relations T)
    (input : StageProjection.Result T × StagePhysicalCoins.Answer T) : StageProjection.Result T :=
  (input.1.1, input.1.2.advance S R input.2)

theorem closure_of_update {T : Types} (S : Scheme T) (R : Relations T) (base : StageWire T)
    (metadata : Encoding (StageProjection.Header T)) (control slope fixed : ℕ)
    (update : AffineMachine control slope fixed
      (pairEncoding (StageProjection.wire base metadata).stage base.opening)
      (StageProjection.wire base metadata).stage (recordUpdate S R)) :
    Closure S R (StageProjection.wire base metadata) FoldProjectionMachine.profile
      (fun p ext => PhysicalTapeUpdate.profile (childProfile p ext) control slope fixed) where
  nifs := framed_fold base metadata
  next st tape p ext k M ready := by
    obtain ⟨inputs⟩ := child_pair _ st tape k M ready
    exact thenRun inputs update

attribute [local instance] Circuit.fact_nonSquare_v1

def hashInputEquality (a : Application) (seed : List UInt8) :
    DecidableEq (HashInput (a.lane seed).types) := fun x y =>
  let enc := CanonicalStageWire.hashInput a seed
  decidable_of_iff (enc.encode x = enc.encode y) (StageTapeExtent.encode_injective enc).eq_iff

def run (a : Application) (seed : List UInt8) (bits : List Bool) : Option (List Bool) := do
  let stage := CanonicalStageWire.stage a seed
  let row ← (pairEncoding stage openingEncoding).decode bits
  let scheme := (a.lane seed).schemeWithEquality (hashInputEquality a seed)
  return stage.encode (recordUpdate scheme (a.relation seed) row)

theorem run_iff (a : Application) (seed : List UInt8) (bits output : List Bool) :
    let stage := CanonicalStageWire.stage a seed
    run a seed bits = some output ↔ ∃ row, (pairEncoding stage openingEncoding).encode row = bits ∧
      stage.encode (recordUpdate (a.scheme seed) (a.relation seed) row) = output := by
  let stage := CanonicalStageWire.stage a seed
  let eqScheme : (a.lane seed).schemeWithEquality (hashInputEquality a seed) = a.scheme seed :=
    congrArg (a.lane seed).schemeWithEquality (Subsingleton.elim _ _)
  change _ ↔ ∃ row, (pairEncoding stage openingEncoding).encode row = bits ∧ _
  unfold run
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq, eqScheme]
  exact exists_congr fun row => and_congr_left' ((pairEncoding stage openingEncoding).canonical bits row)

theorem hashInputs (a : Application) (seed : List UInt8) :
    let enc := CanonicalStageWire.hashInput a seed
    letI := (a.scheme seed).decEq
    Nonempty (AffineMachine (controlSize FramedEqual.machine.tm) 2 1 (pairEncoding enc enc) bit
      (fun pair => decide (pair.1 = pair.2))) := by
  let _ := (a.scheme seed).decEq
  exact comparison (CanonicalStageWire.hashInput a seed)

theorem canonicalClosure (a : Application) (seed : List UInt8) (control slope fixed : ℕ)
    (update : AffineMachine control slope fixed
      (pairEncoding (CanonicalStageWire.wire a seed).stage (CanonicalStageWire.wire a seed).opening)
      (CanonicalStageWire.wire a seed).stage (recordUpdate (a.scheme seed) (a.relation seed))) :
    Closure (a.scheme seed) (a.relation seed) (CanonicalStageWire.wire a seed) FoldProjectionMachine.profile
      (fun p ext => PhysicalTapeUpdate.profile (childProfile p ext) control slope fixed) :=
  closure_of_update (a.scheme seed) (a.relation seed) (CanonicalStageWire.wire a seed)
    (CanonicalStageWire.metadata a seed) control slope fixed update

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalPendingUpdate
