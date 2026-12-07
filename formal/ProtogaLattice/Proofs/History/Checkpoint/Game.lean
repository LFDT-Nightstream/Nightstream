import ProtogaLattice.Proofs.History.Extraction.Fork.Words
import VCVio.CryptoFoundations.ReplayFork
import VCVio.OracleComp.SimSemantics.SimulateQ

/-! # Two independent continuations at a reached final fold request -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryCheckpointGame

open OracleComp OracleSpec HistoryFoldFork Protocols.IVC
open scoped ENNReal
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] forkOutput wordEquiv
set_option maxRecDepth 4000

abbrev Spec := (unifSpec + (Unit →ₒ Block)) + (Unit →ₒ Index)
abbrev finalRequest : (ℕ ⊕ Unit) ⊕ Unit := .inr ()

noncomputable abbrev wordMeasure : UniformAnswerMeasure Spec := by
  letI : Nonempty Block := ⟨⟨0,by decide⟩⟩
  letI : UniformAnswerMeasure (Unit →ₒ Block) := .ofFiniteNonempty _
  letI : UniformAnswerMeasure (Unit →ₒ Index) := .ofFiniteNonempty _
  infer_instance

abbrev W (a : Application) (seed : List UInt8) := (a.lane seed).types.RunningWitness
abbrev Source := unifSpec + (Exec.Transcript →ₒ Words)
abbrev Entries := List (Exec.Transcript × (Index × Block))

def lookup (entries : Entries) (tr : Exec.Transcript) : Option (Index × Block) :=
  (entries.find? (fun row => row.1 == tr)).map Prod.snd

def request (tr : Exec.Transcript) (entries : Entries) : OracleComp Spec (Words × Entries) :=
  match lookup entries tr with
  | some (i,b) => pure (wordEquiv (.inl (b,i)),entries)
  | none => queryBind finalRequest fun (i : Index) => queryBind (.inl (.inr ())) fun (b : Block) =>
      pure (wordEquiv (.inl (b,i)),entries ++ [(tr,i,b)])

def oracle : QueryImpl Source (StateT Entries (OracleComp Spec)) where
  toFun
    | .inl n => StateT.lift (liftM (Spec.query (.inl (.inl n))))
    | .inr tr => request tr

theorem cache_hit (tr : Exec.Transcript) (entries : Entries) (i : Index) (b : Block)
    (hit : lookup entries tr = some (i,b)) :
    request tr entries = pure (wordEquiv (.inl (b,i)),entries) := by rw [request,hit]

theorem record_miss (tr : Exec.Transcript) (entries : Entries) (miss : lookup entries tr = none) :
    request tr entries = queryBind finalRequest fun (i : Index) => queryBind (.inl (.inr ())) fun (b : Block) =>
      pure (wordEquiv (.inl (b,i)),entries ++ [(tr,i,b)]) := by rw [request,miss]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryCheckpointGame
