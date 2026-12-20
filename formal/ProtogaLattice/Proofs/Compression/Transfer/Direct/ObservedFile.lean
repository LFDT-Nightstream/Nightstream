import ProtogaLattice.Proofs.Compression.Transfer.Direct.OpeningGame
import ProtogaLattice.Proofs.Compression.Transfer.Direct.FreshObservation
import ProtogaLattice.Proofs.Compression.Transfer.Direct.AggregateObservation

/-! # Replay observations on a parsed file and both opening tables -/

namespace ProtogaLattice.Exec.IVC.Lane.TableRead
open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss Compression.Game
  ReplayWork BatchHistory Protocols.IVC
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC Duplex.hash LaneIVC.pp deriveKey
set_option maxRecDepth 4096

variable {e k : ℕ} (K : Registry e k) (f : File K.statements) (W V : Table)
local notation "runs" => f.runs K.statements K.h8 K.seed K.blocks K.spans
local notation "path" => f.path K.statements K.h8 K.seed K.blocks K.spans K.setup K.four K.span
local notation "vf" => K.setup.vf (stepsOf runs)
local notation "st" => Replay.statement K.h8 K.seed K.blocks K.spans K.setup runs f.arg path

def recorded (p : Observation) : Prop :=
  (∃ c, freshObserved K.h8 K.seed K.blocks K.spans K.setup runs W f.arg c ((path).fresh c) p) ∨
  aggregateObserved f.arg (path).aggregate vf K.two st W V p

theorem outside_iff :
    K.ReplayOutside f W V ↔ ∀ p, recorded K f W V p → ¬p.hit := by
  constructor
  · rintro h p (⟨c,hc⟩|ha)
    · exact (fresh_avoids _ _ _ _ _ _ _ _ _ _).mp (h.fresh c) p hc
    · exact (aggregate_avoids _ _ _ _ _ _ _).mp h.aggregate p ha
  · intro h
    exact ⟨fun c => (fresh_avoids _ _ _ _ _ _ _ _ _ _).mpr fun p hp => h p (.inl ⟨c,hp⟩),
      (aggregate_avoids _ _ _ _ _ _ _).mpr fun p hp => h p (.inr hp)⟩

end ProtogaLattice.Exec.IVC.Lane.TableRead
