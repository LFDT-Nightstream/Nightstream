import ProtogaLattice.Proofs.Compression.Transfer.Direct.Tables
import ProtogaLattice.Proofs.Compression.Transfer.Direct.ClaimSource
import ProtogaLattice.Proofs.Compression.Transfer.Direct.Endpoint

/-! # Akita evaluation recovery before the final verification checks -/

namespace ProtogaLattice.Exec.IVC.Lane.TableRead

open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss Compression.Game
  ReplayWork BatchHistory Protocols.IVC AdaptiveFoldGame RegisteredLayout
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC Duplex.hash LaneIVC.pp deriveKey ScheduledFile.pinnedSeed
  CompressedTranscript.key30Bytes AkitaRegisteredCubic.verify
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)
  (key : CompressedTranscript.Key) (budget : ℕ)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "cfg" => (setup h8 B spans)
local notation "K" => (registry h8 B spans st key budget)

def evaluations (f : File st) (W V : Table) : Prop :=
  ∀ i, let r := RegisteredReplay.requests key f i
       r.value = Compression.Lib.mle r.point
         (openingTable (P := (cfg).argParams (CompressedPrefix.Statement.steps ∘ st)) W V i)

theorem submitted {raw : List Bool} {f : File st} (ok : (K).decode raw = some f) :
    (readOctets raw).bind (CompressedVerifiedFile.read st key
      (fun c => (v1Runs h8 seed B spans c).ppElems)) = some f ∧ RegisteredReplay.opening key budget f = true ∧
      ∀ W V, evaluations h8 B spans st key f W V ↔ (K).OpeningsAgree f W V := by
  obtain ⟨bs,octets,checked⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨read,pass⟩ := Option.filter_eq_some_iff.mp checked
  refine ⟨Option.bind_eq_some_iff.mpr ⟨bs,octets,read⟩,?_⟩
  have ok' := (RegisteredReplay.accepted_iff st h8 B spans cfg rfl rfl key budget f).mp pass
  have eq := RegisteredReplay.request_eq st h8 B spans cfg rfl rfl key f ok'.2.1 ok'.2.2.1
  refine ⟨(Bool.and_eq_true_iff.mp ok'.1).2,fun W V => ?_⟩
  unfold evaluations
  rw [← eq]
  rfl

variable (source : ClaimSource k) (A : Solver) (H : ℕ) (X : Readback A)

def wrongEvaluation (t : X.Tape) : Prop :=
  ∃ s, A.cut H source.read t.1 = some s ∧
    ∃ f, CompressedVerifiedFile.read s.statements key
        (fun c => (v1Runs h8 seed B spans c).ppElems) s.file = some f ∧
      RegisteredReplay.opening key budget f = true ∧
      ¬ evaluations h8 B spans s.statements key f (witness A X t) (inverse A X t)

end ProtogaLattice.Exec.IVC.Lane.TableRead
