import W24OpeningApplication
import W24OpeningJob
import W24ShortRecovery
import W24LinkedRecovery

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 950000

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Lib (mle)
open ProtogaLattice.Exec
open Factored.Small.Ideal
open W24Link.PrefixLaw (K)
open W24 (SetupVector)
attribute [local instance] Circuit.fact_nonSquare_v1
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)

noncomputable section

variable {Id Seed : Type} (s : SetupVector) (w : root.Weak)

namespace Factored.Small.Ideal.Short.Job

/-- The certified polynomial opens the commitment in the submitted packet at
the exact 24 coordinates and scalar fed to the Akita verifier. -/
structure Opens (x : Job Id) (s : SetupVector) (w : root.Weak) : Prop where
  decommit : (w.certified 0).Opens 62 ((root.fold 0).sourceBound (root.shape 0))
    (W24.rootKey s 0) (x.payload 0) ((root.shape 0).decode (w.certified 0).source)
  equation : mle (List.ofFn x.point) (lifted K (Starstream.source w)) = x.value

theorem opens_restored (x : Job Id) (digest : ByteArray → ByteArray) (y : W24Link.Coupling.Y)
    (valid : W24.Opening.Valid (Starstream.format Id) s ((x.restored digest y).pages 75) w) :
    x.Opens s w := by
  refine ⟨valid.decommit, ?_⟩
  have eq := valid.evaluation
  change mle x.row.coords (lifted K (Starstream.source w)) = x.row.value at eq
  exact (congrArg (fun cs => mle cs (lifted K (Starstream.source w)))
    (congrArg Prod.fst x.row_result)).symm.trans (eq.trans (congrArg Prod.snd x.row_result))

end Factored.Small.Ideal.Short.Job

namespace Factored.Small.Ideal.Short

variable [Nonempty Id] (cfg : Protocol Id) (a : Producer Id Seed) (sample : Sample Id Seed)

theorem recovered_opening {v : Result cfg}
    (found : trial cfg a s sample.1.1 (feed sample.1.2 sample.2.1) = some v)
    (got : Starstream.recover cfg.registry s (reduction cfg a s sample.1) sample.2 = some w) :
    (job v.packet v.reading.draws).Opens s w := by
  have ok := Starstream.recovered_evaluation cfg.registry s (reduction cfg a s sample.1) sample.2 got
  unfold reduction program at ok
  rw [project_output, submitted cfg a s sample found] at ok
  unfold Result.submission at ok
  rw [← job_restored] at ok
  exact Job.opens_restored s w (job v.packet v.reading.draws) v.mode.digest v.reading.opening ok

end Factored.Small.Ideal.Short

namespace Pieces.V2.Linked.Verifier

variable [Nonempty Id] (cfg : Protocol Id) (a : Producer Id Seed) (sample : Sample Id Seed)

theorem recovered_opening {v : Result cfg}
    (found : trial cfg a s sample.1.1 (Paired.feed sample.1.2 sample.2.1) = some v)
    (got : Starstream.recover cfg.registry s (reduction cfg a s sample.1) sample.2 = some w) :
    v.reading.job.Opens s w := by
  have ok := Starstream.recovered_evaluation cfg.registry s (reduction cfg a s sample.1) sample.2 got
  have pages := observed cfg a s sample.1.1 sample.1.2 sample.2.1
  rw [found] at pages
  rw [pages] at ok
  exact Short.Job.opens_restored s w v.reading.job v.replies v.reading.opening ok

end Pieces.V2.Linked.Verifier
end
end ProtogaLattice.Akita.Fresh24

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.Job.opens_restored
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.recovered_opening
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.recovered_opening
