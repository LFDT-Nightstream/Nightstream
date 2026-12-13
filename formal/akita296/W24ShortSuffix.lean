import W24OpeningSuffix

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open W24Link
open W24Link.Work.Law (Stage stage)
open W24Terminal (Log)

noncomputable section

variable {Id : Type} {cfg : Protocol Id}

theorem job_pending (x : Raw.Input cfg) (d : DirectBytes.Draws) (u : Coupling.Y) (log : Log) :
    (job x d).pending cfg.digest u log = x.pending d log u := by
  have initial : x.initialPages (PrefixLaw.expected d) = (job x d).initialPages := by
    unfold Raw.Input.initialPages
    rw [PrefixLaw.decode_expected]
    rfl
  unfold Raw.Input.pending
  rw [initial]
  rfl

theorem job_suffix (x : Raw.Input cfg) (d : DirectBytes.Draws) (i : Stage) (u : Coupling.Y) :
    (job x d).suffix cfg.digest i u = suffix x d i u := by
  simp only [Job.suffix, job_pending]
  rfl

theorem job_publicFor (x : Raw.Input cfg) (d : DirectBytes.Draws) (y : Coupling.Y) :
    (job x d).publicFor cfg.digest y = x.publicFor d y := rfl

variable (v : Result cfg)

private theorem job_packet : job v.reading.packet v.reading.draws = job v.packet v.reading.draws := by
  simp only [job, Result.packet, Result.mode, Raw.Input.proof, Raw.Input.early]


theorem pending_retag (u : Coupling.Y) (j : ℕ) :
    (v.reading.packet.pending v.reading.draws [] u).pages j =
      (v.packet.pending v.reading.draws [] u).pages j := by
  rw [← job_pending, ← job_pending, job_packet]
  exact (job v.packet v.reading.draws).pending_retag cfg.digest u v.mode.digest [] j

theorem suffix_key (ok : v.Accepted) (i : Stage) (u : Coupling.Y)
    (prior : ∀ j : Stage, j.val < i.val → u j = v.reading.opening j) :
    suffix v.reading.packet v.reading.draws i u = masked (request v.submission (stage i)) v.e v.t := by
  rw [← job_suffix, job_packet, Result.submission, ← job_restored]
  have acc := ok.2.2
  rw [← job_publicFor] at acc
  exact (job v.packet v.reading.draws).suffix_key cfg.digest v.reading.opening v.e v.t acc i u prior

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.job_pending
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.job_suffix
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.job_publicFor
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.pending_retag
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.suffix_key

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
