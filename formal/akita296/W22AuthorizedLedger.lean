import W22AuthorizedSetup

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec Ledger
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (d : Setup) {bytes : ℕ} {Tape : Type}

local notation "R" => registry d

theorem direct_metadata :
    Admits R schedule none ⟨schedule, header none⟩ :=
  (admits_iff R schedule none _).mpr ⟨schedule_registered d, rfl, rfl⟩

theorem direct_programs (seed : Seed) (c : Fin 3) :
    W22.Application.run ((R).direct seed) (W22.Public.lane _ ((R).shape seed) c) = run d c := rfl

theorem direct_roots (seed : Seed) (o : Outputs) (c : Fin 3) :
    let job := W22.Public.job ((R).direct seed) (fun j => asRun j (job d j) (o j)) c
    job.statement.start = startRoot c ∧ job.statement.finish = finishRoot c (o c) :=
  boundaries c (job d c) (o c)

theorem ledger_ten [Fintype Tape] [Nonempty Tape]
    (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
    (budget : ∀ a s z, (p a s z).QueryBound (2^21))
    (akita : directAdvantage R parse p pad ≤ 1 / 2^12)
    (hash : chance R (directCollision R parse p pad) ≤ 1 / 2^13) :
    chance R (Ledger.forgery R schedule parse p) ≤ chance R (directFailure R schedule parse p pad) ∧
    chance R (directFailure R schedule parse p pad) ≤ 1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧ Ledger.Work R parse p pad none :=
  direct_ten R parse p pad schedule (schedule_registered d) budget akita hash

end
end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.direct_metadata
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.direct_programs
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.direct_roots
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ledger_ten
