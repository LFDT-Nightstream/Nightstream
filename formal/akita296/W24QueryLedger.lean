import W24QueryBudget
import W24Work

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Starstream.Work

open NightstreamFPrime.Spec.Compression.Akita.Digest (Run)
open W24 (SetupVector)

structure Producer (Seed Key Reply Msg Digest Output : Type) where
  run : SetupVector → Seed → Run Key Reply Msg Digest Output
  ledger : SetupVector → Seed → Ledger
  worst : ∀ s seed, (ledger s seed).W < 2 ^ 10
  bound : ∀ s seed, (run s seed).Total (ledger s seed).onlineQueries

namespace Producer
variable {Seed K R M D A : Type} (p : Producer Seed K R M D A) (s : SetupVector) (seed : Seed)

theorem limit : (p.run s seed).Bound 1023 1023 := by
  have cap := (p.ledger s seed).eligible (p.worst s seed)
  exact (p.bound s seed).separate.mono cap cap

theorem charged (fs : K → R) (hash : M → D) :
    let l := p.ledger s seed
    l.preparation + l.retainedInput + l.advice +
      ((p.run s seed).trace fs hash).length + l.onlineOther < 2 ^ 10 :=
  lt_of_le_of_lt
    (Nat.add_le_add_right (Nat.add_le_add_left ((p.bound s seed).length_le fs hash) _) _)
    (p.worst s seed)

variable (raw : SetupVector → Seed → Run K R M D A) (fallback : A)
  (cost : SetupVector → Seed → Ledger) (eligible : ∀ t c, (cost t c).W < 2 ^ 10)
  (paid : ∀ t c fs hash, ((raw t c).trace fs hash).length ≤ (cost t c).onlineQueries)

def ofTraces : Producer Seed K R M D A where
  run t c := (raw t c).cutoff fallback (cost t c).onlineQueries
  ledger := cost
  worst := eligible
  bound _ _ := Run.cutoff_total _ _ _

include paid in
theorem ofTraces_exact (fs : K → R) (hash : M → D) :
    let q := (ofTraces raw fallback cost eligible).run s seed
    q.eval fs hash = (raw s seed).eval fs hash ∧ q.trace fs hash = (raw s seed).trace fs hash :=
  Run.cutoff_exact _ _ _ fs hash (paid s seed fs hash)

end Producer
end ProtogaLattice.Akita.Fresh24.Starstream.Work

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Producer.limit
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Producer.charged
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Producer.ofTraces_exact
