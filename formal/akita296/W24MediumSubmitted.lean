import W24MediumExperiment
import W24CreateSecurity

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 650000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open Factored.Small.Ideal
open Starstream.Work.Bytes (compile play)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

/-- DR-034 Medium linked create, Akita Theorem 10.45 and Lemma 10.47.
The prover chooses the entire submission. The ledger authenticates programs,
starts and the expected create before the two ideal tables are sampled. -/
theorem submitted_ten {l : Ledger} {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (r : Registration l) (a : Producer l Seed)
    (s : W24.SetupVector) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (pin : Factored.Small.Sealed.Pinned s) :
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let typed := compile Short.encoding (adapt r a)
    let p := Pieces.V2.Linked.Verifier.reduction r.protocol typed
    let miss := Transaction.Linked.missedOpening (fun _ => l.tx) r.protocol typed s
    (∀ i : W24.Index, Starstream.AtSetup.kernelSuccess reg p (extended stream) fees s i ≤ 1 / 2 ^ 18) →
    Starstream.AtSetup.game reg p (extended stream) s (Pieces.V2.lane reg) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game reg p (extended stream) s (Pieces.V2.state reg) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game reg p (extended stream) s (Pieces.V2.chain reg) ≤ 1 / 2 ^ 13 →
    Starstream.AtSetup.game reg p (extended stream) s (Pieces.V2.eta reg) ≤ 1 / 2 ^ 13 →
    (∀ seed fs hash,
      Transaction.Linked.BadCreate (fun _ => l.tx) r.protocol ((play Short.encoding a (verify r) s seed).eval fs hash) ↔
        Forgery r ((a.run s seed).eval fs hash) fs hash) ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((play Short.encoding a (verify r) s seed).trace fs hash).length + c.onlineOther < 66106) ∧
    W24.Priced.cap (extended stream).queries = 4219544172187962375958298624 ∧
    forgeryProbability r a s ≤ miss ∧
    miss ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    miss < 1 / 2 ^ 10 ∧
    forgeryProbability r a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter reg p (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver reg p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) := by
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  intro reg typed p miss msis lane state chain round
  obtain ⟨calls, cap, cover, error, ten, strict, costs⟩ :=
    linked_ten (fun _ => l.tx) r.protocol (adapt r a) s stream fees pin msis lane state chain round
  rw [forgeryProbability_eq, probability_eq]
  refine ⟨event_iff r a s, ?_, cap, cover, error, ten, strict, costs⟩
  intro seed fs hash
  rw [← play_eq]
  exact calls seed fs hash

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.submitted_ten
