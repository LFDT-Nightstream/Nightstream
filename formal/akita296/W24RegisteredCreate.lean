import W24DeployedPrograms
import W24ApplicationResources
import W24OriginalSmall
import W24OriginalMedium

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1250000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

open Factored.Small.Ideal
open Starstream.Work.Bytes (compile play)
open Starstream.AtSetup (familySuccess)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

variable {s : W24.SetupVector}

def SmallAt (s : W24.SetupVector) : Prop :=
  ∀ (circuits : SmallCircuits) {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (a : Producer small Seed) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (post : Primitive.Fees),
    let r := circuits.registration
    letI : Nonempty (Entry small) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let typed := compile Short.encoding (adapt r a)
    let p := Short.reduction r.protocol typed
    let miss := Original.missedOpening r a s
    forgeryProbability r a s ≤ miss ∧
    miss ≤ 1 / 2 ^ 200 + (22 / 2 ^ 18 + (familySuccess reg p (extended stream) fees s +
      (Primitive.pairSuccess r post p (extended stream) s +
       Primitive.segmentSuccess r post p (extended stream) s))) ∧
    (familySuccess reg p (extended stream) fees s ≤ 39 / 2 ^ 18 →
      Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
      Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
      miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧ forgeryProbability r a s < 1 / 2 ^ 10) ∧
    Auxiliary.Small.Resources r.protocol (adapt r a) s stream ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((play Short.encoding a (verify r) s seed).trace fs hash).length + c.onlineOther < 66106) ∧
    (∀ coins, (Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ i matrix coins, (Starstream.solver reg p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem small_at (pin : Factored.Small.Sealed.Pinned s) : SmallAt s := by
  intro circuits Seed _ _ a stream fees post r
  let : Nonempty (Entry small) := ⟨r.ready.fallback⟩
  intro reg typed p miss
  dsimp only [miss]
  rw [Original.missedOpening_eq]
  obtain ⟨direct, bound, ten, _⟩ :=
    forgery_bound circuits.registration circuits.measured a s stream fees post pin
  refine ⟨direct, bound, ten, Auxiliary.Small.resources r.protocol (adapt r a) s stream,
    ?_, ?_, ?_, ?_⟩
  · intro seed fs hash
    rw [← play_eq]
    exact Short.byte_counts r.protocol (adapt r a) s seed fs hash
  · intro coins
    rw [← extended_time]
    exact (Primitive.findPair_within r post p (extended stream) s coins circuits.measured).2
  · intro coins
    rw [← extended_time]
    exact (Primitive.findSegments_within r post p (extended stream) s coins).2
  · rw [← extended_time]
    exact Starstream.solver_cost reg p (extended stream) fees

def MediumAt (s : W24.SetupVector) : Prop :=
  ∀ (circuits : MediumCircuits) {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (a : Medium.Producer medium Seed) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
    (post : Medium.Primitive.Fees),
    let r := circuits.registration
    letI : Nonempty (Medium.Entry medium) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let typed := compile Short.encoding (Medium.adapt r a)
    let p := Pieces.V2.Linked.Verifier.reduction r.protocol typed
    let miss := Medium.Original.missedOpening r a s
    Medium.forgeryProbability r a s ≤ miss ∧
    miss ≤ 1 / 2 ^ 200 + (22 / 2 ^ 18 + (familySuccess reg p (extended stream) fees s +
      (Medium.Primitive.pairSuccess r post p (extended stream) s +
       Medium.Primitive.segmentSuccess r post p (extended stream) s))) ∧
    (familySuccess reg p (extended stream) fees s ≤ 39 / 2 ^ 18 →
      Medium.Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
      Medium.Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
      miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧ Medium.forgeryProbability r a s < 1 / 2 ^ 10) ∧
    Auxiliary.Medium.Resources r.protocol (Medium.adapt r a) s stream ∧
    (∀ seed fs hash, let c := a.ledger s seed
      c.preparation + c.retainedInput + c.advice +
        ((play Short.encoding a (Medium.verify r) s seed).trace fs hash).length + c.onlineOther < 66106) ∧
    (∀ coins, (Medium.Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Medium.Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ i matrix coins, (Starstream.solver reg p (extended stream) fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + extendedTime stream)

theorem medium_at (pin : Factored.Small.Sealed.Pinned s) : MediumAt s := by
  intro circuits Seed _ _ a stream fees post r
  let : Nonempty (Medium.Entry medium) := ⟨r.ready.fallback⟩
  intro reg typed p miss
  dsimp only [miss]
  rw [Medium.Original.missedOpening_eq]
  obtain ⟨direct, bound, ten, _⟩ :=
    Medium.forgery_bound circuits.registration circuits.measured a s stream fees post pin
  refine ⟨direct, bound, ten, Auxiliary.Medium.resources r.protocol (Medium.adapt r a) s stream,
    ?_, ?_, ?_, ?_⟩
  · intro seed fs hash
    rw [← Medium.play_eq]
    exact Pieces.V2.Linked.Verifier.byte_counts r.protocol (Medium.adapt r a) s seed fs hash
  · intro coins
    rw [← extended_time]
    exact (Medium.Primitive.findPair_within r post p (extended stream) s coins circuits.measured).2
  · intro coins
    rw [← extended_time]
    exact (Medium.Primitive.findSegments_within r post p (extended stream) s coins).2
  · rw [← extended_time]
    exact Starstream.solver_cost reg p (extended stream) fees

theorem registered (certificate : SeedCommit.checkRegistry = true) :
    ∃! s, Factored.Small.Sealed.Pinned s ∧ SmallAt s ∧ MediumAt s := by
  obtain ⟨s, pin⟩ := Factored.Small.Sealed.pin_exists certificate
  exact ⟨s, ⟨pin, small_at pin, medium_at pin⟩, fun t h => Option.some.inj (h.1.1.symm.trans pin.1)⟩

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.small_at
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.medium_at
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.registered
