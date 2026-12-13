import W24RegisteredKnowledge

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

open Factored.Small.Ideal
open Starstream.Work.Bytes (compile)
open Short (encoding)
open scoped BigOperators
open W24.Opening (standalone missed Costs solver)

attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

theorem pinned_opening_ten {Wire Seed : Type} [Finite Wire] [Fintype Seed] [Nonempty Seed]
    (f : W24.Opening.Format Wire) (program : W24.Opening.ProverFamily Wire Seed)
    (q : ℕ) (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees) (s : W24.SetupVector)
    (bounded : ∀ seed, (program s seed).QueryBound q) (limit : q ≤ 2 ^ 21)
    (msis : (∑ i, W24.Opening.fixedView (standalone f) program q stream fees s i) ≤ 39 / 2 ^ 18) :
    missed (standalone f) program s ≤ 61 / 2 ^ 18 ∧
    missed (standalone f) program s < 1 / 2 ^ 10 ∧
    (∀ seed, Costs f program q s seed) ∧
    ∀ i matrix coins, (solver (standalone f) program q stream fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + W24.Opening.time q stream) := by
  obtain ⟨_, ten, resources, costs⟩ :=
    W24.Opening.pinned_at s f program q stream fees bounded limit
  exact ⟨(ten msis).1, (ten msis).2, resources, costs⟩

open Template (Package)

theorem application_small_ten {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (s : W24.SetupVector) (pin : Factored.Small.Sealed.Pinned s)
    (seed : List UInt8) (w : Package .smallWasm) (i : Package .interleaving)
    (hw : w.Checked seed) (hi : i.Checked seed)
    (a : Producer small Seed) (stream : W24.Lazy.StreamFees)
    (fees : W24.SolverFees) (post : Primitive.Fees) :
    let r := (Template.Package.smallCircuits hw hi).registration
    letI : Nonempty (Entry small) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let p := Short.reduction r.protocol (compile encoding (adapt r a))
    let miss := Original.missedOpening r a s
    Starstream.AtSetup.familySuccess reg p (extended stream) fees s ≤ 39 / 2 ^ 18 →
    Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    forgeryProbability r a s ≤ miss ∧ miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧
    miss < 1 / 2 ^ 10 ∧ forgeryProbability r a s < 1 / 2 ^ 10 ∧
    Auxiliary.Small.Resources r.protocol (adapt r a) s stream ∧
    (∀ coins, (Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ j matrix coins, (Starstream.solver reg p (extended stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + extendedTime stream) := by
  intro r
  let : Nonempty (Entry small) := ⟨r.ready.fallback⟩
  intro reg p miss msis pair segment
  obtain ⟨direct, _, ten, resources, _, costs⟩ := small_at pin
    (Template.Package.smallCircuits hw hi) a stream fees post
  obtain ⟨bound, secure⟩ := ten msis pair segment
  refine ⟨direct, bound, ?_, secure, resources, costs⟩
  exact lt_of_le_of_lt bound (by norm_num)

theorem application_medium_ten {Seed : Type} [Fintype Seed] [Nonempty Seed]
    (s : W24.SetupVector) (pin : Factored.Small.Sealed.Pinned s)
    (seed : List UInt8) (w : Package .mediumWasm) (i : Package .interleaving)
    (hw : w.Checked seed) (hi : i.Checked seed)
    (a : Medium.Producer medium Seed) (stream : W24.Lazy.StreamFees)
    (fees : W24.SolverFees) (post : Medium.Primitive.Fees) :
    let r := (Template.Package.mediumCircuits hw hi).registration
    letI : Nonempty (Medium.Entry medium) := ⟨r.ready.fallback⟩
    let reg := r.protocol.registry
    let p := Pieces.V2.Linked.Verifier.reduction r.protocol (compile encoding (Medium.adapt r a))
    let miss := Medium.Original.missedOpening r a s
    Starstream.AtSetup.familySuccess reg p (extended stream) fees s ≤ 39 / 2 ^ 18 →
    Medium.Primitive.pairSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Medium.Primitive.segmentSuccess r post p (extended stream) s ≤ 1 / 2 ^ 13 →
    Medium.forgeryProbability r a s ≤ miss ∧ miss ≤ 1 / 2 ^ 200 + 125 / 2 ^ 18 ∧
    miss < 1 / 2 ^ 10 ∧ Medium.forgeryProbability r a s < 1 / 2 ^ 10 ∧
    Auxiliary.Medium.Resources r.protocol (Medium.adapt r a) s stream ∧
    (∀ coins, (Medium.Primitive.findPair r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.pair.time) ∧
    (∀ coins, (Medium.Primitive.findSegments r post p (extended stream) s coins).cost ≤
      extendedTime stream + post.segmentTime) ∧
    ∀ j matrix coins, (Starstream.solver reg p (extended stream) fees j matrix coins).cost ≤
      fees.embed j + 1 + (fees.report j + 1 + extendedTime stream) := by
  intro r
  let : Nonempty (Medium.Entry medium) := ⟨r.ready.fallback⟩
  intro reg p miss msis pair segment
  obtain ⟨direct, _, ten, resources, _, costs⟩ := medium_at pin
    (Template.Package.mediumCircuits hw hi) a stream fees post
  obtain ⟨bound, secure⟩ := ten msis pair segment
  refine ⟨direct, bound, ?_, secure, resources, costs⟩
  exact lt_of_le_of_lt bound (by norm_num)

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.pinned_opening_ten
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.application_small_ten
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.application_medium_ten
