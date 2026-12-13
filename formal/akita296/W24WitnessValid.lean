import W24Witness
import W24Execution

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.Starstream

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open ProtogaLattice.Exec.IVC.HeterogeneousFresh (collect)
open ProtogaLattice.Compression.Lib Polynomial
open W24Link (Coord Reply Send drive Moves)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local notation "PG" => ProtogaLattice.Compression.Game
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

attribute [local instance low] Classical.propDecidable

noncomputable section

variable (s : W24.SetupVector) (w : Table)

def rootPartials : root.Partials :=
  Batch.honestPartials (B := root) (fun _ => Replay.basis20 E)
    (fun g => (queriedRow w).segment (root.opening g))
    (fun g => (commit (W24Link.keys s g) w).2.source)

/-- The weak opening obtained from the actual commitment, with factor one as
in Akita Definition 10.22 and the honest partials at the transmitted point. -/
def actualOpening : root.Weak where
  certified g := ⟨(commit (W24Link.keys s g) w).2, fun _ => 1⟩
  partials := rootPartials s w
  openChain :=
    (Batch.honestOpening (Batch.OpenKey.ofSetup s root) (rootPartials s w)).1

theorem actualSource (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) :
    source (actualOpening s w) = w := by
  have decoded := (commit_opens (W24Link.rootHonest 0) (W24Link.keys s 0) w).decodes
  refine decoded.symm.trans ?_
  funext i
  change (if i / (128 * 1024) < 128 then w i else 0) = w i
  split
  · rfl
  · exact (live i (by omega)).symm

theorem actualBinding :
    Decommits (W24.rootKey s) (fun _ => 31) (fun _ => True) (payloadFor s w)
      (some (actualOpening s w)) := by
  refine ⟨_, rfl, fun g _ => ?_⟩
  have h := commit_certified (W24Link.rootHonest g) (W24Link.keys s g) w
    (by decide : 1 ≤ 2 * 31)
    (by decide +revert :
      (root.shape g).sourceBase / 2 ≤ (root.fold g).sourceBound (root.shape g))
  rw [h.source.decodes] at h
  exact h

variable {Id : Type} {A : Type} [Registration A] [Execution A] (registry : Id → A) (entry : Id)

/-- This event checks the actual 568-stage proof and an opening of its root
commitment to the supplied table. It places no condition on a rewind tape. -/
structure ValidPath (p : Transcript Id) : Prop where
  selected : (p.wire 0).data.1.1 = entry
  accepted : Accepted registry s p
  committed : commitment (p.wire 0) = payloadFor s w
  queried : opening (p.wire 75) = W24Link.dataAt s w (queriedRow w)
  decoded : source (actualOpening s w) = w
  opened : Opens registry s p (actualOpening s w)
  executes : Execution.runs (statement registry p) (source (actualOpening s w))

theorem acceptedOpening (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) (fits : W24Link.Fits E s w)
    (cleared : Registration.cleared (registry entry) w)
    (runs : Execution.runs (registry entry) w) :
    ∃ p, ValidPath s w registry entry p := by
  obtain ⟨p, selected, committed, queried, ok⟩ := acceptedAt registry entry s w live fits
  have chosen : statement registry p = registry entry := congrArg registry selected
  have decoded := actualSource s w live
  refine ⟨p, selected, ok, committed, queried, decoded, ⟨?_, ?_⟩, ?_⟩
  · rw [committed]
    exact actualBinding s w
  · rw [chosen, decoded]
    exact cleared
  · rw [chosen, decoded]
    exact runs

/-- Positive probability of acceptance with a certified opening to a true
three-run witness. This only asserts support. It neither lower bounds the
honest acceptance rate nor asserts that the extractor outputs the opening. -/
theorem positiveOpening [Finite Id]
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) (fits : W24Link.Fits E s w)
    (cleared : Registration.cleared (registry entry) w)
    (runs : Execution.runs (registry entry) w) :
    ∃ prover : Producer Id, prover.QueryBound 0 ∧
      0 < uniformMass (fun setup table =>
        ValidPath setup w registry entry (original registry setup prover table)) := by
  obtain ⟨p, ok⟩ := acceptedOpening s w registry entry live fits cleared runs
  refine ⟨.done p.wire, .done _ _, ?_⟩
  have len : p.rest.length = 568 := by
    obtain ⟨len, _⟩ := ok.accepted.suffix
    exact len
  let event := fun (setup : W24.SetupVector) (table : Oracle Id) =>
    ValidPath setup w registry entry (original registry setup (.done p.wire) table)
  have success : event s (W24Link.replyTable p) := by
    unfold event original
    rw [W24Link.final_eq _ p len]
    exact ok
  refine eventPositive _ ?_
  exact ⟨s, W24Link.replyTable p, success⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.acceptedOpening
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.positiveOpening
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.actualSource
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.actualBinding
end
end ProtogaLattice.Akita.Fresh24.Starstream
