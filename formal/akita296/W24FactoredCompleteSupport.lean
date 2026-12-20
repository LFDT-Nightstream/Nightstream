import W24FactoredCompleteOpening

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Factored.Argument
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Lib (mle)
open ProtogaLattice.Exec
open DirectBytes (Widths Draws)
open Starstream (Registration Execution Transcript commitment opening payloadFor
  original statement uniformMass source)

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

variable {raw : ByteArray} {widths : Widths} {tails : Tails} {version : Version}
  {a : Argument raw widths tails} {draws : Draws}
  {Id A : Type} [Registration A] {registry : Id → A} {entry : Id}
  {s : W24.SetupVector} {w : Table} {q : Transcript Id}

theorem Complete.opens_root (h : a.Complete draws registry entry s w version q)
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) :
    Opened s w (actual s w (opening (q.wire 75)).row₀)
      (W24Link.claim₀ opening commitment (q.wire 75)) := by
  have eval : Starstream.value (q.wire 75) 0 =
      mle (Starstream.point (q.wire 75) 0) (lifted E w) := by
    rw [h.linked.valueAt, h.linked.pointAt, h.evaluated]
    rfl
  have eq := W24Link.rootReady (d := opening) (payload := commitment)
    (s := s) (w := w) (x := q.wire 75) (h.linked.last.trans h.committed)
    (by rw [h.rootData]; rfl) eval live
  rw [eq]
  exact actual_opens s w _ live

variable [Execution A]

structure Valid (a : Argument raw widths tails) (draws : Draws) (registry : Id → A) (entry : Id)
    (s : W24.SetupVector) (w : Table) (version : Version) (q : Transcript Id) : Prop where
  completed : a.Complete draws registry entry s w version q
  decoded : source (actual s w (opening (q.wire 75)).row₀) = w
  root : Opened s w (actual s w (opening (q.wire 75)).row₀)
    (W24Link.claim₀ opening commitment (q.wire 75))
  opens : Starstream.Opens registry s q (actual s w (opening (q.wire 75)).row₀)
  executes : Execution.runs (statement registry q) (source (actual s w (opening (q.wire 75)).row₀))

theorem Complete.valid (h : a.Complete draws registry entry s w version q)
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0)
    (cleared : Registration.cleared (registry entry) w)
    (runs : Execution.runs (registry entry) w) :
    a.Valid draws registry entry s w version q := by
  have selected : statement registry q = registry entry := congrArg registry h.selected
  have decoded := actual_source s w (opening (q.wire 75)).row₀ live
  refine ⟨h, decoded, h.opens_root live, ⟨?_, ?_⟩, ?_⟩
  · rw [h.linked.first, h.committed]
    exact actual_binding s w _
  · rw [selected, decoded]
    exact cleared
  · rw [selected, decoded]
    exact runs

/-- Support of the exact completed transcript and its setup, under the finite
uniform experiment. This does not assert that a rewind extracts the opening. -/
theorem Valid.positive [Finite Id] (h : a.Valid draws registry entry s w version q) :
    ∃ prover : Starstream.Producer Id, prover.QueryBound 0 ∧
      0 < uniformMass (fun setup table =>
        setup = s ∧ Starstream.original registry setup prover table = q ∧
          a.Valid draws registry entry setup w version (Starstream.original registry setup prover table)) := by
  refine ⟨.done q.wire, .done _ _, ?_⟩
  let event := fun (setup : W24.SetupVector) (table : Starstream.Oracle Id) =>
    setup = s ∧ Starstream.original registry setup (.done q.wire) table = q ∧
      a.Valid draws registry entry setup w version
        (Starstream.original registry setup (.done q.wire) table)
  have success : event s (W24Link.replyTable q) := by
    unfold event Starstream.original
    rw [W24Link.final_eq _ q h.completed.length]
    exact ⟨rfl, rfl, h⟩
  refine Starstream.eventPositive _ ?_
  exact ⟨s, W24Link.replyTable q, success⟩

theorem positive_opening [Finite Id]
    (decoded : decode version raw widths tails = some a)
    (header : a.Header (Registration.rows (registry entry)))
    (checked : a.Checked (Registration.rows (registry entry)) draws)
    (committed : a.payload = payloadFor s w)
    (evaluated : a.value = mle (List.ofFn draws.main) (lifted E w))
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) (fits : W24Link.Fits E s w)
    (cleared : Registration.cleared (registry entry) w)
    (runs : Execution.runs (registry entry) w) :
    ∃ p q : Transcript Id, p.rest.length = 75 ∧ a.Linked draws registry p version ∧
      q.take 75 = p ∧ a.Valid draws registry entry s w version q ∧
      ∃ prover : Starstream.Producer Id, prover.QueryBound 0 ∧
        0 < uniformMass (fun setup table =>
          setup = s ∧ Starstream.original registry setup prover table = q ∧
            a.Valid draws registry entry setup w version (Starstream.original registry setup prover table)) := by
  obtain ⟨p, q, size, link, _, keep, full⟩ :=
    a.complete_path draws registry entry s w decoded header checked committed evaluated live fits
  have good := full.valid live cleared runs
  exact ⟨p, q, size, link, keep, good, good.positive⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.Complete.opens_root
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.Complete.valid
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.Valid.positive
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.positive_opening

end
end ProtogaLattice.Akita.Fresh24.Factored.Argument
