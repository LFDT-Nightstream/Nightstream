import W24FactoredRunGame
import W24Application
import W24LinkHonest

/-! DR-034 kind 17. The decoded commitment supplies the root payload,
and the presented draws and opening value fix the application at wire 75.
The Akita suffix still needs its own typed checks. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Factored.Argument
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate (lanes)
open DirectBytes (Widths Draws)
open Starstream (Registration Transcript registered commitment value point opening application)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section
variable {raw : ByteArray} {widths : Widths} {tails : Tails}
  (a : Argument raw widths tails) (draws : Draws)
  {Id A : Type} [Registration A] (registry : Id → A) (p : Transcript Id)

def payload : Starstream.Payload := fun i =>
  Replay.payloadOf (root.shape i).chain _ _
    (Replay.commitmentRows a.witness.payload (Replay.payloadCoefficients (root.shape i)))

theorem payload_eq (openingPayload : Array Replay.Fq) :
    (groupClaim ((a.expand draws).statement draws) openingPayload).payload = a.payload := rfl

def Header (r : Early.ApplicationRows) : Prop :=
  ∀ c, ∃ h : widths c = (lanes r.frame c).dk.cs.w, ∀ j,
    (r.header c).state (Fin.castAdd _ (Fin.cast h j)) = a.inputs c j

structure Linked (version : Version) : Prop where
  decoded : decode version raw widths tails = some a
  header : a.Header (registered registry (p.wire 0))
  first : commitment (p.wire 0) = a.payload
  last : commitment (p.wire 75) = a.payload
  pointAt : point (p.wire 75) 0 = List.ofFn draws.main
  valueAt : Starstream.value (p.wire 75) 0 = a.value
  presented : a.Presented (registered registry (p.wire 0)) draws p

variable {version : Version}

theorem application_of_linked (link : a.Linked draws registry p version)
    (ok : a.Checked (registered registry (p.wire 0)) draws) :
    application registry p = some true := by
  unfold application
  rw [link.pointAt, link.valueAt]
  exact a.drive_of_presented _ draws ok link.presented

theorem verifier_iff_suffix (s : W24.SetupVector) (link : a.Linked draws registry p version)
    (ok : a.Checked (registered registry (p.wire 0)) draws) :
    (Starstream.experiment registry s).accept p ↔
      W24Link.Checks s Page.read opening commitment Starstream.value point p := by
  rw [Starstream.verifier]
  exact ⟨fun accepted => accepted.suffix, fun suffix =>
    ⟨a.application_of_linked draws registry p link ok, link.last.trans link.first.symm, suffix⟩⟩

theorem exists_linked (entry : Id) (input : W24Link.Data E)
    (decoded : decode version raw widths tails = some a)
    (header : a.Header (Registration.rows (registry entry)))
    (ok : a.Checked (Registration.rows (registry entry)) draws)
    (coords : input.row₀.coords = List.ofFn draws.main) (v : input.row₀.value = a.value) :
    ∃ t : Transcript Id, t.rest.length = 75 ∧ (t.wire 0).data.1.1 = entry ∧
      opening (t.wire 75) = input ∧ Page.read.nonce (t.wire 75) < responseTries ∧
      a.Linked draws registry t version ∧ application registry t = some true := by
  obtain ⟨t, size, first, last, low, present⟩ :=
    a.presentation (Registration.rows (registry entry)) draws ok ((entry, a.payload), input)
  have row : registered registry (t.wire 0) = Registration.rows (registry entry) := by
    unfold registered
    rw [first]
  have link : a.Linked draws registry t version :=
    ⟨decoded, row.symm ▸ header, by unfold commitment; rw [first],
      by unfold commitment; rw [last], by unfold point opening; rw [last]; exact coords,
      by unfold Starstream.value opening; rw [last]; exact v, by rw [row]; exact present⟩
  refine ⟨t, size, by rw [first], by unfold opening; rw [last], low, link, ?_⟩
  exact a.application_of_linked draws registry t link (by rw [row]; exact ok)

theorem exists_application (entry : Id) (template : W24Link.Data E)
    (decoded : decode version raw widths tails = some a)
    (header : a.Header (Registration.rows (registry entry)))
    (ok : a.Checked (Registration.rows (registry entry)) draws) :
    ∃ t : Transcript Id, t.rest.length = 75 ∧ (t.wire 0).data.1.1 = entry ∧
      a.Linked draws registry t version ∧ application registry t = some true := by
  obtain ⟨row, coords, v⟩ := W24Link.rowExists (a := 3) (b := 7) (c := 7) (k := 7)
    (l := List.ofFn draws.main) List.length_ofFn a.value
  obtain ⟨t, size, first, _, _, link, ran⟩ :=
    a.exists_linked draws registry entry {template with row₀ := row} decoded header ok coords v
  exact ⟨t, size, first, link, ran⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.payload_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.application_of_linked
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.verifier_iff_suffix
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.exists_linked
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.exists_application

end
end ProtogaLattice.Akita.Fresh24.Factored.Argument
