import W24FactoredRunSmall
import W24WitnessValid

/-! DR-034 kind 17 and Akita Figure 4. Completion preserves the parsed
application prefix and constructs an honest typed suffix from the table.
The length-delimited Akita opening bytes are opaque to this construction. -/

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Factored.Argument
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Lib (mle)
open ProtogaLattice.Exec
open DirectBytes (Widths Draws)
open Starstream (Registration Transcript registered commitment point opening application
  Accepted payloadFor)

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance : Degree2 E := challengeDegreeTwo

noncomputable section

variable {raw : ByteArray} {widths : Widths} {tails : Tails} {version : Version}
  (a : Argument raw widths tails) (draws : Draws)
  {Id A : Type} [Registration A] (registry : Id → A) (entry : Id)
  (s : W24.SetupVector) (w : Table)

theorem linked_take (q : Transcript Id) :
    a.Linked draws registry (q.take 75) version ↔ a.Linked draws registry q version := by
  have zero := Prefix.wire_take (by decide : 0 ≤ 75) q
  have last := Prefix.wire_take (le_refl 75) q
  have same (r : Early.ApplicationRows) :
      a.Presented r draws (q.take 75) ↔ a.Presented r draws q := by
    unfold Presented Early.prefixMoves
    rw [zero, show (q.take 75).rest.take 75 = q.rest.take 75 from by simp [Prefix.take]]
  constructor <;> rintro ⟨d, h, x, y, p, v, t⟩
  · rw [zero] at h x t
    rw [last] at y p v
    exact ⟨d, h, x, y, p, v, (same _).mp t⟩
  · exact ⟨d, by rw [zero]; exact h, by rw [zero]; exact x, by rw [last]; exact y,
      by rw [last]; exact p, by rw [last]; exact v, by rw [zero, same]; exact t⟩

structure Complete (version : Version) (q : Transcript Id) : Prop where
  selected : (q.wire 0).data.1.1 = entry
  linked : a.Linked draws registry q version
  committed : a.payload = payloadFor s w
  evaluated : a.value = mle (List.ofFn draws.main) (lifted E w)
  rootData : opening (q.wire 75) = W24Link.dataAt s w (opening (q.wire 75)).row₀
  accepted : Accepted registry s q
  length : q.rest.length = 568

theorem extend_linked {p : Transcript Id}
    (chosen : (p.wire 0).data.1.1 = entry) (size : p.rest.length = 75)
    (link : a.Linked draws registry p version)
    (checked : a.Checked (Registration.rows (registry entry)) draws)
    (nonce : Page.read.nonce (p.wire 75) < responseTries)
    (rootData : opening (p.wire 75) = W24Link.dataAt s w (opening (p.wire 75)).row₀)
    (committed : a.payload = payloadFor s w)
    (evaluated : a.value = mle (List.ofFn draws.main) (lifted E w))
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) (fits : W24Link.Fits E s w) :
    ∃ q : Transcript Id, q.take 75 = p ∧ a.Complete draws registry entry s w version q := by
  have car : W24Link.CanSend Page.read (@opening Id) :=
    W24Link.pageCanSend Prod.snd fun z => ⟨((entry, a.payload), z), rfl⟩
  have eval : Starstream.value (p.wire 75) 0 = mle (point (p.wire 75) 0) (lifted E w) := by
    rw [link.valueAt, link.pointAt, evaluated]
  obtain ⟨q, keep, checks⟩ :=
    W24Link.extend car s w commitment Starstream.value point p size nonce (link.last.trans committed)
      rfl rfl eval (by rw [rootData]; rfl) live fits
  have linked := (a.linked_take draws registry q (version := version)).mp (keep.symm ▸ link)
  have zero := Prefix.wire_take (by decide : 0 ≤ 75) q
  have last := Prefix.wire_take (le_refl 75) q
  rw [keep] at zero last
  rw [zero] at chosen
  rw [last] at rootData
  have ok : a.Checked (registered registry (q.wire 0)) draws := by
    unfold registered
    rw [chosen]
    exact checked
  have accepted := (Starstream.verifier registry s q).mp
    ((a.verifier_iff_suffix draws registry q s linked ok).mpr checks)
  exact ⟨q, keep, chosen, linked, committed, evaluated, rootData, accepted, checks.complete⟩

theorem complete_path
    (decoded : decode version raw widths tails = some a)
    (header : a.Header (Registration.rows (registry entry)))
    (checked : a.Checked (Registration.rows (registry entry)) draws)
    (committed : a.payload = payloadFor s w)
    (evaluated : a.value = mle (List.ofFn draws.main) (lifted E w))
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) (fits : W24Link.Fits E s w) :
    ∃ p q : Transcript Id, p.rest.length = 75 ∧ a.Linked draws registry p version ∧
      application registry p = some true ∧ q.take 75 = p ∧
      a.Complete draws registry entry s w version q := by
  obtain ⟨row, coords, v⟩ := W24Link.rowExists (a := 3) (b := 7) (c := 7) (k := 7)
    (l := List.ofFn draws.main) List.length_ofFn a.value
  obtain ⟨p, size, chosen, opened, low, linked, ran⟩ :=
    a.exists_linked draws registry entry (W24Link.dataAt s w row) decoded header checked coords v
  obtain ⟨q, keep, ok⟩ := a.extend_linked draws registry entry s w chosen size linked checked low
    (by rw [opened]; rfl) committed evaluated live fits
  exact ⟨p, q, size, linked, ran, keep, ok⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.linked_take
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.extend_linked
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.complete_path

end
end ProtogaLattice.Akita.Fresh24.Factored.Argument
