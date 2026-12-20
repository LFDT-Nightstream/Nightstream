import W24FactoredRun
import W24CompactRows

set_option autoImplicit false
set_option maxRecDepth 16000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small
open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate (lanes)
open Starstream (Registration Transcript application)
open DirectBytes (Widths Draws roundCounts)

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

def tails : Tails := fun _ => 7

def widths (r : Early.ApplicationRows) : Widths := fun c => (lanes r.frame c).dk.cs.w

theorem schedule (r : Early.ApplicationRows) :
    (roundCounts 0, roundCounts 1, r.profile.wVars) = (22, 21, 24) ∧
    (∀ g, (tails g).val + 2 = (r.batches g).d + 1) := by
  rw [r.width]
  exact ⟨rfl, fun _ => rfl⟩

def word (r : Early.ApplicationRows) (c : Fin 3) (j : Fin (widths r c)) : Fin Memory.fieldModulus :=
  (r.header c).state (Fin.castAdd _ j)

def read (version : Version) (r : Early.ApplicationRows) (raw : ByteArray) :
    Option (Argument raw (widths r) tails) := do
  let a ← decode version raw (widths r) tails
  guard (∀ c j, word r c j = a.inputs c j)
  return a

theorem read_iff {version : Version} {r : Early.ApplicationRows} {raw : ByteArray}
    {a : Argument raw (widths r) tails} :
    read version r raw = some a ↔ decode version raw (widths r) tails = some a ∧
      ∀ c j, (r.header c).state (Fin.castAdd _ j) = a.inputs c j := by
  change _ ↔ _ ∧ ∀ c j, word r c j = a.inputs c j
  unfold read
  cases h : decode version raw (widths r) tails with
  | none => simp
  | some b =>
    by_cases good : ∀ c j, word r c j = b.inputs c j
    · simp [guard, good]
      rintro rfl
      exact fun _ _ => rfl
    · simp [guard, good]
      rintro rfl
      simpa using good

def full (st : Starstream.Statement) := read .full (Early.full st.registered)

def compact (st : Compact.Statement) := read .compact st.rows

theorem full_iff (st : Starstream.Statement) {raw : ByteArray}
    {a : Argument raw (widths (Early.full st.registered)) tails} :
    full st raw = some a ↔ decode .full raw (widths (Early.full st.registered)) tails = some a ∧
      st.inputs = a.inputs := by
  rw [full, read_iff]
  apply and_congr_right
  intro _
  have words : ∀ c j, ((Early.full st.registered).header c).state (Fin.castAdd _ j) = st.inputs c j :=
    fun c j => st.claims.inputWords st.inputs c j
  simp only [words]
  exact ⟨fun h => funext fun c => funext (h c), fun h c j => congrFun (congrFun h c) j⟩

theorem compact_iff (st : Compact.Statement) {raw : ByteArray}
    {a : Argument raw (widths st.rows) tails} :
    compact st raw = some a ↔ decode .compact raw (widths st.rows) tails = some a ∧
      st.input = a.inputs := by
  rw [compact, read_iff]
  apply and_congr_right
  intro _
  have words := fun c => (st.header c).2.2
  simp only [words]
  exact ⟨fun h => funext fun c => funext (h c), fun h c j => congrFun (congrFun h c) j⟩

theorem accepted_prefix {Id A : Type} [Registration A] (registry : Id → A) (entry : Id)
    {raw : ByteArray} {version : Version}
    {a : Argument raw (widths (Registration.rows (registry entry))) tails}
    (draws : Draws) (template : W24Link.Data E)
    (parsed : read version (Registration.rows (registry entry)) raw = some a)
    (ok : a.Checked (Registration.rows (registry entry)) draws) :
    ∃ t : Transcript Id, t.rest.length = 75 ∧ (t.wire 0).data.1.1 = entry ∧
      a.Linked draws registry t version ∧ application registry t = some true := by
  obtain ⟨decoded, words⟩ := read_iff.mp parsed
  exact a.exists_application draws registry entry template decoded (fun c => ⟨rfl, words c⟩) ok

theorem full_prefix {Id : Type} (registry : Id → Starstream.Statement) (entry : Id)
    {raw : ByteArray} {a : Argument raw (widths (Registration.rows (registry entry))) tails}
    (draws : Draws) (template : W24Link.Data E)
    (parsed : full (registry entry) raw = some a)
    (ok : a.Checked (Registration.rows (registry entry)) draws) :
    ∃ t : Transcript Id, t.rest.length = 75 ∧ (t.wire 0).data.1.1 = entry ∧
      a.Linked draws registry t .full ∧ application registry t = some true :=
  accepted_prefix registry entry draws template parsed ok

theorem compact_prefix {Id : Type} (registry : Id → Compact.Statement) (entry : Id)
    {raw : ByteArray} {a : Argument raw (widths (Registration.rows (registry entry))) tails}
    (draws : Draws) (template : W24Link.Data E)
    (parsed : compact (registry entry) raw = some a)
    (ok : a.Checked (Registration.rows (registry entry)) draws) :
    ∃ t : Transcript Id, t.rest.length = 75 ∧ (t.wire 0).data.1.1 = entry ∧
      a.Linked draws registry t .compact ∧ application registry t = some true :=
  accepted_prefix registry entry draws template parsed ok

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.full_prefix
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.compact_prefix
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.schedule
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.read_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.full_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.compact_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.accepted_prefix

end
end ProtogaLattice.Akita.Fresh24.Factored.Small
