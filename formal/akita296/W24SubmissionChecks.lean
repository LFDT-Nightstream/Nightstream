import W24Submission

/-! DR-034 Small, kind 17. The compact body is decoded at the registered
widths. The opening is checked as a typed clear suffix on the same pages. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 380000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Page Decommits)
open ProtogaLattice.Exec
open Starstream (Transcript Oracle commitment point)
open W24 (SetupVector)
open DirectBytes (Draws)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC

noncomputable section
local instance : Algebra Zq (Fq2 Memory.fieldModulus 2) :=
  inferInstanceAs (Algebra (ZMod Memory.fieldModulus) (Fq2 Memory.fieldModulus 2))
local instance : Degree2 (Fq2 Memory.fieldModulus 2) := challengeDegreeTwo
variable {Id : Type} (registry : Id → Compact.Statement) (s : SetupVector)

def selected (p : Transcript Id) := registry (p.wire 0).data.1.1

abbrev Body (raw : ByteArray) (p : Transcript Id) :=
  Argument raw (widths (selected registry p).rows) tails

structure PrefixChecks {raw : ByteArray} (p : Transcript Id) (a : Body registry raw p)
    (draws : Draws) : Prop where
  parsed : compact (selected registry p) raw = some a
  first : commitment (p.wire 0) = a.payload
  last : commitment (p.wire 75) = a.payload
  pointAt : point (p.wire 75) 0 = List.ofFn draws.main
  valueAt : Starstream.value (p.wire 75) 0 = a.value
  pages : a.Presented (selected registry p).rows draws p
  equations : a.Checked (selected registry p).rows draws

theorem PrefixChecks.linked {raw : ByteArray} {p : Transcript Id}
    {a : Body registry raw p} {draws : Draws} (checks : PrefixChecks registry p a draws) :
    a.Linked draws registry p .compact := by
  obtain ⟨decoded, words⟩ := read_iff.mp checks.parsed
  exact ⟨decoded, fun c => ⟨rfl, words c⟩, checks.first, checks.last,
    checks.pointAt, checks.valueAt, checks.pages⟩

abbrev Suffix (p : Transcript Id) :=
  W24Link.Checks s Page.read Starstream.opening commitment Starstream.value point p

def ClearAccepts (raw : ByteArray) (p : Transcript Id) : Prop :=
  ∃ (a : Body registry raw p) (draws : Draws), PrefixChecks registry p a draws ∧ Suffix s p

theorem to_typed {raw : ByteArray} {p : Transcript Id} (ok : ClearAccepts registry s raw p) :
    Starstream.Accepted registry s p := by
  obtain ⟨a, draws, checks, suffix⟩ := ok
  exact (a.verifier_iff_suffix draws registry p s (PrefixChecks.linked registry checks)
    checks.equations).mpr suffix

theorem rejects_changed_input {raw : ByteArray} {p : Transcript Id}
    (altered : ∀ a : Body registry raw p, decode .compact raw _ tails = some a →
      (selected registry p).input ≠ a.inputs) : ¬ ClearAccepts registry s raw p := by
  rintro ⟨a, _, checks, _⟩
  obtain ⟨parsed, aligned⟩ := (compact_iff _).mp checks.parsed
  exact altered a parsed aligned

def FalseSubmission (sub : Submission Id) (table : Oracle Id) : Prop :=
  let p := path registry s sub table
  ClearAccepts registry s sub.raw p ∧ ¬Compact.TrueStatement (selected registry p).registered

theorem same_submission (attacker : Prover Id) (table : Oracle Id)
    (bad : FalseSubmission registry s (attacker.run table) table) :
    let p := Starstream.original registry s (project attacker) table
    Starstream.Accepted registry s p ∧ ¬Starstream.TrueStatement (Starstream.statement registry p) := by
  rw [fixed_run]
  exact ⟨to_typed registry s bad.1, fun h => bad.2 ((Compact.Statement.truth _).mp h)⟩

def Delivered (p : Transcript Id) (payload : Starstream.Payload) (ω : root.Weak) : Prop :=
  Decommits (W24.rootKey s) (fun _ => 31) (fun _ => True) payload (some ω) ∧
  Compact.ClearedRows (selected registry p).registered (Starstream.source ω) ∧
  Compact.Executes (selected registry p).registered (Starstream.source ω)

private theorem deliver {p : Transcript Id} {ω : root.Weak} {payload : Starstream.Payload}
    (opened : Starstream.Opens registry s p ω)
    (runs : Starstream.Execution.runs (Starstream.statement registry p) (Starstream.source ω))
    (same : commitment (p.wire 0) = payload) : Delivered registry s p payload ω := by
  subst payload
  exact ⟨opened.binding, opened.equations, runs⟩

private theorem delivery {budget : ℕ} (attacker : Prover Id) (coins : Starstream.Coins Id budget)
    (ok : Starstream.ExecutionRecovered registry s (project attacker) coins)
    (p : Transcript Id) (eq : Starstream.original registry s (project attacker) coins.1 = p)
    (payload : Starstream.Payload) (same : commitment (p.wire 0) = payload) :
    ∃ ω, Starstream.recover registry s (project attacker) coins = some ω ∧
      Delivered registry s p payload ω := by
  subst p
  obtain ⟨ω, found, opened, runs⟩ := ok
  exact ⟨ω, found, deliver registry s opened runs same⟩

theorem opening_of_recovery {budget : ℕ} (attacker : Prover Id) (coins : Starstream.Coins Id budget)
    (ok : Starstream.ExecutionRecovered registry s (project attacker) coins) :
    let sub := attacker.run coins.1
    let p := path registry s sub coins.1
    ∀ (a : Body registry sub.raw p) (draws : Draws), PrefixChecks registry p a draws →
      ∃ ω, Starstream.recover registry s (project attacker) coins = some ω ∧
        Delivered registry s p a.payload ω :=
  fun a _ checked => delivery registry s attacker coins ok _
    (fixed_run registry s attacker coins.1) a.payload checked.first

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.PrefixChecks.linked
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.to_typed
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.rejects_changed_input
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.same_submission
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.opening_of_recovery
end
end ProtogaLattice.Akita.Fresh24.Factored.Small
