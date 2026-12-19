import W24FactoredPrefix
import W24FactoredScan

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Factored.Argument
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open DirectBytes (Widths Draws roundCounts)
open Early.Transcript
open ProtogaLattice.Compression.Lib
attribute [local irreducible] scan

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

variable {raw : ByteArray} {widths : Widths} {tails : Tails}
    (a : Argument raw widths tails) (r : Early.ApplicationRows) (draws : Draws)

def batch (g : Fin 2) :=
  scan (fun i => freshRow (draws.alpha g i) (draws.fresh g i) (a.fresh g i)) 0

def scalarBatch :=
  scan (fun i => scalarRow (draws.main i) (a.main i))
    (combinedClaim a.named draws.omega draws.mu)

def expand : DirectBytes.Argument raw widths (degrees tails) where
  inputs := a.inputs
  fresh g := (a.batch draws g).1
  named := a.named
  witness := a.witness
  canonical := a.canonical
  main := (a.scalarBatch draws).1
  value := a.value
  akita := a.akita
  complete := a.complete

def transcript := (a.expand draws).transcript r draws

def last (g : Fin 2) := (a.batch draws g).2

def result : BatchResults r.batches :=
  fun g => (draws.alpha g, draws.gamma g, draws.beta g, List.ofFn (draws.fresh g), a.last draws g)

def weight :=
  mle (List.ofFn draws.main)
    (combinedG (scalarWeights r.batches small512.group (weights r.frame r.profile small512)
      (a.result r draws)) draws.omega draws.mu)

/-- Arithmetic after compact decoding in `compress/verifier.rs::verify_fresh_only`.
The two recurrences evaluate quotient tails and scalar pairs directly.
Challenges, registration and the Akita opening are external to these equations. -/
def Checked : Prop :=
  (∀ g, a.last draws g = IVC.DirectFresh.terminal (r.batches g) (a.result r draws g) a.named) ∧
    (a.scalarBatch draws).2 = a.value * a.weight r draws

theorem fresh_check (g : Fin 2) :
    checkWire ((a.transcript r draws).fresh g).wireRows 0 = some (a.last draws g) := by
  exact scan_wire (fun i => freshRow (draws.alpha g i) (draws.fresh g i) (a.fresh g i)) 0
    (show (tails g).val + 1 ≤ 8 from (tails g).isLt)

theorem scalar_check :
    check (a.transcript r draws).main (combinedClaim a.named draws.omega draws.mu) =
      some (a.scalarBatch draws).2 :=
  scan_check (fun i => scalarRow (draws.main i) (a.main i))
    (combinedClaim a.named draws.omega draws.mu)

theorem result_eq :
    (a.transcript r draws).result (a.last draws) = a.result r draws := by
  funext g
  simp [transcript, Data.result, DirectBytes.Argument.transcript, BatchTrace.out,
    BatchTrace.rows, result, Function.comp_def]

theorem weight_eq :
    (a.transcript r draws).weight (a.last draws) = a.weight r draws := by
  unfold Data.weight
  rw [result_eq]
  have pt : (a.transcript r draws).point = List.ofFn draws.main := (a.expand draws).scalarPoint r draws
  rw [pt]
  rfl

theorem checked_iff :
    a.Checked r draws ↔ ((a.expand draws).transcript r draws).Checked (a.expand draws).value := by
  change a.Checked r draws ↔ (a.transcript r draws).Checked a.value
  constructor
  · rintro ⟨terminal, main⟩
    refine ⟨a.last draws, a.fresh_check r draws, ?_, ?_⟩
    · rw [a.result_eq r draws]
      exact terminal
    · rw [a.weight_eq r draws, ← main]
      exact a.scalar_check r draws
  · rintro ⟨out, valid, terminal, main⟩
    have eq : out = a.last draws := funext fun g =>
      Option.some.inj ((valid g).symm.trans (a.fresh_check r draws g))
    subst out
    rw [a.result_eq r draws] at terminal
    rw [a.weight_eq r draws] at main
    exact ⟨terminal, Option.some.inj ((a.scalar_check r draws).symm.trans main)⟩

theorem sections {version : Version} (decoded : decode version raw widths tails = some a) :
    a.encode version = raw ∧ (a.expand draws).inputs = a.inputs ∧
    (a.expand draws).named = a.named ∧ (a.expand draws).value = a.value ∧
    (a.expand draws).commitment = raw.extract (a.witness.offset + 8) a.witness.stop ∧
    (a.expand draws).opening = raw.extract (a.akita.offset + 8) raw.size ∧
    (a.expand draws).akita.stop = raw.size :=
  ⟨(original decoded).1, rfl, rfl, rfl, rfl, (original decoded).2.2.1, a.complete⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.fresh_check
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.scalar_check
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.result_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.weight_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.checked_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Argument.sections

end
end ProtogaLattice.Akita.Fresh24.Factored.Argument
