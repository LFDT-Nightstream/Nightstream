import W22Application
import W24CreateVerifier

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Public

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
open Exec Exec.IVC Exec.IVC.Lane.JointHistory
open Fresh24.Transaction
open K30 (retries queries)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

variable (r : Early.Registered)

abbrev Output := ∀ c, (Application.run r c).Output

abbrev Input := ∀ c, Fin ((r.circuits.lane c).dk.cs.w) → Fin Q

variable (o : Output r) (u : Input r)

def job (c : Fin r.k) : Exec.IVC.Lane.JointHistory.Instance :=
  { r.batch.jobs c with
    final := (o c).final
    values := fun i => ((Application.run r c).values (o c) i).val
    finalBound := fun i => ((Application.run r c).values (o c) i).isLt }

def batch : Exec.IVC.Lane.JointHistory.Batch r.e r.k :=
  { r.batch with jobs := job r o }

theorem fits : (batch r o).Fits :=
  ⟨r.fits.bounds, r.fits.packing, r.fits.layout, r.fits.spans, r.fits.wf,
    r.fits.small, r.fits.size⟩

def header (c : Fin r.k) : DirectFresh.DirectProfile.DirectHeader (r.circuits.lane c) where
  z0 := (job r o c).statement.start
  zn := (job r o c).statement.finish
  state := Fin.addCases (u c) ((r.circuits.lane c).scheme.hash
    ⟨(r.circuits.lane c).scheme.key, 1, (job r o c).statement.start, (job r o c).statement.finish,
      (r.circuits.lane c).scheme.default⟩)
  binds := by funext j; exact Fin.addCases_right j

def register : Early.Registered :=
  { r with
    batch := batch r o
    fits := fits r o
    header := header r o u
    aligned := fun _ => ⟨rfl, rfl⟩ }

theorem fixed : Application.FixedROM (register r o u) := by
  intro c i
  exact congrArg Fin.val (Fin.append_left (Application.run r c).rom (o c).ram i)

theorem statement (c : Fin r.k) :
    ((register r o u).batch.jobs c).statement = (Application.run r c).statement 1 (o c) := by
  change (Application.run r c).statement (r.batch.counts c) (o c) = _
  rw [r.one c]

theorem input (c : Fin r.k) (i : Fin (r.circuits.lane c).dk.cs.w) :
    (header r o u c).state (Fin.castAdd _ i) = u c i := by
  simp only [header, Fin.addCases_left]

theorem state_link (c : Fin r.k) :
    (fun i => ((register r o u).header c).state (Fin.natAdd _ i)) =
      (r.circuits.lane c).scheme.hash
        ⟨(r.circuits.lane c).scheme.key, 1, (job r o c).statement.start,
          (job r o c).statement.finish, (r.circuits.lane c).scheme.default⟩ :=
  (header r o u c).binds

end
end ProtogaLattice.Akita.W22.Public

#audit_axioms ProtogaLattice.Akita.W22.Public.fits
#audit_axioms ProtogaLattice.Akita.W22.Public.fixed
#audit_axioms ProtogaLattice.Akita.W22.Public.statement
#audit_axioms ProtogaLattice.Akita.W22.Public.input
#audit_axioms ProtogaLattice.Akita.W22.Public.state_link
