import W22CompiledPacking

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Compiled

open Exec Exec.IVC Exec.IVC.Lane.JointHistory
open Exec.IVC.DirectFresh
open Fresh24.Transaction (Create)
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable {e : ℕ} (run : Fin 3 → RunSpec e) (a : Seed)

def header (c : Fin 3) : DirectProfile.DirectHeader ((circuits run a).lane c) where
  z0 := (initial run c).statement.start
  zn := (initial run c).statement.finish
  state := Fin.addCases (fun _ => 0) (((circuits run a).lane c).scheme.hash
    ⟨((circuits run a).lane c).scheme.key, 1, (initial run c).statement.start,
      (initial run c).statement.finish, ((circuits run a).lane c).scheme.default⟩)
  binds := by funext j; exact Fin.addCases_right j

variable (size : Size run)

def direct : W22.Early.Registered where
  e := e
  k := 3
  batch := batch run a
  fits := fits run a
  one := single run a
  profile := profile run a
  header := header run a
  aligned _ := ⟨rfl, rfl⟩
  groups := 2
  split := grouping
  degree _ := rfl
  size := by intro g; fin_cases g <;> decide
  width := by decide
  packed := within _ size.table
  support := supports run a size

theorem eligible (c : Fin 3) :
    (batch run a).counts c = 1 ∧ DirectLayout (ℓ₀ := 6) ((circuits run a).lane c) ∧
    ∀ l cell, cell ∈ ((circuits run a).lane c).dk.cs.mats l → cell.col.val ≠ 0 →
      0 < ((circuits run a).lane c).lay.span.width ((binEquiv e).symm cell.col) :=
  ⟨single run a c, direct_layout run c a, mapped run c⟩

theorem shape : W22.Early.Shape (W22.Early.describe (direct run a size)) :=
  ⟨rfl, rfl, rfl⟩

variable (tx : Create)

def registry : Registry where
  tx := tx
  cols := e
  run := run
  direct seed := direct run seed size
  shape seed := shape run seed size
  seed _ := rfl
  programs _ _ := rfl

local notation "R" => registry run size tx

theorem direct_programs (c : Fin 3) :
    W22.Application.run ((R).direct a) (W22.Public.lane _ ((R).shape a) c) = run c := rfl

theorem folded_programs (v : Folded) (c : Fin 3) :
    (deploy R a v).run c = run c := rfl

theorem folded_statement (v : Folded) (state : K30.Joint.PublicState (deploy R a v))
    (pre : state.Pre) (c : Fin 3) :
    let st := (run c).statement ((v.val c).val + 1) (state.output c)
    (state.steps c).toNat = (v.val c).val + 1 ∧ (state.header c).initial = st.start ∧
      (state.header c).final = st.finish := pre.1 c

variable {bytes : ℕ}

def submitted {r : W22.Early.Registered} (proof : W22.Public.Proof r bytes) :=
  W22.Public.register r proof.output proof.input

theorem submitted_statement {r : W22.Early.Registered} (proof : W22.Public.Proof r bytes)
    (c : Fin r.k) : ((submitted proof).batch.jobs c).statement =
      (W22.Application.run r c).statement 1 (proof.output c) :=
  W22.Public.statement r proof.output proof.input c

theorem submitted_program (q : W22.Public.Proof ((R).direct a) bytes) (c : Fin 3) :
    ((submitted q).batch.jobs c).statement =
      (run c).statement 1 (q.output c) :=
  submitted_statement q c

theorem submitted_format {r : W22.Early.Registered} (h : W22.Early.Shape (W22.Early.describe r))
    (q : W22.Public.Proof r bytes) (parse : NightstreamFPrime.Spec.Compression.Akita.Extract.Reader (Body bytes)) :
    (W22.Public.format r h parse).registered
      (W22.Public.stream r q 0) =
    W22.Early.describe (submitted q) :=
  W22.Public.registration r h parse q

end
end ProtogaLattice.Akita.Automatic.Compiled

#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.header
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.direct
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.eligible
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.shape
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.registry
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.direct_programs
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.folded_programs
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.folded_statement
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.submitted
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.submitted_statement
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.submitted_program
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.submitted_format
