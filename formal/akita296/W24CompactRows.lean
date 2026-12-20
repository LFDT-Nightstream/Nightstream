import W24Execution
import W24CompactExecution
import W24Profile

/-! DR-034 and DR-035. The W24 registry reconstructs the compact header,
lane cells and packing from the public claims and the direct input words. -/

set_option autoImplicit false
set_option maxRecDepth 16000
set_option maxHeartbeats 320000

namespace ProtogaLattice.Akita.Fresh24.Compact

open NightstreamFPrime.Spec.Compression.Akita (Table)
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate (WholeRunClaims)
open ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun (Registered)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC

noncomputable section

def Statement := (st : {C : WholeRunClaims // Profile.Size C}) × IVC.CompactLane.Direct.ThreeRun.Input st.val

namespace Statement
variable (st : Statement)

abbrev claims := st.1.val
abbrev size := st.1.property
abbrev input := st.2

def registered := Profile.register st.claims st.size st.input

def rows : Early.ApplicationRows where
  frame := st.registered.geom
  profile := st.registered.profile
  link := IVC.CompactLane.Direct.ThreeRun.link st.claims
  header := st.registered.hdr
  width := rfl
  arity := st.registered.geometry.arity

theorem checked (w : Table) (h : Early.CheckedRows st.rows w) : ClearedRows st.registered w := by
  dsimp only [Early.CheckedRows, Early.ApplicationRows.batches, rows] at h
  unfold ClearedRows Registered.batches
  exact h

instance : Starstream.Registration Statement where
  rows := rows
  cleared a := ClearedRows a.registered
  certified := checked

instance : Starstream.Execution Statement where
  runs a := Executes a.registered
  Report a := Reports a.registered
  observe a := reports a.registered
  hit a := Hit a.registered
  account a := executes_or_hit a.registered

theorem truth :
    Starstream.TrueStatement st ↔ TrueStatement st.registered := Iff.rfl

theorem header (c : Fin 3) :
    (st.rows.header c).z0 = (st.claims.claim c).z0 ∧
    (st.rows.header c).zn = (st.claims.claim c).zn ∧
    ∀ j, (st.rows.header c).state (Fin.castAdd _ j) = st.input c j :=
  ⟨rfl, rfl, fun j => (originalHeader st.registered c).2.2.2.2 j⟩

end Statement
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.Statement.checked
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.Statement.truth
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.Statement.header
end
end ProtogaLattice.Akita.Fresh24.Compact
