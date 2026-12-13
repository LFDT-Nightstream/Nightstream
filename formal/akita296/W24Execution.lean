import W24Memory
import W24Recovery

/-! DR-034 Small. The coordinator, UTXO and interleaving claims refer to the
same extracted W, the same registry entry and their original public states. -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1250000

namespace ProtogaLattice.Akita.Fresh24.Starstream

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open Fin.CommRing
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable (st : Statement)

def memory (c : Fin 3) :=
  let f := st.registered.frame
  (f.run c).memoryData f.seed (f.checked c)

def evidence (w : Table) (c : Fin 3) :=
  let r := st.registered
  r.profile.evidence (IVC.DirectFresh.ThreeRunCreate.read r.frame) r.header w c

def Executes (w : Table) : Prop :=
  ∀ c, Application.Executes (memory st c) (evidence st w c)

abbrev Reports := (c : Fin 3) →
  Application.Report (lanes st.registered.frame c).types Memory.Digest
    (Fin (st.registered.frame.run c).app.width → Memory.F) (Fin 42 → Memory.F)

def reports (w : Table) : Reports st :=
  fun c => Application.report (memory st c) (evidence st w c)

def Hit (r : Reports st) : Prop := ∃ c : Fin 3, Application.Hit (memory st c) (r c)

theorem executes_or_hit {w : Table} (cleared : Early.ClearedRows st.registered w) :
    Executes st w ∨ Hit st (reports st w) := by
  by_cases h : Hit st (reports st w)
  · exact Or.inr h
  · refine .inl fun c => ?_
    exact (Application.executes_or_hit (memory st c) (st.registered.frame.checked c).checks
      (evidence st w c) (cleared.valid c)).resolve_right fun hit => h ⟨c, hit⟩

class Execution (A : Type) [Registration A] where
  runs : A → Table → Prop
  Report : A → Type
  observe : ∀ a, Table → Report a
  hit : ∀ a, Report a → Prop
  account : ∀ a w, Registration.cleared a w → runs a w ∨ hit a (observe a w)

instance : Execution Statement where
  runs := Executes
  Report := Reports
  observe := reports
  hit := Hit
  account a _ := executes_or_hit a

/-- One extracted assignment satisfies the registered rows and the executions. -/
def TrueStatement {A : Type} [Registration A] [Execution A] (a : A) : Prop :=
  ∃ w : Table, Registration.cleared a w ∧ Execution.runs a w

variable {Id : Type} {A : Type} [Registration A] [Execution A] (registry : Id → A) (s : W24.SetupVector)

def ExecutionRecovered {budget : ℕ} (prover : Producer Id) (coins : Coins Id budget) : Prop :=
  let p := original registry s prover coins.1
  ∃ ω, recover registry s prover coins = some ω ∧ Opens registry s p ω ∧
    Execution.runs (statement registry p) (source ω)

theorem recovered_true {budget : ℕ} {prover : Producer Id} {coins : Coins Id budget}
    (ok : ExecutionRecovered registry s prover coins) :
    TrueStatement (statement registry (original registry s prover coins.1)) := by
  obtain ⟨ω, _, opened, executes⟩ := ok
  exact ⟨source ω, opened.equations, executes⟩

theorem execution_or_report {budget : ℕ} {prover : Producer Id} {coins : Coins Id budget}
    (ok : Recovered registry s prover coins) :
    ExecutionRecovered registry s prover coins ∨
      ∃ ω, recover registry s prover coins = some ω ∧
        let st := statement registry (original registry s prover coins.1)
        Registration.cleared st (source ω) ∧ Execution.hit st (Execution.observe st (source ω)) := by
  obtain ⟨ω, found, opened⟩ := ok
  rcases Execution.account _ _ opened.equations with runs | hit
  · exact .inl ⟨ω, found, opened, runs⟩
  · exact .inr ⟨ω, found, opened.equations, hit⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.executes_or_hit
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.recovered_true
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.execution_or_report

end
end ProtogaLattice.Akita.Fresh24.Starstream
