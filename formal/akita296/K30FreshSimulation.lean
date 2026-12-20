import K30FreshAccess

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

open NightstreamFPrime.Spec.RandomOracle

variable {I K Addr Z Out : Type} [Field K] [LinearOrder I]
  (decode : I → Option Addr)

def probe (j : Option I) (known : I → K)
    (cont : (I → K) → OracleComp Addr Ticket Out) : OracleComp Addr Ticket Out :=
  match j with
  | none => cont known
  | some i =>
    match decode i with
    | none => cont (Function.update known i 0)
    | some p => .query p fun y => cont (Function.update known i (bit K y))

private theorem increment {e : OracleComp Addr Ticket Out} {q : ℕ}
    (h : e.QueryBound q) : e.QueryBound (q + 1) := by
  induction h with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

theorem probe_bound (j : Option I) (known : I → K)
    (cont : (I → K) → OracleComp Addr Ticket Out) {q : ℕ}
    (bounded : ∀ d, (cont d).QueryBound q) :
    (probe decode j known cont).QueryBound (q + 1) := by
  cases j with
  | none => exact increment (bounded _)
  | some i =>
    cases h : decode i with
    | none => rw [probe, h]; exact increment (bounded _)
    | some p => rw [probe, h]; exact .query _ _ q fun _ => bounded _

theorem probe_visible (j : Option I) (s : Finset I) (h : Addr → Ticket)
    (cont : (I → K) → OracleComp Addr Ticket Out) :
    let d := diagonal K decode h
    let e := probe decode j (visible s d) cont
    let e' := cont (visible (j.toFinset ∪ s) d)
    e.run h = e'.run h ∧ e.queries h = (j.bind decode).toList ++ e'.queries h := by
  dsimp only
  cases j with
  | none => simp [probe]
  | some i =>
    have ins : visible ((some i).toFinset ∪ s) (diagonal K decode h) =
        Function.update (visible s (diagonal K decode h)) i (diagonal K decode h i) := by
      funext k
      by_cases eq : k = i <;> simp [visible, eq]
    rw [ins]
    cases hi : decode i <;> simp [probe, hi, diagonal, OracleComp.run, OracleComp.queries]

namespace Tree

variable [Fintype I] (φ : Z → I → K) (seed : Mask I K)

def simulate : Tree Addr Z K Out → Book I K → (I → K) → OracleComp Addr Ticket (Out × Book I K)
  | .done out, b, _ => .done (out, b)
  | .ticket p next, b, known => .query p fun y => (next y).simulate b known
  | .extra z next, b, known =>
    let v := φ z
    let c := b.step v
    probe decode (b.pick v) known fun d => (next (reply seed c.coeff d v)).simulate c d

theorem simulate_bound {t : Tree Addr Z K Out} {q : ℕ} (bounded : t.Bounded q)
    (b : Book I K) (known : I → K) : (t.simulate decode φ seed b known).QueryBound q := by
  induction bounded generalizing b known with
  | done => exact .done _ _
  | ticket _ _ _ _ ih => exact .query _ _ _ fun y => ih y _ _
  | extra _ _ _ _ ih =>
    rw [simulate]
    apply probe_bound
    intro d
    exact ih _ _ _

end Tree

variable [Fintype I] (φ : Z → I → K) (M : Mask I K) (h : Addr → Ticket)

def view (z : Z) : K := value M (diagonal K decode h) (φ z)

private theorem extra_probe (seed : Mask I K) (z : Z) (next : K → Tree Addr Z K Out)
    (b : Book I K) :
    let v := φ z
    let c := b.step v
    let d := diagonal K decode h
    let e := (Tree.extra z next).simulate decode φ seed b (visible b.used d)
    let e' := (next (reply seed c.coeff (visible c.used d) v)).simulate
      decode φ seed c (visible c.used d)
    e.run h = e'.run h ∧ e.queries h = ((b.pick v).bind decode).toList ++ e'.queries h := by
  have out := probe_visible decode (b.pick (φ z)) b.used h (fun d =>
    (next (reply seed (b.step (φ z)).coeff d (φ z))).simulate decode φ seed (b.step (φ z)) d)
  rw [← b.step_used (φ z)] at out
  exact out

theorem Tree.simulation (t : Tree Addr Z K Out) (b : Book I K) :
    let V := view decode φ M h
    let d := diagonal K decode h
    let qs := t.queries h V
    let last := b.after φ qs
    let seed := M + shift d last.coeff
    let e := t.simulate decode φ seed b (visible b.used d)
    e.run h = (t.run h V, last) ∧ e.queries h = b.access φ decode qs := by
  dsimp only
  induction t generalizing b with
  | done => exact ⟨rfl, rfl⟩
  | ticket p next ih =>
    exact ⟨(ih (h p) b).1, congrArg (List.cons p) (ih (h p) b).2⟩
  | extra z next ih =>
    let y := view decode φ M h z
    let qs := (next y).queries h (view decode φ M h)
    let c := b.step (φ z)
    have eq := extra_probe decode φ h (M + shift (diagonal K decode h) (c.after φ qs).coeff) z next b
    dsimp only at eq
    have fix : reply (M + shift (diagonal K decode h) (c.after φ qs).coeff) c.coeff
        (visible c.used (diagonal K decode h)) (φ z) = y := b.next_reply φ z qs M _
    rw [fix] at eq
    exact ⟨eq.1.trans (ih y c).1, eq.2.trans (congrArg _ (ih y c).2)⟩

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.probe
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.probe_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.probe_visible
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.simulate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.simulate_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.view
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.simulation
