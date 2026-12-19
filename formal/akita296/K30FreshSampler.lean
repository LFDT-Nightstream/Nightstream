import K30FreshSlices
import K30FreshSimulation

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

attribute [local instance] cubeOrder

namespace Sampling

variable {K : Type} [Field K] {m n : ℕ}

open NightstreamFPrime.Spec.RandomOracle

def pad (coins : Fin n → K) (i : ℕ) : K := if h : i < n then coins ⟨i, h⟩ else 0

theorem pad_cons (x : K) (coins : Fin n → K) :
    pad (Fin.cons x coins : Fin (n + 1) → K) 0 = x ∧
    pad (Fin.cons x coins : Fin (n + 1) → K) ∘ Nat.succ = pad coins := by
  constructor
  · simp [pad]
  · funext i
    by_cases hi : i < n
    · have eq : (⟨i + 1, Nat.succ_lt_succ hi⟩ : Fin (n + 1)) = (⟨i, hi⟩ : Fin n).succ := rfl
      simp only [Function.comp_apply, pad, dite_eq_left (Nat.succ_lt_succ hi), dite_eq_left hi]
      rw [eq, Fin.cons_succ]
    · simp [Function.comp, pad, hi]

theorem average_cons [Fintype K] (f : (ℕ → K) → ℝ) (q : ℕ) :
    𝔼 coins : Fin (q + 1) → K, f (pad coins) =
      𝔼 x : K, 𝔼 coins : Fin q → K, f (pad (Fin.cons x coins : Fin (q + 1) → K)) := by
  rw [← Finset.expect_product', Finset.univ_product_univ]
  exact (Fintype.expect_equiv (Fin.consEquiv (fun _ : Fin (q + 1) => K)) _ _ (fun _ => rfl)).symm

variable {Addr Out : Type} [DecidableEq K] (decode : Cube m → Option Addr)

def compile : Tree Addr (Wire K m) K Out → Frame K m → (Cube m → K) → (ℕ → K) →
    OracleComp Addr Ticket Out
  | .done out, _, _, _ => .done out
  | .ticket p next, s, known, coins =>
    .query p fun y => compile (next y) s known (coins ∘ Nat.succ)
  | .extra z next, s, known, coins =>
    probe decode (s.basis.pivot z) known fun d =>
      match s.pivot z with
      | none => compile (next (s.determined d z)) (s.extend z) d (coins ∘ Nat.succ)
      | some (i, j) =>
        compile (next (coins 0)) (s.insert z i j (coins 0)) d (coins ∘ Nat.succ)

theorem compile_bound {t : Tree Addr (Wire K m) K Out} {q : ℕ} (bounded : t.Bounded q)
    (s : Frame K m) (known : Cube m → K) (coins : ℕ → K) :
    (compile decode t s known coins).QueryBound q := by
  induction bounded generalizing s known coins with
  | done => exact .done _ _
  | ticket _ _ _ _ ih => exact .query _ _ _ fun y => ih y _ _ _
  | extra z _ _ _ ih =>
    rw [compile]
    apply probe_bound
    intro d
    cases s.pivot z with
    | none => exact ih _ _ _ _
    | some ij => cases ij; exact ih _ _ _ _

variable (h : Addr → Ticket) (s : Frame K m) (coins : ℕ → K)

theorem extra_run (z : Wire K m) (next : K → Tree Addr (Wire K m) K Out) :
    let d := diagonal K decode h
    let newValues := visible (s.extend z).active d
    (compile decode (.extra z next) s (visible s.active d) coins).run h =
      match s.pivot z with
      | none => (compile decode (next (s.determined d z)) (s.extend z) newValues
          (coins ∘ Nat.succ)).run h
      | some (i, j) => (compile decode (next (coins 0)) (s.insert z i j (coins 0))
          newValues (coins ∘ Nat.succ)).run h := by
  dsimp only
  rw [compile, (probe_visible decode (s.basis.pivot z) s.active h _).1]
  let _ : DecidableEq (Cube m) := @LinearOrder.toDecidableEq (Cube m) (cubeOrder m)
  have active : (s.basis.pivot z).toFinset ∪ s.active = (s.extend z).active := by
    ext i
    simp [Frame.extend]
  have read : s.determined (visible (s.extend z).active (diagonal K decode h)) z =
      s.determined (diagonal K decode h) z := by
    unfold Frame.determined
    congr 1
    exact Finset.sum_congr rfl fun i hi => by simp [visible, hi]
  cases pick : s.pivot z with
  | none => simp only [active, read]
  | some ij => cases ij; simp only [active]

end Sampling

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.pad
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.pad_cons
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.average_cons
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.compile
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.compile_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.extra_run
