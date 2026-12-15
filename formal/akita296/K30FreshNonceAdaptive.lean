import K30FreshNonceLog

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 1024

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace
attribute [local irreducible] Fresh.encode

namespace Nonce

open Lane NightstreamFPrime.Spec.RandomOracle

variable {Root Proof Link K : Type} {m : ℕ} [Field K]
    (D : Setup Root Proof (Value × Link) K m)
    (P : Local.Pcs Root Proof Link) (id : Scope) (A : Key)

variable [DecidableEq K] {Out : Type}
    (t : Domain.Prover (PCS.Tag Root (Value × Link)) (Proof × Proof) K m Out)
    (pick : Out → Unmix.Vector)

def keeps (h : H Root Proof (Value × Link)) (M : Randomness K m) (n : Value) : Prop :=
  let view := D.oracle M h
  let v := pick (t.run h view)
  (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 →
    retained D P id A v n h (t.queries h view)

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype K]

def available (h : H Root Proof (Value × Link)) (M : Randomness K m) (n : Value) : Prop :=
  let view := D.oracle M h
  clean tag (t.queries h view) n ∧
    Local.enough D (wrap P n) id A (pick (t.run h view)) h

theorem available_le {q : ℕ} (small : m ≤ 3 * 2 ^ 16) (count : t.Bounded q) :
    (𝔼 h, 𝔼 M, 𝔼 n : Value, if ¬ available D P id A t pick h M n then (1 : ℝ) else 0) ≤
      (q : ℝ) / 2 ^ 64 + 5 / 2 ^ 28 := by
  let good := fun o n => Local.enough D (wrap P n) id A (pick o)
  have fixed : ∀ o n, (𝔼 h, if ¬ good o n h then (1 : ℝ) else 0) ≤ 5 / 2 ^ 28 := by
    intro o n
    refine le_trans (le_of_eq ?_) (Local.enough_le D (wrap P n) id A (pick o) small)
    refine Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun _ _ => ?_
    dsimp only [good]
    congr 1
  refine le_trans ?_ (adaptive tag D.decode t count good (fun o n =>
    stable D P id A (pick o) n) fixed)
  refine Finset.expect_le_expect fun h _ => Finset.expect_le_expect fun M _ =>
    Finset.expect_le_expect fun n _ => ?_
  dsimp only [available, good, Domain.oracle]
  refine le_of_eq ?_
  congr 1

theorem keeps_le {q : ℕ} (small : m ≤ 3 * 2 ^ 16) (count : t.Bounded q) :
    (𝔼 h, 𝔼 M, 𝔼 n : Value, if ¬ keeps D P id A t pick h M n then (1 : ℝ) else 0) ≤
      (q : ℝ) / 2 ^ 64 + 5 / 2 ^ 28 := by
  refine le_trans ?_ (available_le D P id A t pick small count)
  refine Finset.expect_le_expect fun h _ => Finset.expect_le_expect fun M _ =>
    Finset.expect_le_expect fun n _ => ?_
  split
  next bad =>
    have missing : ¬ available D P id A t pick h M n :=
      fun yes => bad fun short => retain D P id A _ n h short yes.2 _ yes.1
    exact le_of_eq (ite_eq_left missing).symm
  next => positivity

theorem adaptive_read {q : ℕ} (small : m ≤ 3 * 2 ^ 16) (count : t.Bounded q)
    (budget : q ≤ 2 ^ 40) :
    (𝔼 h, 𝔼 M, 𝔼 n : Value, if ¬ keeps D P id A t pick h M n then (1 : ℝ) else 0) ≤
      21 / 2 ^ 28 := by
  have bound : (q : ℝ) ≤ 2 ^ 40 := by exact_mod_cast budget
  refine (keeps_le D P id A t pick small count).trans ?_
  exact (add_le_add (div_le_div_of_nonneg_right bound (by positivity : (0 : ℝ) ≤ 2 ^ 64))
    (le_refl (5 / 2 ^ 28 : ℝ))).trans (by norm_num)

end Nonce

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.available
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.available_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.keeps
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.keeps_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.adaptive_read
