import K30FreshSampler
import K30FreshMonitor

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

variable {Addr Out : Type} [DecidableEq K]
  (decode : Cube m → Option Addr) (h : Addr → Ticket)

theorem conditional [Fintype K] {t : Tree Addr (Wire K m) K Out} {q : ℕ}
    (bounded : t.Bounded q) (f : Out → ℝ) (s : Frame K m) (ok : s.Good) :
    let d := diagonal K decode h
    s.integral d (fun M => f (t.run h (evaluate M d))) =
      s.mass d * 𝔼 coins : Fin q → K,
        f ((compile decode t s (visible s.active d) (pad coins)).run h) := by
  let d := diagonal K decode h
  induction bounded generalizing s with
  | done out q =>
    simp only [Tree.run, compile, OracleComp.run, Finset.expect_const Finset.univ_nonempty,
      Frame.const]
  | ticket p next q _ ih =>
    dsimp only
    rw [average_cons (fun coins =>
      f ((compile decode (.ticket p next) s (visible s.active d) coins).run h)) q]
    simp only [Tree.run, compile, OracleComp.run, (pad_cons _ _).2,
      Finset.expect_const Finset.univ_nonempty]
    exact ih (h p) s ok
  | extra z next q _ ih =>
    dsimp only
    rw [average_cons (fun coins =>
      f ((compile decode (.extra z next) s (visible s.active d) coins).run h)) q]
    have step := fun coins => extra_run decode h s coins z next
    dsimp only at step
    unfold d
    simp only [Tree.run, step, (pad_cons _ _).1, (pad_cons _ _).2]
    let g := fun y M => f ((next y).run h (evaluate M d))
    cases pick : s.pivot z with
    | none =>
      simp only [Finset.expect_const Finset.univ_nonempty]
      rw [s.forced d z ok pick g]
      exact ih _ (s.extend z) (s.extend_good ok z)
    | some ij =>
      obtain ⟨i, j⟩ := ij
      rw [s.partition d z i j g]
      dsimp only
      refine Eq.trans (Finset.sum_congr rfl fun y _ => ih y (s.insert z i j y)
        (s.insert_good z i j y ok pick)) ?_
      exact s.average d z i j ok pick (fun y =>
        𝔼 coins : Fin q → K, f ((compile decode (next y) (s.insert z i j y)
          (visible (s.extend z).active d) (pad coins)).run h))

def sampler (t : Tree Addr (Wire K m) K Out) (coins : Fin n → K) :
    OracleComp Addr Ticket Out :=
  compile decode t (Frame.empty K m) 0 (pad coins)

theorem sampler_bound {t : Tree Addr (Wire K m) K Out} {q : ℕ}
    (bounded : t.Bounded q) (coins : Fin q → K) :
    (sampler decode t coins).QueryBound q :=
  compile_bound decode bounded _ _ _

theorem distribution [Fintype K] {t : Tree Addr (Wire K m) K Out} {q : ℕ}
    (bounded : t.Bounded q) (f : Out → ℝ) :
    𝔼 M, f (t.run h (evaluate M (diagonal K decode h))) =
      𝔼 coins : Fin q → K, f ((sampler decode t coins).run h) := by
  have agree (M : Mask (Cube m) K) : (Frame.empty K m).Agrees M (diagonal K decode h) :=
    fun t => Fin.elim0 t
  have vac : visible (Frame.empty K m).active (diagonal K decode h) = 0 := by
    funext i
    simp [Frame.empty, visible]
  simpa only [Frame.mass, Frame.integral, agree, ite_true, Finset.expect_const Finset.univ_nonempty,
    one_mul, vac, sampler] using conditional decode h bounded f (Frame.empty K m) Frame.empty_good

end Sampling

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.conditional
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.sampler
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.sampler_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.distribution
