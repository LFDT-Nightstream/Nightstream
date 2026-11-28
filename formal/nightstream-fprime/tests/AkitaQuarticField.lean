import Mathlib.Tactic.Ring
import NightstreamFPrime.Spec.FieldExtension

namespace AkitaQuarticField

open NightstreamFPrime.Spec
open Folding.PiCCS.PaperJoint.ConcreteCarrier

private structure Coefficients where
  c0 : F
  c1 : F
  c2 : F
  c3 : F
  deriving DecidableEq

-- Jolt schedules::ext4_mul_coeffs in the basis of Akita section 3.1.
private def mul (a b : Coefficients) : Coefficients :=
  let t := a.c1 * b.c1 + a.c2 * b.c2 + a.c3 * b.c3
  ⟨a.c0 * b.c0 + t + t,
   a.c0 * b.c1 + a.c1 * b.c0 + a.c1 * b.c2 + a.c2 * b.c1 + a.c2 * b.c3 + a.c3 * b.c2,
   a.c0 * b.c2 + a.c2 * b.c0 + a.c1 * b.c1 + a.c1 * b.c3 + a.c3 * b.c1 - a.c3 * b.c3,
   a.c0 * b.c3 + a.c3 * b.c0 + a.c1 * b.c2 + a.c2 * b.c1 - a.c2 * b.c3 - a.c3 * b.c2⟩

private def embed (a : K) : Coefficients := ⟨a.c0, 0, a.c1, 0⟩

example : Function.Injective embed := by
  intro a b eq
  cases a; cases b
  simpa [embed] using eq

example (a b : K) : mul (embed a) (embed b) = embed (K.mul a b) := by
  simp [embed, K.mul, mul, Coefficients.mk.injEq]
  let x : ZMod fieldModulus := a.c0
  let y : ZMod fieldModulus := a.c1
  let z : ZMod fieldModulus := b.c0
  let w : ZMod fieldModulus := b.c1
  change x*z+y*w+y*w = x*z+2*y*w
  ring

private def e1 : Coefficients := ⟨0, 1, 0, 0⟩

example : mul e1 e1 = embed ⟨2, 1⟩ := by decide

-- In the pinned basis e₁² = 2 + e₂ and the quadratic norm of 2 + e₂ is 2.
example (x : K) : K.mul x x ≠ ⟨2, 1⟩ := by
  intro h
  have hn : quadraticNorm (K.mul x x) = quadraticNorm x * quadraticNorm x := by
    let a : ZMod fieldModulus := x.c0
    let b : ZMod fieldModulus := x.c1
    change (a*a+2*b*b)*(a*a+2*b*b)-2*(a*b+b*a)*(a*b+b*a) = (a*a-2*b*b)*(a*a-2*b*b)
    ring
  rw [h] at hn
  have h2 : (2 : F) = quadraticNorm x * quadraticNorm x := by
    exact (by decide : (2 : F) = quadraticNorm ⟨2, 1⟩).trans hn
  have hbad := FieldExtension.twoProjectiveNonresidue (quadraticNorm x) 1 (by rw [← h2]; simp)
  exact (by decide : (1 : F) ≠ 0) hbad.2

end AkitaQuarticField
