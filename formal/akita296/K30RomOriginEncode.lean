import K30RomGate

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Origin

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1

private theorem zero_digit (s i : ℕ) : balDigit 3 1 s 0 i = 0 := by
  induction s generalizing i with
  | zero => simp [balDigit, balDigits]
  | succ s ih =>
    have clamp : max (-balReach 3 1 s) (min (balReach 3 1 s) ((0 + (1 : ℕ) : ℤ) / (3 : ℕ))) = 0 := by
      have h := balReach_nonneg 3 1 s
      norm_num [min_eq_right h, max_eq_right (neg_nonpos.mpr h)]
    cases i with
    | zero => rw [balDigit_zero, clamp, mul_zero, sub_zero]
    | succ i => rw [balDigit_succ, clamp, ih]

private theorem packed {ℓ : ℕ} (spans : List Span) (z : Fin (2 ^ ℓ) → Fin Params.v1Modulus)
    (hz : ∀ c, 34 ≤ c.val → c.val < 1122 → z c = 0)
    (j : Fin (2 ^ 19)) (t : Fin 64)
    (lo : 1353 ≤ 64 * j.val + t.val) (hi : 64 * j.val + t.val < 45961) :
    Nega.cf Fresh.F 64
      (RqC.toRq ((spanLayoutC ℓ (2 ^ 19) 64 41 Circuit.v1LaneFirstColumn spans).encodeLaneC z j)) t = 0 := by
  rw [RqC.cf_toRq]
  simp only [LaneLayoutC.encodeLaneC, RqC.zcoeff_ofFn, spanLayoutC, spanOwner, spanFind,
    Circuit.v1LaneFirstColumn, Nat.mul_comm j.val 64,
    ite_eq_left (by omega : 64 * j.val + t.val < 41 * (97635 - 1))]
  split_ifs <;> simp only [Equiv.apply_symm_apply, toZ_zero]
  rw [hz _ (by simp; omega) (by simp; omega)]
  rw [show centre (0 : Fin Params.v1Modulus) = 0 by rfl]
  rw [zero_digit, toZ_ofInt, Int.cast_zero]

variable (a : Application) (seed : List UInt8)
local notation "L" => v1LaneLayout a.room seed a.block a.spans

private theorem read_cm (z : Fin (2 ^ a.logCols) → Fin Params.v1Modulus)
    (k : Fin 17) (u : Fin 64) :
    (((L).read z).1.running.cm k).coeff u =
      Poseidon2.zAt z (25 + 64 * k.val + u.val + 9) := by
  change (RqC.ofFn (fun v : Fin 64 =>
    (Circuit.Lin.var (25 + 64 * k.val + v.val)).eval (Circuit.circuitEnv z))).coeff u = _
  rw [RqC.coeff_ofFn, Circuit.Lin.eval_var]
  rfl

private theorem columns (z : Fin (2 ^ a.logCols) → Fin Params.v1Modulus)
    (h : ((L).read z).1.running.cm = 0)
    (c : Fin (2 ^ a.logCols)) (lo : 34 ≤ c.val) (hi : c.val < 1122) : z c = 0 := by
  let k : Fin 17 := ⟨(c.val - 34) / 64, by omega⟩
  let u : Fin 64 := ⟨(c.val - 34) % 64, by omega⟩
  have col : 25 + 64 * k.val + u.val + 9 = c.val := by unfold k u; simp; omega
  have eq := read_cm a seed z k u
  rw [h, col, Poseidon2.zAt, dite_eq_left c.isLt] at eq
  exact eq.symm.trans (RqC.coeff_ofFn (fun _ : Fin 64 => (0 : Fin Params.v1Modulus)) u)

private theorem written {ℓ : ℕ} (X : LaneIVC Params.v1Modulus 2 64 64 17 6 19 ℓ 4 3 1)
    (lay : X.Layout) (ps : X.ProverState) (ω' : Fin X.ww → Fin Params.v1Modulus)
    (honest : LaneIVC.Honest Params.nega64ChallengeSet 0 1 ps)
    (verify : X.scheme.verify X.ppElems 0 ps.run.acc ps.fresh (X.fold ps).1 =
      some (X.fold ps).2.acc)
    (next : X.valid ps.zi ω') (complete : X.FPrimeComplete lay) :
    ∃ z, (X.proveStep lay 0 1 ps ω').w = X.lay.encodeLaneC z ∧
      (lay.read z).1.running = ps.run.acc := by
  let inp : Input X.types := ⟨X.ppElems, 1, 0, ps.zi, ps.run.acc, ps.fresh, ω', (X.fold ps).1⟩
  let out : Output X.types := ⟨X.F ps.zi ω', (X.fold ps).2.acc,
    X.stateHash ⟨X.ppElems, 2, 0, X.F ps.zi ω', (X.fold ps).2.acc⟩⟩
  have prior : X.scheme.out ps.fresh = X.scheme.hash inp.prior := by
    show (fun j => ps.fresh.2 (Fin.natAdd X.dk.cs.w j)) =
      X.stateHash ⟨X.ppElems, 1, 0, ps.zi, ps.run.acc⟩
    exact honest.out
  have tr : X.scheme.Transition inp out :=
    ⟨next, rfl, rfl, Or.inr ⟨Nat.one_pos, prior, verify⟩⟩
  have read := (complete inp out tr (show 1 + 1 < Params.v1Modulus by decide)).2.2.1
  refine ⟨lay.write inp out, rfl, ?_⟩
  rw [read]

theorem encode (ω ω' : Gate.Advice a seed)
    (spans : a.block.FitsSpans a.spans) (valid : (a.lane seed).valid 0 ω)
    (next : (a.lane seed).valid (Start.ps a seed ω).zi ω')
    (j : Fin (2 ^ 19)) (t : Fin 64)
    (lo : 1353 ≤ 64 * j.val + t.val) (hi : 64 * j.val + t.val < 45961) :
    Nega.cf Fresh.F 64 (RqC.toRq ((Start.second a seed ω ω').w j)) t = 0 := by
  obtain ⟨z, hw, hr⟩ := written (a.lane seed) (L) (Start.ps a seed ω) ω'
    (Start.honest a seed ω spans valid) (Start.verify a seed ω spans valid) next
    (Circuit.laneFprime_v1_encodes a.room seed a.block a.spans a.fits spans).2.2
  rw [Start.second, hw]
  refine packed a.spans z (columns a seed _ ?_) j t lo hi
  rw [hr]
  rfl

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.encode

end ProtogaLattice.Akita.K30.Change.Rom.Origin
