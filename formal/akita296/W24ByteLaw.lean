import W24ByteOracle

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

open NightstreamFPrime.Spec.Checkpoint (expect_cons)
open NightstreamFPrime.Spec.RandomOracle (expect_update)
open scoped BigOperators

noncomputable section

variable {M K R D A : Type} (e : Encoding M)

private theorem outside {x : ByteArray} (miss : e.read x = none)
    (c : Cache D) (d : D) (h : M → D) :
    overlay e (store c x d) h = overlay e c h := by
  funext m
  have ne : e.pack m ≠ x := by
    rintro rfl
    rw [e.left] at miss
    contradiction
  simp only [overlay, store, ite_eq_right ne]

private theorem inside [DecidableEq M] {x : ByteArray} {m : M} (seen : e.read x = some m)
    (c : Cache D) (d : D) (h : M → D) :
    overlay e c (Function.update h m d) =
      overlay e (store c x ((c x).getD d)) h := by
  funext j
  by_cases eq : j = m
  · subst j
    simp [overlay, store, e.sound x m seen]
  · have ne : e.pack j ≠ x := by
      rintro rfl
      rw [e.left] at seen
      exact eq (Option.some.inj seen)
    simp only [overlay, store, ite_eq_right ne, Function.update_of_ne eq]

section
variable [Nonempty D]

private theorem tape_head {n : ℕ} (d : D) (t : Fin n → D) :
    tape (Fin.cons d t) 0 = d := by
  simp [tape]

private theorem tape_tail {n : ℕ} (d : D) (t : Fin n → D) :
    (fun i => tape (Fin.cons d t) (i + 1)) = tape t := by
  funext i
  by_cases lt : i < n
  · simp only [tape, dite_eq_left (Nat.succ_lt_succ lt), dite_eq_left lt]
    rfl
  · simp [tape, lt]

variable [Fintype D]

private theorem mean_digest (fs : K → R) (score : A → ℝ) (x : ByteArray)
    (next : D → Run K R ByteArray D A) (c : Cache D) :
    mean fs score (.digest x next) c =
      𝔼 d : D, mean fs score (next ((c x).getD d)) (store c x ((c x).getD d)) := by
  cases hd : c x <;> simp [mean, hd, Finset.expect_const]

end

theorem simulation [Fintype M] [DecidableEq M] [Fintype D] [Nonempty D]
    (p : Run K R ByteArray D A) (fs : K → R)
    (score : A → ℝ) (c : Cache D) {n : ℕ} (h : covered e p n) :
    mean fs score p c = 𝔼 t : Fin n → D, 𝔼 hash : M → D,
      score ((supply e p c (tape t)).eval fs (overlay e c hash)) := by
  induction p generalizing c n with
  | done => simp [mean, supply, Run.eval, Finset.expect_const]
  | challenge k next ih =>
    simp only [mean, supply, Run.eval]
    exact ih (fs k) c (h (fs k))
  | digest x next ih =>
    rw [mean_digest]
    cases seen : e.read x with
    | some m =>
      simp only [covered, seen] at h
      simp only [supply, seen, Run.eval]
      simp_rw [fun d => ih d (store c x d) (h d)]
      rw [Finset.expect_comm (s := Finset.univ (α := D))]
      refine Finset.expect_congr rfl fun t _ => ?_
      rw [expect_update m, Finset.expect_comm (s := Finset.univ (α := M → D))]
      refine Finset.expect_congr rfl fun d _ => Finset.expect_congr rfl fun hash _ => ?_
      have value : overlay e c (Function.update hash m d) m = (c x).getD d := by
        simp only [overlay, e.sound x m seen, Function.update_self]
      rw [value, inside e seen]
    | none =>
      simp only [covered, seen] at h
      cases n with
      | zero => exact (Nat.lt_irrefl _ h.1).elim
      | succ n =>
        rw [expect_cons]
        refine Finset.expect_congr rfl fun d _ => ?_
        rw [ih (n := n) _ _ (h.2 ((c x).getD d))]
        simp only [supply, seen, tape_head, tape_tail, outside e seen]

end
end NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.simulation
