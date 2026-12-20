import W24ByteProducer

set_option autoImplicit false
set_option maxRecDepth 4096

namespace ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (expect_pos)
open Digest.ByteOracle (Cache Encoding empty store mean)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {M K R D A B Seed : Type} [Fintype D] (fs : K → R) (event : B → Prop)

private def value (p : Digest.Run K R ByteArray D B) (c : Cache D) :=
  mean fs (fun x => if event x then 1 else 0) p c

private theorem value_nonneg (p : Digest.Run K R ByteArray D B) (c : Cache D) :
    0 ≤ value fs event p c := by
  induction p generalizing c with
  | done x =>
    unfold value
    rw [mean]
    split <;> norm_num
  | challenge k _ ih => exact ih (fs k) c
  | digest x next ih =>
    unfold value
    rw [mean]
    cases h : c x with
    | none => exact Finset.expect_nonneg fun d _ => ih d _
    | some d => exact ih d _

private theorem value_pos (hash : ByteArray → D) (p : Digest.Run K R ByteArray D B)
    (c : Cache D) (agrees : ∀ x d, c x = some d → d = hash x)
    (pass : event (p.eval fs hash)) : 0 < value fs event p c := by
  induction p generalizing c with
  | done x =>
    change event x at pass
    unfold value
    rw [mean, ite_eq_left pass]
    norm_num
  | challenge k _ ih => exact ih (fs k) c agrees pass
  | digest x next ih =>
    have nextOk : ∀ y d, store c x (hash x) y = some d → d = hash y := by
      intro y d h
      by_cases e : y = x
      · subst y
        simpa [store, eq_comm] using h
      · exact agrees y d (by simpa only [store, ite_eq_right e] using h)
    have hit := ih (hash x) _ nextOk pass
    unfold value
    rw [mean]
    cases h : c x with
    | none =>
      exact expect_pos (fun d => value_nonneg fs event (next d) (store c x d)) hit
    | some d =>
      rw [agrees x d h]
      exact hit

variable [Fintype Seed] [Fintype (K → R)] {limit : ℕ}

theorem probability_pos (e : Encoding M) (a : Producer Seed K R ByteArray D A limit)
    (verify : A → Digest.Run K R M D B) (s : W24.SetupVector) (seed : Seed)
    (hash : ByteArray → D) (pass : event ((play e a verify s seed).eval fs hash)) :
    0 < probability e a verify event s := by
  let p := play e a verify s
  have ok : 0 < value fs event (p seed) empty :=
    value_pos fs event hash _ _ (by simp [empty]) pass
  have okSeed := expect_pos (fun g => value_nonneg g event (p seed) empty) ok
  exact expect_pos (fun i => Finset.expect_nonneg fun g _ =>
    value_nonneg g event (p i) empty) okSeed

theorem possible {T : Type} [Fintype T] (test : T → Prop) :
    (0 < 𝔼 t, if test t then (1 : ℝ) else 0) ↔ ∃ t, test t := by
  constructor
  · intro h
    by_contra! none
    simp only [none, ite_false, Finset.expect_const_zero, lt_self_iff_false] at h
  · rintro ⟨t, h⟩
    exact Finset.expect_pos' (fun x _ => by split <;> norm_num)
      ⟨t, Finset.mem_univ _, by rw [ite_eq_left h]; norm_num⟩

end
end ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.probability_pos
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.possible
