import W24ReportFinite

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Raw
open NightstreamFPrime.Spec.Checkpoint (expect_pair expect_cons)
open scoped BigOperators

variable {A B X Y : Type}

def Valid (f : X → ℝ) := ∀ x, 0 ≤ f x ∧ f x ≤ 1

def lift (f : X → ℝ) (out : Option X) := out.elim 0 f

theorem Valid.lifted {f : X → ℝ} (h : Valid f) : Valid (lift f) := by
  rintro (_ | x)
  · exact ⟨le_rfl, zero_le_one⟩
  · exact h x

def Law [Fintype A] [Fintype X] (sample : A → Option X) (ε : ℝ) : Prop :=
  ∀ f : X → ℝ, Valid f → (𝔼 x, f x) ≤ (𝔼 a, lift f (sample a)) + ε

def pair (f : A → Option X) (g : B → Option Y) (raw : A × B) : Option (X × Y) :=
  (f raw.1).bind fun x => (g raw.2).map fun y => (x, y)

section Laws

variable [Fintype A] [Fintype B] [Fintype X] [Fintype Y]
  {f : A → Option X} {g : B → Option Y} {ε δ : ℝ}

theorem exactWord : Law (some : A → Option A) 0 := by
  intro h _
  rw [add_zero]
  exact le_rfl

theorem Law.map (a : Law f ε) (e : X ≃ Y) : Law (fun w => (f w).map e) ε := by
  intro h ok
  rw [← Fintype.expect_equiv e (fun x => h (e x)) h (fun _ => rfl)]
  refine (a (fun x => h (e x)) fun x => ok _).trans (add_le_add_left ?_ _)
  refine Finset.expect_le_expect fun w _ => ?_
  dsimp only
  cases f w <;> exact le_rfl

theorem Law.pre (a : Law f ε) (e : B ≃ A) : Law (fun w => f (e w)) ε := by
  intro h ok
  rw [Fintype.expect_equiv e _ (fun w => lift h (f w)) (fun _ => rfl)]
  exact a h ok

theorem Law.pair [Nonempty A] [Nonempty B] [Nonempty Y]
    (a : Law f ε) (b : Law g δ) : Law (Raw.pair f g) (ε + δ) := by
  intro h ok
  rw [expect_pair, expect_pair]
  let v := fun x : X => 𝔼 y : Y, h (x,y)
  have good : Valid v := fun x =>
    ⟨Finset.expect_nonneg fun y _ => (ok (x,y)).1,
      (Finset.expect_le_expect fun y _ => (ok (x,y)).2).trans
        (Finset.expect_const Finset.univ_nonempty _).le⟩
  refine (a v good).trans ?_
  rw [add_comm ε δ, ← add_assoc, ← Finset.expect_const (Finset.univ_nonempty (α := A)) δ,
    ← Finset.expect_add_distrib]
  refine add_le_add_left (Finset.expect_le_expect fun w _ => ?_) _
  unfold Raw.pair
  dsimp only
  cases eq : f w with
  | none =>
    have pos := b (fun _ => 0) (fun _ => ⟨le_rfl, zero_le_one⟩)
    have zero (u : B) : lift (fun _ => 0) (g u) = 0 := by cases g u <;> rfl
    simp only [zero, Finset.expect_const_zero, zero_add] at pos
    simpa [lift] using pos
  | some x =>
    refine (b (fun y => h (x, y)) (fun y => ok _)).trans (add_le_add_left ?_ _)
    refine Finset.expect_le_expect fun u _ => ?_
    cases g u <;> exact le_rfl

end Laws

def sequence (f : A → Option X) : (n : ℕ) → (Fin n → A) → Option (Fin n → X)
  | 0, _ => some Fin.elim0
  | n + 1, w =>
    (pair f (sequence f n) (w 0, Fin.tail w)).map (Fin.consEquiv fun _ => X)

theorem Law.sequence [Fintype A] [Fintype X] [Nonempty A] [Nonempty X]
    {f : A → Option X} {ε : ℝ} (h : Law f ε) (n : ℕ) :
    Law (Raw.sequence f n) (n * ε) := by
  induction n with
  | zero =>
    intro g _
    have eq : (fun w => lift g (Raw.sequence f 0 w)) = fun _ => g Fin.elim0 := rfl
    rw [eq, Finset.expect_const Finset.univ_nonempty, Nat.cast_zero, zero_mul, add_zero]
    exact (Finset.expect_le_expect (fun x _ => (congrArg g (Subsingleton.elim x Fin.elim0)).le)).trans
      (Finset.expect_const Finset.univ_nonempty _).le
  | succ n ih =>
    rw [Nat.cast_succ, add_mul, one_mul, add_comm (_ * ε)]
    exact ((h.pair ih).map (Fin.consEquiv fun _ => X)).pre (Fin.consEquiv fun _ => A).symm

theorem sequence_spec (f : A → Option X) {n : ℕ} (w : Fin n → A) (x : Fin n → X)
    (got : sequence f n w = some x) : ∀ i, f (w i) = some (x i) := by
  induction n with
  | zero => exact fun i => Fin.elim0 i
  | succ n ih =>
    rw [sequence, pair] at got
    cases head : f (w 0) with
    | none => simp [head] at got
    | some a =>
      cases rest : sequence f n (Fin.tail w) with
      | none => simp [head, rest] at got
      | some r =>
        simp [head, rest] at got
        subst x
        intro i
        cases i using Fin.cases with
        | zero => simpa [Fin.consEquiv] using head
        | succ i => simpa [Fin.consEquiv, Fin.tail] using ih _ _ rest i

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.Law.sequence
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Raw.sequence_spec

end ProtogaLattice.Akita.Fresh24.W24.Raw
