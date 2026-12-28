import tests.Whiteout.CreateRegistration

/-! # Accounting for errors across adaptive rounds -/

namespace Whiteout.Interactive

open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game ProtogaLattice.Exec.Circuit ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "E" => Fq2 ProtogaLattice.Params.v1Modulus 2

noncomputable section

def error (n : ℕ) : ℝ := (n : ℝ) / Fintype.card E

theorem error_add (m n : ℕ) : error (m + n) = error m + error n := by
  rw [error, Nat.cast_add, add_div]
  rfl

theorem error_nonneg (n : ℕ) : 0 ≤ error n := by unfold error; positivity

structure Budget {α : Type} (g : Game α) (n : ℕ) : Prop where
  cost : g.CostLe (error n)
  node : g.DensityLe (error 23)

variable {α β M : Type} {n m : ℕ}

theorem Budget.pure (a : α) : Budget (.pure a) 0 :=
  ⟨error_nonneg _, trivial⟩

theorem Budget.recv [Nonempty M] {next : M → Game α} (h : ∀ x, Budget (next x) n) :
    Budget (.recv M next) n := ⟨fun x => (h x).cost, fun x => (h x).node⟩

theorem Budget.draw {C : Type} [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game α}
    (bound : density bad ≤ error m) (size : m ≤ 23) (h : ∀ x, Budget (next x) n) :
    Budget (.draw C bad next) (m + n) := by
  constructor
  · refine ⟨error n, ?_, fun x => (h x).cost⟩
    rw [error_add]
    exact add_le_add_left bound _
  · refine ⟨bound.trans ?_, fun x => (h x).node⟩
    exact div_le_div_of_nonneg_right (by exact_mod_cast size) (by positivity)

theorem Budget.bind {g : Game α} {f : α → Game β} (h : Budget g m)
    (k : ∀ x, Budget (f x) n) : Budget (Game.bind g f) (m + n) := by
  constructor
  · rw [error_add]
    exact costLe_bind h.cost fun x => (k x).cost
  · exact densityLe_bind h.node (Ends.of_forall (P := fun _ => True) (fun _ => trivial) g)
      fun x _ => (k x).node

def paired {A B : Type} [Fintype A] [Fintype B] [DecidableEq A] [DecidableEq B]
    (a : Finset A) (b : A → Finset B) : Finset (A × B) :=
  Finset.univ.filter fun p => p.1 ∈ a ∨ p.2 ∈ b p.1

theorem paired_density {A B : Type} [Fintype A] [Fintype B] [Nonempty A] [Nonempty B]
    [DecidableEq A] [DecidableEq B] {a : Finset A} {b : A → Finset B}
    (ha : density a ≤ error m) (hb : ∀ x, density (b x) ≤ error n) :
    density (paired a b) ≤ error (m + n) := by
  rw [error_add, add_comm]
  refine (density_prod_le' _ a (error n) (error_nonneg n) ?_).trans (add_le_add_right ha _)
  intro x hx
  simpa [paired, hx] using hb x

theorem outside_pair {A B : Type} [Fintype A] [Fintype B] [DecidableEq A] [DecidableEq B]
    {a : Finset A} {b : A → Finset B} {p : A × B} (h : p ∉ paired a b) :
    p.1 ∉ a ∧ p.2 ∉ b p.1 := by
  simpa [paired] using h

structure Trace (M : Type) (n : ℕ) where
  messages : Fin n → M
  point : Fin n → E

def Trace.cons (x : M) (r : E) (t : Trace M n) : Trace M (n+1) :=
  ⟨Fin.cons x t.messages, Fin.cons r t.point⟩

abbrev Messages (M : Type) (n : ℕ) := Fin n → M → E → Round E

def play [Nonempty M] (truth : List E → E[X]) (n : ℕ) :
    Messages M n → List E → E → Game (Trace M n) :=
  Nat.rec (motive := fun k => Messages M k → List E → E → Game (Trace M k))
    (fun _ _ _ => .pure ⟨Fin.elim0, Fin.elim0⟩)
    (fun _ next make pt c => .recv M fun x =>
      let poly := (make 0 x 0).message c
      .draw E (zeros (poly - truth pt)) fun r =>
        Game.bind (next (fun i => make i.succ) (pt ++ [r]) (poly.eval r)) fun tail =>
          .pure (tail.cons x r)) n

theorem play_budget [Nonempty M] {d : ℕ} (small : d ≤ 23)
    (truth : List E → E[X]) (n : ℕ) (make : Messages M n) (pt : List E) (c : E)
    (correct : ∀ i x, (make i x 0).Valid d)
    (degree : ∀ p : List E, p.length < pt.length + n → (truth p).natDegree ≤ d) :
    Budget (play truth n make pt c) (n * d) := by
  induction n generalizing pt c with
  | zero => rw [zero_mul]; exact Budget.pure _
  | succ n ih =>
    rw [Nat.succ_mul, Nat.add_comm (n * d) d]
    refine Budget.recv fun x => Budget.draw ?_ small fun r => ?_
    · exact density_zeros_le ((natDegree_sub_le _ _).trans
        (max_le (correct 0 x c).1 (degree pt (by omega))))
    · rw [← Nat.add_zero (n * d)]
      refine Budget.bind (ih (fun i => make i.succ) (pt ++ [r]) _
        (fun i => correct i.succ) ?_) fun _ => Budget.pure _
      intro p hp
      apply degree
      simp only [List.length_append, List.length_singleton] at hp
      omega

theorem play_avoids [Nonempty M] (truth : List E → E[X]) (n : ℕ) (make : Messages M n)
    (pt : List E) (c : E)
    (early : ∀ i x r, (make i x r).message = (make i x 0).message)
    (draw : ∀ i x r, (make i x r).challenge = r) :
    (play truth n make pt c).Avoids fun t =>
      Outside truth (List.ofFn fun i => make i (t.messages i) (t.point i)) pt c := by
  induction n generalizing pt c with
  | zero => simp only [play, Nat.rec_zero, Avoids, List.ofFn_zero, Outside]
  | succ n ih =>
    intro x r out
    change (Game.bind (play truth n (fun i => make i.succ) (pt ++ [r])
      (((make 0 x 0).message c).eval r)) _).Avoids _
    rw [avoids_bind]
    refine (ih (fun i => make i.succ) (pt ++ [r]) _ (fun i => early i.succ)
      (fun i => draw i.succ)).mono ?_
    intro t h
    simp only [Avoids, Trace.cons, List.ofFn_succ, Fin.cons_zero, Fin.cons_succ, Outside,
      draw, early 0 x r]
    exact ⟨out, h⟩

end
end Whiteout.Interactive
