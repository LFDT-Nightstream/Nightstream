import tests.Whiteout.Application

/-! # Quadratic response equations and three-response extraction -/

namespace Whiteout.Sigma

variable {R V T : Type} [CommRing R] [AddCommGroup V] [Module R V]
  [AddCommGroup T] [Module R T]

/-- Whiteout, Protocol 4.2. -/
structure Relation (R V T : Type) [CommRing R] [AddCommGroup V] [Module R V]
    [AddCommGroup T] [Module R T] where
  matrix : V →ₗ[R] T
  target : T
  blind : V →ₗ[R] R
  form : (R × V) →ₗ[R] (R × V) →ₗ[R] R
  zeroConstant : R → Prop

structure First (R T : Type) where
  image : T
  e0 : R
  e1 : R
  e2 : R

variable (p : Relation R V T)

def Valid (s : V) : Prop :=
  p.matrix s = p.target ∧ p.zeroConstant (p.form (1,s) (1,s))

def commit (s y : V) : First R T :=
  ⟨p.matrix y, p.blind y + p.form (0,y) (0,y),
    p.blind s + p.form (1,s) (0,y) + p.form (0,y) (1,s), p.form (1,s) (1,s)⟩

def evaluate (a : First R T) (c : R) := a.e0 + c * a.e1 + c^2 * a.e2

def Equations (a : First R T) (c : R) (z : V) : Prop :=
  p.matrix z = a.image + c • p.target ∧
  p.form (c,z) (c,z) + p.blind z = evaluate a c ∧ p.zeroConstant a.e2

theorem expand (s y : V) (c : R) :
    p.form (c,y + c • s) (c,y + c • s) + p.blind (y + c • s) = evaluate (commit p s y) c := by
  have h : (c,y + c • s) = (0,y) + c • ((1 : R), s) := by ext <;> simp
  rw [h]
  simp only [map_add, LinearMap.add_apply, map_smul, LinearMap.smul_apply, smul_eq_mul,
    evaluate, commit]
  ring

theorem complete {s : V} (h : Valid p s) (y : V) (c : R) :
    Equations p (commit p s y) c (y + c • s) :=
  ⟨by simp only [commit, map_add, map_smul, h.1], expand p s y c, h.2⟩

theorem sampler_step (s z : V) (c jump : R) :
    z + jump • s - (c + jump) • s = z - c • s := by
  rw [add_smul]
  abel

theorem sampler_path (s : V) (jumps : List R) (c : R) (z : V) :
    let last := jumps.foldl (fun state j => (state.1 + j, state.2 + j • s)) (c,z)
    last.2 = (z - c • s) + last.1 • s := by
  induction jumps generalizing c z with
  | nil => simp
  | cons j js ih =>
    rw [List.foldl_cons]
    simpa only [sampler_step] using ih (c+j) (z+j • s)

omit [AddCommGroup T] [Module R T] in
theorem leading {a b : First R T} {c d e : R}
    (cd : IsUnit (c-d)) (ce : IsUnit (c-e)) (de : IsUnit (d-e))
    (hc : evaluate a c = evaluate b c) (hd : evaluate a d = evaluate b d)
    (he : evaluate a e = evaluate b e) : a.e2 = b.e2 := by
  have pair (x y : R) (xy : IsUnit (x-y)) (hx : evaluate a x = evaluate b x)
      (hy : evaluate a y = evaluate b y) :
      a.e1 + (x+y)*a.e2 = b.e1 + (x+y)*b.e2 := by
    apply xy.mul_left_cancel
    unfold evaluate at hx hy
    linear_combination hx - hy
  have h := pair c d cd hc hd
  have k := pair c e ce hc he
  apply de.mul_left_cancel
  linear_combination h - k

/-- Whiteout, Lemma 5.3. The size is the chosen lift bound, with H on response length
and G on multiplication by challenge differences. -/
structure Bounds (R V : Type) [CommRing R] [AddCommGroup V] [Module R V] where
  size : V → ℝ
  H : ℝ
  G : ℝ
  pos : 0 ≤ G
  add : ∀ x y, size (x + y) ≤ size x + size y
  difference : ∀ x y, size (x - y) ≤ size x + size y
  admissible : R → Prop
  operator : ∀ c d, admissible c → admissible d → ∀ x, size ((c-d) • x) ≤ G * size x

variable (b : Bounds R V)

def Accepted (a : First R T) (c : R) (z : V) :=
  Equations p a c z ∧ b.admissible c ∧ b.size z ≤ b.H

def Binding : Prop :=
  ∀ x, p.matrix x = 0 → b.size x ≤ 4 * b.G * b.H → x = 0

theorem small {c d : R} {x y : V} (hc : b.admissible c) (hd : b.admissible d)
    (hx : b.size x ≤ b.H) (hy : b.size y ≤ b.H) :
    b.size ((c-d) • (x-y)) ≤ b.G * (b.H + b.H) :=
  (b.operator c d hc hd _).trans (mul_le_mul_of_nonneg_left
    ((b.difference x y).trans (add_le_add hx hy)) b.pos)

theorem extract {c d e : R} {x y z : V} {a : First R T}
    (hc : Accepted p b a c x) (hd : Accepted p b a d y) (he : Accepted p b a e z)
    (cd : IsUnit (c-d)) (ce : IsUnit (c-e)) (de : IsUnit (d-e))
    (binding : Binding p b) :
    ∃ s, Valid p s ∧ p.form (1,s) (1,s) = a.e2 ∧ (c-d) • s = x-y ∧
      b.size ((c-d) • s) ≤ 2 * b.H := by
  obtain ⟨inv, hi⟩ := cd.exists_left_inv
  let s := inv • (x-y)
  have diff : (c-d) • s = x-y := by
    rw [show s = inv • (x-y) from rfl, smul_smul, mul_comm, hi, one_smul]
  have linear : p.matrix s = p.target := by
    apply cd.smul_left_cancel.mp
    rw [← map_smul, diff, map_sub, hc.1.1, hd.1.1, sub_smul]
    abel
  let mask := x - c • s
  have first : x = mask + c • s := (sub_add_cancel _ _).symm
  have second : y = mask + d • s := by
    dsimp only [mask]
    rw [show x - c • s + d • s = x - (c-d) • s by rw [sub_smul]; abel, diff]
    abel
  let delta := (c-d) • (z-x) + (c-e) • (x-y)
  have kernel : p.matrix delta = 0 := by
    simp only [delta, map_add, map_smul, map_sub, he.1.1, hc.1.1, hd.1.1, add_sub_add_left_eq_sub,
      ← sub_smul, smul_smul, ← add_smul]
    rw [show (c-d)*(e-c)+(c-e)*(c-d) = 0 by ring, zero_smul]
  have tight : b.size delta ≤ 4 * b.G * b.H := by
    refine (b.add _ _).trans ((add_le_add (small b hc.2.1 hd.2.1 he.2.2 hc.2.2)
      (small b hc.2.1 he.2.1 hc.2.2 hd.2.2)).trans ?_)
    exact le_of_eq (by ring)
  have third : z = mask + e • s := by
    apply cd.smul_left_cancel.mp
    apply sub_eq_zero.mp
    have ident : (c-d) • z - (c-d) • (mask + e • s) = delta := by
      dsimp only [delta, mask]
      rw [← diff, smul_comm (c-e) (c-d), ← smul_add, sub_smul c e, ← smul_sub]
      congr 1
      abel
    rw [ident, binding _ kernel tight]
  have quad : p.form (1,s) (1,s) = a.e2 := by
    apply leading (a := commit p s mask) cd ce de
    · rw [← expand, ← first]; exact hc.1.2.1
    · rw [← expand, ← second]; exact hd.1.2.1
    · rw [← expand, ← third]; exact he.1.2.1
  exact ⟨s, ⟨linear, quad.symm ▸ hc.1.2.2⟩, quad, diff, by
    rw [diff, two_mul]
    exact (b.difference x y).trans (add_le_add hc.2.2 hd.2.2)⟩

end Whiteout.Sigma
