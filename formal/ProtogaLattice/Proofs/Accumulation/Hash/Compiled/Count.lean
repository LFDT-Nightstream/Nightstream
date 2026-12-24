import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Relaxed
import ProtogaLattice.Proofs.Transcript.Duplex.CompileTarget

/-!
# Counting the squeezed lists that decode to a bad draw

Paper: ePrint 2025/753, Construction 10.4 and Theorem 10.3. Decision record:
`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1. One squeeze of the compiled
transcript (`Spec.Accumulation.Hash.Compiled`) yields several draws of `stepGame`. This module
counts, for each of the four kinds of squeeze, the lists of squeezed elements of `F` whose
decoding has some draw in its bad set, where the bad set of a draw may depend on the earlier
draws of the same squeeze. Each count is a bound `β` on `#(bad h x)` in the form
`Duplex.card_squeezeEvent_le` and `spongeEscapes_le` take.

* `card_exists_mem_le`: tuples with some coordinate in a bad set that does not read that
  coordinate number at most the sum of the densities times the number of tuples.
* `density_or_le`: pairs whose first part is bad, or whose second part is bad given the first.
* `pointHits`, `pointsHits`, `headHits`, `midHits`: some draw of `drawPoint`, of `drawPoints`, of
  the head squeeze, of the mid squeeze is in its bad set. `drawPoint_avoids_of_not_hits`,
  `drawPoints_avoids_of_not_hits`: the predicates name every bad draw of the game's two loops.
  `density_pointHits_le`, `density_pointsHits_le`, `density_headHits_le`, `density_midHits_le`.
* `hitSet P`: the elements on which `P` holds, so that no statement depends on how `P` is
  decided. `listsWhere n P`: the lists of `n` elements on which `P` holds.
  `card_listsWhere_le`: for a decoding that is injective into a type of `|F|^n` elements, a set
  of density `ε` is decoded from at most `ε |F|^n` lists.
* `decodeHead_injective`, `decodeMidRaw_injective`, `decK_injective`: `coords` is a bijection, so
  each decoding is injective and densities over `K` transfer.
* `headBad`, `roundBad`, `midBad`, `rateBad`: the bad lists of each squeeze, and the bad rates of
  a challenge of one element of `K`. `card_headBad_le`, `card_roundBad_le`, `card_midBad_le`,
  `card_rateBad_le`.
* `headBound`, `roundBound`, `midBound`, and `2` for the second sum-check: the numbers `β` at
  the bad sets of `stepGame`. `card_headBad_le_headBound`, `card_firstRoundBad_le`,
  `card_midBad_le_midBound`, `card_secondRoundBad_le`.
* `treeError_le_mul`, `spongeError_le_mul`, `walkError_le_mul`, `mul_div_le_walkError`: each of
  `Duplex.treeError`, `Duplex.spongeError` and `Duplex.walkError` at `N ≤ B` queries is `N`
  times a rate at `B`, and the bad tuples of a draw of `b` blocks enter through their density.
  `Duplex.walkError` is at least `N` times its collisions' rate at `N` plus that density.

The shift queries are the only draw whose decoding is not a bijection: an element of `F` names
the position `val x mod 2^ν`, and a set of `t` positions of density `ε` is named by a set of
density at most `ε (1 + 2^ν/|F|)^t` (`IndexDraw.density_comp_le`).
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression ProtogaLattice.Compression.Lib

section Generic

/-- **A union over draws that share a squeeze.** Let the bad set of coordinate `i` of a tuple not
read coordinate `i`, and have at most an `ε i` share of `X`. The tuples with some coordinate in
its bad set number at most `(∑ i, ε i) |X|^|ι|`. -/
theorem card_exists_mem_le {ι X : Type*} [Fintype ι] [DecidableEq ι] [Fintype X] [Nonempty X]
    [DecidableEq X] (bad : ι → (ι → X) → Finset X)
    (blind : ∀ i v c, bad i (Function.update v i c) = bad i v) (ε : ι → ℝ)
    (hε : ∀ i v, (#(bad i v) : ℝ) ≤ ε i * Fintype.card X) :
    (#{v : ι → X | ∃ i, v i ∈ bad i v} : ℝ) ≤
      (∑ i, ε i) * (Fintype.card X : ℝ) ^ Fintype.card ι := by
  have hX : (0 : ℝ) < Fintype.card X := by exact_mod_cast Fintype.card_pos
  have one : ∀ i, (#{v : ι → X | v i ∈ bad i v} : ℝ) ≤
      ε i * (Fintype.card X : ℝ) ^ Fintype.card ι := by
    intro i
    have hinj : #((univ.filter fun v : ι → X => v i ∈ bad i v) ×ˢ (univ : Finset X)) ≤
        #((univ : Finset (ι → X)).sigma fun w => bad i w) := by
      refine card_le_card_of_injOn (fun p => ⟨Function.update p.1 i p.2, p.1 i⟩) ?_ ?_
      · intro p hp
        have hp' : p.1 i ∈ bad i p.1 := by simpa using hp
        simp [blind, hp']
      · rintro ⟨v, a⟩ - ⟨v', a'⟩ - h
        simp only [Sigma.mk.injEq, heq_eq_eq] at h
        have ha : a = a' := by simpa using congrFun h.1 i
        refine Prod.ext (funext fun j => ?_) ha
        by_cases hj : j = i
        · rw [hj]
          exact h.2
        · simpa [hj] using congrFun h.1 j
    rw [card_product, card_univ, card_sigma] at hinj
    have hsum : ((∑ w : ι → X, #(bad i w) : ℕ) : ℝ) ≤
        (Fintype.card X : ℝ) ^ Fintype.card ι * (ε i * Fintype.card X) := by
      push_cast
      calc ∑ w : ι → X, (#(bad i w) : ℝ) ≤ ∑ _w : ι → X, ε i * Fintype.card X :=
            sum_le_sum fun w _ => hε i w
        _ = _ := by
            rw [sum_const, card_univ, Fintype.card_fun, nsmul_eq_mul]
            push_cast
            rfl
    have hmul : (#{v : ι → X | v i ∈ bad i v} : ℝ) * Fintype.card X ≤
        ε i * (Fintype.card X : ℝ) ^ Fintype.card ι * Fintype.card X := by
      calc _ ≤ ((∑ w : ι → X, #(bad i w) : ℕ) : ℝ) := by exact_mod_cast hinj
        _ ≤ _ := hsum
        _ = _ := by ring
    exact le_of_mul_le_mul_right hmul hX
  have hsub : (univ.filter fun v : ι → X => ∃ i, v i ∈ bad i v) ⊆
      univ.biUnion fun i => univ.filter fun v : ι → X => v i ∈ bad i v := by
    intro v hv
    simpa using hv
  calc (#{v : ι → X | ∃ i, v i ∈ bad i v} : ℝ)
      ≤ ((∑ i, #{v : ι → X | v i ∈ bad i v} : ℕ) : ℝ) := by
        exact_mod_cast (card_le_card hsub).trans card_biUnion_le
    _ = ∑ i, (#{v : ι → X | v i ∈ bad i v} : ℝ) := by push_cast; rfl
    _ ≤ ∑ i, ε i * (Fintype.card X : ℝ) ^ Fintype.card ι := sum_le_sum fun i _ => one i
    _ = _ := by rw [sum_mul]

/-- The number of elements of a set is its density times the number of elements of the type. -/
theorem card_eq_density_mul {C : Type} [Fintype C] (S : Finset C) :
    (#S : ℝ) = density S * Fintype.card C := by
  unfold density
  rcases (Fintype.card C).eq_zero_or_pos with zero | positive
  · have : #S = 0 := Nat.le_zero.mp (zero ▸ card_le_univ S)
    simp [this, zero]
  · have : (0 : ℝ) < Fintype.card C := by exact_mod_cast positive
    field_simp

open Classical in
/-- The elements on which `P` holds. -/
noncomputable def hitSet {C : Type*} [Fintype C] (P : C → Prop) : Finset C :=
  univ.filter P

@[simp] theorem mem_hitSet {C : Type*} [Fintype C] {P : C → Prop} {a : C} :
    a ∈ hitSet P ↔ P a := by
  simp [hitSet]

theorem hitSet_eq_filter {C : Type*} [Fintype C] (P : C → Prop) [DecidablePred P] :
    hitSet P = univ.filter P := by
  ext a
  simp

theorem hitSet_mem {C : Type*} [Fintype C] (S : Finset C) : (hitSet fun a => a ∈ S) = S := by
  ext a
  simp

/-- Pairs whose first part is bad, or whose second part is bad given the first: the density of
the first event plus a bound on the second's for each first part. -/
theorem density_or_le {A B : Type} [Fintype A] [Fintype B] [Nonempty A] [Nonempty B]
    (P : A → Prop) (Q : A → B → Prop) {ε : ℝ} (nonneg : 0 ≤ ε)
    (hQ : ∀ a, density (hitSet fun b => Q a b) ≤ ε) :
    density (hitSet fun p : A × B => P p.1 ∨ Q p.1 p.2) ≤ density (hitSet P) + ε := by
  classical
  rw [add_comm]
  refine density_prod_le' _ (hitSet P) ε nonneg fun a ha => ?_
  refine (density_mono fun b hb => ?_).trans (hQ a)
  have hPa : ¬ P a := by simpa using ha
  have hb' : P a ∨ Q a b := by simpa using hb
  simpa using hb'.resolve_left hPa

end Generic

section Lists

variable {F : Type} [Fintype F]

/-- The lists of `n` elements on which `P` holds. -/
noncomputable def listsWhere (n : ℕ) (P : List F → Prop) : Finset (List F) :=
  (hitSet fun v : Fin n → F => P (List.ofFn v)).map ⟨List.ofFn, List.ofFn_injective⟩

theorem mem_listsWhere {n : ℕ} {P : List F → Prop} {l : List F} :
    l ∈ listsWhere n P ↔ l.length = n ∧ P l := by
  simp only [listsWhere, mem_map, mem_hitSet, Function.Embedding.coeFn_mk]
  constructor
  · rintro ⟨v, hv, rfl⟩
    exact ⟨List.length_ofFn, hv⟩
  · rintro ⟨rfl, hP⟩
    exact ⟨l.get, by rwa [List.ofFn_get], List.ofFn_get l⟩

/-- **Lists by their decoding.** Let `dec` be injective on the lists of `n` elements, into a type
of `|F|^n` elements. A set of density at most `ε` is decoded from at most `ε |F|^n` lists. -/
theorem card_listsWhere_le {Y : Type} [Fintype Y] {n : ℕ} (dec : List F → Y)
    (hinj : Function.Injective fun v : Fin n → F => dec (List.ofFn v))
    (hcard : Fintype.card Y = Fintype.card F ^ n) (P : Y → Prop) {ε : ℝ}
    (hε : density (hitSet P) ≤ ε) :
    (#(listsWhere n fun l => P (dec l)) : ℝ) ≤ ε * (Fintype.card F : ℝ) ^ n := by
  rw [listsWhere, card_map]
  refine le_trans (Nat.cast_le.mpr (card_le_card_of_injOn (t := hitSet P)
    (fun v => dec (List.ofFn v)) (fun v hv => ?_) hinj.injOn)) ?_
  · simpa using hv
  · rw [card_eq_density_mul, hcard]
    push_cast
    exact mul_le_mul_of_nonneg_right hε (by positivity)

end Lists

section Hits

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {V V' : Type*} [AddCommGroup V]
  [Module K V] [DecidableEq V] [AddCommGroup V'] [Module K V'] [DecidableEq V']
  {m lam l₁ ν t ρ n : ℕ}

/-- Some draw of `drawPoint n T` at the point `γ` is in its bad set: a coordinate of `γ` is in
`collapseSet` of the table folded by the coordinates before it. -/
def pointHits : (n : ℕ) → ((Fin n → Bool) → V) → (Fin n → K) → Prop
  | 0, _, _ => False
  | n + 1, T, γ => γ 0 ∈ collapseSet T ∨ pointHits n (foldHead (γ 0) T) (Fin.tail γ)

/-- Some draw of `drawPoints l T` at the points `τs` is in its bad set. -/
def pointsHits : (l : ℕ) → (Fin l → (Fin n → Bool) → V) → (Fin l → Fin n → K) → Prop
  | 0, _, _ => False
  | l + 1, T, τs => pointHits n (T 0) (τs 0) ∨ pointsHits l (Fin.tail T) (Fin.tail τs)

omit [DecidableEq K] in
/-- `pointHits` names every bad draw of `drawPoint`: if what follows the points with no draw in
its bad set avoids `Q`, the game does. -/
theorem drawPoint_avoids_of_not_hits {α : Type} {Q : α → Prop} :
    ∀ (n : ℕ) (T : (Fin n → Bool) → V) (next : (Fin n → K) → Game α),
      (∀ γ, ¬ pointHits n T γ → (next γ).Avoids Q) → (drawPoint n T next).Avoids Q
  | 0, _, _, h => h _ id
  | n + 1, T, _, h => fun c hc =>
      drawPoint_avoids_of_not_hits n (foldHead c T) _ fun γ hγ =>
        h (Fin.cons c γ) fun hit => hit.elim hc hγ

omit [DecidableEq K] in
/-- `pointsHits` names every bad draw of `drawPoints`. -/
theorem drawPoints_avoids_of_not_hits {α : Type} {Q : α → Prop} :
    ∀ (l : ℕ) (T : Fin l → (Fin n → Bool) → V) (next : (Fin l → Fin n → K) → Game α),
      (∀ τs, ¬ pointsHits l T τs → (next τs).Avoids Q) → (drawPoints l T next).Avoids Q
  | 0, _, _, h => h _ id
  | l + 1, T, _, h =>
      drawPoint_avoids_of_not_hits n (T 0) _ fun τ hτ =>
        drawPoints_avoids_of_not_hits l (Fin.tail T) _ fun τs hτs =>
          h (Fin.cons τ τs) fun hit => hit.elim hτ hτs

omit [DecidableEq K] in
/-- The points with a draw of `drawPoint n T` in its bad set have density at most `n / |K|`. -/
theorem density_pointHits_le (n : ℕ) (T : (Fin n → Bool) → V) :
    density (hitSet fun γ : Fin n → K => pointHits n T γ) ≤ n / Fintype.card K := by
  induction n with
  | zero =>
    have hempty : (hitSet fun γ : Fin 0 → K => pointHits 0 T γ) = ∅ :=
      eq_empty_of_forall_notMem fun γ h => mem_hitSet.mp h
    rw [hempty, density_empty]
    positivity
  | succ n ih =>
    have h := density_or_le (fun c : K => c ∈ collapseSet T)
      (fun c (γ : Fin n → K) => pointHits n (foldHead c T) γ) (ε := n / Fintype.card K)
      (by positivity) fun c => ih (foldHead c T)
    have hsame : density (hitSet fun γ : Fin (n + 1) → K => pointHits (n + 1) T γ) =
        density (hitSet fun p : K × (Fin n → K) =>
          p.1 ∈ collapseSet T ∨ pointHits n (foldHead p.1 T) p.2) :=
      density_congr (Fin.consEquiv fun _ : Fin (n + 1) => K).symm _ _ fun γ => by
        rw [mem_hitSet, mem_hitSet]
        exact Iff.rfl
    have hc := density_collapseSet_le T (K := K)
    rw [hitSet_mem] at h
    rw [hsame]
    calc _ ≤ _ := h
      _ ≤ 1 / Fintype.card K + n / Fintype.card K := by linarith
      _ = ((n + 1 : ℕ) : ℝ) / Fintype.card K := by push_cast; ring

omit [DecidableEq K] in
/-- The families of points with a draw of `drawPoints l T` in its bad set have density at most
`l n / |K|`. -/
theorem density_pointsHits_le (l : ℕ) (T : Fin l → (Fin n → Bool) → V) :
    density (hitSet fun τs : Fin l → Fin n → K => pointsHits l T τs) ≤
      ((l * n : ℕ) : ℝ) / Fintype.card K := by
  induction l with
  | zero =>
    have hempty : (hitSet fun τs : Fin 0 → Fin n → K => pointsHits 0 T τs) = ∅ :=
      eq_empty_of_forall_notMem fun τs h => mem_hitSet.mp h
    rw [hempty, density_empty]
    positivity
  | succ l ih =>
    have h := density_or_le (fun τ : Fin n → K => pointHits n (T 0) τ)
      (fun _ (τs : Fin l → Fin n → K) => pointsHits l (Fin.tail T) τs)
      (ε := ((l * n : ℕ) : ℝ) / Fintype.card K) (by positivity) fun _ => ih (Fin.tail T)
    have hsame : density (hitSet fun τs : Fin (l + 1) → Fin n → K =>
          pointsHits (l + 1) T τs) =
        density (hitSet fun p : (Fin n → K) × (Fin l → Fin n → K) =>
          pointHits n (T 0) p.1 ∨ pointsHits l (Fin.tail T) p.2) :=
      density_congr (Fin.consEquiv fun _ : Fin (l + 1) => Fin n → K).symm _ _ fun τs => by
        rw [mem_hitSet, mem_hitSet]
        exact Iff.rfl
    have hp := density_pointHits_le n (T 0) (K := K)
    rw [hsame]
    calc _ ≤ _ := h
      _ ≤ n / Fintype.card K + ((l * n : ℕ) : ℝ) / Fintype.card K := by linarith
      _ = (((l + 1) * n : ℕ) : ℝ) / Fintype.card K := by push_cast; ring

/-- Some draw of the head squeeze is in its bad set: a coordinate of a `τ_i` against the tables
`Ts`, a coordinate of `τ` against the table `T` of the `τ_i`, or `ω` against `pairBad` of the
pair `p` of the `τ_i` and `τ`. In `stepGame` the `Ts` are the fresh instances' rows, `T` is
`claimGap`, and `p` its fold by `τ`. -/
def headHits (Ts : Fin l₁ → (Fin m → Bool) → V)
    (T : (Fin l₁ → Fin m → K) → (Fin lam → Bool) → V')
    (p : (Fin l₁ → Fin m → K) → (Fin lam → K) → K × K)
    (h : (Fin l₁ → Fin m → K) × (Fin lam → K) × K) : Prop :=
  pointsHits l₁ Ts h.1 ∨ pointHits lam (T h.1) h.2.1 ∨ h.2.2 ∈ pairBad (p h.1 h.2.1)

/-- **The head squeeze's draws.** The triples `(τ_i, τ, ω)` with a draw in its bad set have
density at most `(ℓ₁ m + λ + 1) / |K|`. -/
theorem density_headHits_le (Ts : Fin l₁ → (Fin m → Bool) → V)
    (T : (Fin l₁ → Fin m → K) → (Fin lam → Bool) → V')
    (p : (Fin l₁ → Fin m → K) → (Fin lam → K) → K × K) :
    density (hitSet (headHits Ts T p)) ≤ ((l₁ * m + lam + 1 : ℕ) : ℝ) / Fintype.card K := by
  have inner : ∀ τs : Fin l₁ → Fin m → K,
      density (hitSet fun b : (Fin lam → K) × K =>
        pointHits lam (T τs) b.1 ∨ b.2 ∈ pairBad (p τs b.1)) ≤
        lam / Fintype.card K + 1 / Fintype.card K := fun τs => by
    have h := density_or_le (fun τ : Fin lam → K => pointHits lam (T τs) τ)
      (fun τ (ω : K) => ω ∈ pairBad (p τs τ)) (ε := 1 / Fintype.card K) (by positivity)
      fun τ => by
        rw [hitSet_mem]
        exact density_pairBad_le _
    have hp := density_pointHits_le lam (T τs) (K := K)
    linarith
  have h := density_or_le (fun τs : Fin l₁ → Fin m → K => pointsHits l₁ Ts τs)
    (fun τs (b : (Fin lam → K) × K) => pointHits lam (T τs) b.1 ∨ b.2 ∈ pairBad (p τs b.1))
    (ε := lam / Fintype.card K + 1 / Fintype.card K) (by positivity) inner
  have hp := density_pointsHits_le l₁ Ts (K := K)
  have hsame : hitSet (headHits Ts T p) = hitSet fun h : (Fin l₁ → Fin m → K) × (Fin lam → K) × K =>
      pointsHits l₁ Ts h.1 ∨ pointHits lam (T h.1) h.2.1 ∨ h.2.2 ∈ pairBad (p h.1 h.2.1) := rfl
  rw [hsame]
  calc _ ≤ _ := h
    _ ≤ ((l₁ * m : ℕ) : ℝ) / Fintype.card K +
        (lam / Fintype.card K + 1 / Fintype.card K) := by linarith
    _ = ((l₁ * m + lam + 1 : ℕ) : ℝ) / Fintype.card K := by push_cast; ring

/-- The shift queries that the elements `xs` name: element `j` read as the position
`val x mod 2^ν` and then as a point of the cube, as `CompiledStep.decodeMid` reads it. -/
def shiftOf {X : Type*} (val : X → ℕ) (ν : ℕ) (xs : Fin t → X) : Fin t → Fin ν → Bool :=
  fun j => (binEquiv ν).symm (IndexDraw.position val (2 ^ ν) (xs j))

/-- Some draw of the mid squeeze is in its bad set: the shift queries in `S`, or a coordinate of
`ξ` against the table `T` of the shift queries. -/
def midHits (S : Finset (Fin t → Fin ν → Bool))
    (T : (Fin t → Fin ν → Bool) → (Fin ρ → Bool) → V)
    (d : (Fin t → Fin ν → Bool) × (Fin ρ → K)) : Prop :=
  d.1 ∈ S ∨ pointHits ρ (T d.1) d.2

/-- The elements that name shift queries in a set of density at most `ε` have density at most
`ε (1 + 2^ν/|X|)^t`, for values that are distinct and below `|X|`. -/
theorem density_shiftOf_mem_le {X : Type} [Fintype X] [Nonempty X] {val : X → ℕ}
    (hval : Function.Injective val) (hlt : ∀ x, val x < Fintype.card X)
    (S : Finset (Fin t → Fin ν → Bool)) {ε : ℝ} (hS : density S ≤ ε) :
    density (hitSet fun xs : Fin t → X => shiftOf val ν xs ∈ S) ≤
      ε * (1 + (2 ^ ν : ℝ) / Fintype.card X) ^ t := by
  classical
  have h := IndexDraw.density_comp_le
    (fun x : X => (binEquiv ν).symm (IndexDraw.position val (2 ^ ν) x))
    (fun y => IndexDraw.card_comp_position_eq_le hval hlt (binEquiv ν).symm.injective y)
    ((Nat.div_mul_le_self _ _).trans (Nat.sub_le _ _)) rfl Fintype.card_pos
    (Nat.pow_pos (by norm_num)) S
  have hdens : (#S : ℝ) / ((2 ^ ν : ℕ) : ℝ) ^ t = density S := by
    unfold density
    simp
  rw [hdens] at h
  rw [hitSet_eq_filter]
  refine h.trans ?_
  push_cast
  exact mul_le_mul_of_nonneg_right hS (by positivity)

omit [DecidableEq K] in
/-- **The mid squeeze's draws.** The elements and the points `ξ` with a draw in its bad set have
density at most `ε (1 + 2^ν/|X|)^t + ρ / |K|`, where `ε` bounds the density of the shift
queries' bad set. -/
theorem density_midHits_le {X : Type} [Fintype X] [Nonempty X] {val : X → ℕ}
    (hval : Function.Injective val) (hlt : ∀ x, val x < Fintype.card X)
    (S : Finset (Fin t → Fin ν → Bool)) (T : (Fin t → Fin ν → Bool) → (Fin ρ → Bool) → V)
    {ε : ℝ} (hS : density S ≤ ε) :
    density (hitSet fun y : (Fin t → X) × (Fin ρ → K) =>
        midHits S T (shiftOf val ν y.1, y.2)) ≤
      ε * (1 + (2 ^ ν : ℝ) / Fintype.card X) ^ t + ρ / Fintype.card K := by
  have h := density_or_le (fun xs : Fin t → X => shiftOf val ν xs ∈ S)
    (fun xs (ξ : Fin ρ → K) => pointHits ρ (T (shiftOf val ν xs)) ξ)
    (ε := ρ / Fintype.card K) (by positivity)
    fun xs => density_pointHits_le ρ (T (shiftOf val ν xs))
  have hs := density_shiftOf_mem_le (ν := ν) (t := t) hval hlt S hS
  have hsame : (hitSet fun y : (Fin t → X) × (Fin ρ → K) =>
        midHits S T (shiftOf val ν y.1, y.2)) =
      hitSet fun y : (Fin t → X) × (Fin ρ → K) =>
        shiftOf val ν y.1 ∈ S ∨ pointHits ρ (T (shiftOf val ν y.1)) y.2 := rfl
  rw [hsame]
  linarith

end Hits

namespace CompiledStep

open Polynomial

variable {F K : Type} [Field F] [Field K] [Algebra F K] [Fintype F] [Fintype K] [DecidableEq K]
  {c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

omit [DecidableEq K] in
/-- `coords` is a bijection, so `K` has `|F|^δ` elements. -/
theorem card_K : Fintype.card K = Fintype.card F ^ Z.acc.width := by
  rw [Fintype.card_congr Z.coords.toEquiv, Fintype.card_fun, Fintype.card_fin]

omit [Fintype F] in
theorem getD_drop_ofFn {n : ℕ} (v : Fin n → F) (a j : ℕ) (h : a + j < n) :
    ((List.ofFn v).drop a).getD j 0 = v ⟨a + j, h⟩ := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_drop, h]

omit [Fintype F] in
theorem getD_ofFn {n : ℕ} (v : Fin n → F) (j : ℕ) (h : j < n) :
    (List.ofFn v).getD j 0 = v ⟨j, h⟩ := by
  simp [List.getD_eq_getElem?_getD, h]

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- Two vectors whose `δ` elements from `a` decode to one element of `K` agree there. -/
theorem eq_of_decK_drop {n : ℕ} {v v' : Fin n → F} {a : ℕ} (ha : a + Z.acc.width ≤ n)
    (h : Z.decK ((List.ofFn v).drop a) = Z.decK ((List.ofFn v').drop a)) (i : ℕ) (hi : i < n)
    (hlo : a ≤ i) (hhi : i < a + Z.acc.width) : v ⟨i, hi⟩ = v' ⟨i, hi⟩ := by
  unfold decK at h
  have hfun := congrFun (Z.coords.symm.injective h) ⟨i - a, by omega⟩
  have e : a + (i - a) = i := by omega
  simp only [getD_drop_ofFn _ _ _ (show a + (i - a) < n by omega), e] at hfun
  exact hfun

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The head squeeze decodes injectively**: its `(ℓ₁ m + λ + 1) δ` elements are the coordinates
of the `τ_i`, `τ` and `ω`. -/
theorem decodeHead_injective :
    Function.Injective fun v : Fin Z.headSize → F => Z.decodeHead (List.ofFn v) := by
  intro v v' h
  simp only [decodeHead, Prod.mk.injEq] at h
  obtain ⟨h₁, h₂, h₃⟩ := h
  have hk : ∀ a, a < Z.fresh.width * m + lam + 1 →
      Z.kAt (List.ofFn v) a = Z.kAt (List.ofFn v') a := by
    intro a ha
    by_cases h1 : a < Z.fresh.width * m
    · have hm : 0 < m := Nat.pos_of_ne_zero fun h0 => by simp [h0] at h1
      have hj : a / m < Z.fresh.width := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at h1)
      have hji := congrFun (congrFun h₁ ⟨a / m, hj⟩) ⟨a % m, Nat.mod_lt _ hm⟩
      simp only [Nat.div_add_mod'] at hji
      exact hji
    · by_cases h2 : a < Z.fresh.width * m + lam
      · have hi := congrFun h₂ ⟨a - Z.fresh.width * m, by omega⟩
        simp only [Nat.add_sub_cancel' (not_lt.mp h1)] at hi
        exact hi
      · obtain rfl : a = Z.fresh.width * m + lam := by omega
        exact h₃
  funext ⟨i, hi⟩
  have hi' : i < (Z.fresh.width * m + lam + 1) * Z.acc.width := hi
  have hw : 0 < Z.acc.width := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hi'
  have ha : i / Z.acc.width < Z.fresh.width * m + lam + 1 :=
    Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at hi')
  have hfit : i / Z.acc.width * Z.acc.width + Z.acc.width ≤ Z.headSize :=
    calc i / Z.acc.width * Z.acc.width + Z.acc.width = (i / Z.acc.width + 1) * Z.acc.width := by
          ring
      _ ≤ (Z.fresh.width * m + lam + 1) * Z.acc.width := Nat.mul_le_mul_right _ ha
  exact Z.eq_of_decK_drop hfit (hk _ ha) i hi (Nat.div_mul_le_self i _)
    (Nat.lt_div_mul_add hw)

omit [DecidableEq K] in
theorem card_head :
    Fintype.card ((Fin Z.fresh.width → Fin m → K) × (Fin lam → K) × K) =
      Fintype.card F ^ Z.headSize := by
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, Z.card_K, headSize]
  ring

/-- The mid squeeze before the positions are read: the `t` elements that name the shift queries,
and `ξ`. -/
def decodeMidRaw (l : List F) : (Fin t → F) × (Fin ρ → K) :=
  (fun j => l.getD j 0, fun i => Z.decK (l.drop (t + i * Z.acc.width)))

omit [Fintype F] [Fintype K] [DecidableEq K] in
theorem decodeMid_eq (l : List F) :
    Z.decodeMid l = (shiftOf Z.val ν (Z.decodeMidRaw l).1, (Z.decodeMidRaw l).2) :=
  rfl

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **The mid squeeze decodes injectively** before the positions are read. -/
theorem decodeMidRaw_injective :
    Function.Injective fun v : Fin Z.midSize → F => Z.decodeMidRaw (List.ofFn v) := by
  intro v v' h
  simp only [decodeMidRaw, Prod.mk.injEq] at h
  obtain ⟨h₁, h₂⟩ := h
  funext ⟨i, hi⟩
  have hi' : i < t + ρ * Z.acc.width := hi
  by_cases hit : i < t
  · have hj := congrFun h₁ ⟨i, hit⟩
    simp only [getD_ofFn _ _ hi] at hj
    exact hj
  · have hw : 0 < Z.acc.width := Nat.pos_of_ne_zero fun h0 => by
      simp only [h0, Nat.mul_zero, Nat.add_zero] at hi'
      exact hit hi'
    have ha : (i - t) / Z.acc.width < ρ :=
      Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)
    have hfit : t + (i - t) / Z.acc.width * Z.acc.width + Z.acc.width ≤ Z.midSize :=
      calc t + (i - t) / Z.acc.width * Z.acc.width + Z.acc.width =
            t + ((i - t) / Z.acc.width + 1) * Z.acc.width := by ring
        _ ≤ t + ρ * Z.acc.width := Nat.add_le_add_left (Nat.mul_le_mul_right _ ha) _
    have hlo := Nat.div_mul_le_self (i - t) Z.acc.width
    have hhi := Nat.lt_div_mul_add (a := i - t) hw
    exact Z.eq_of_decK_drop hfit (congrFun h₂ ⟨(i - t) / Z.acc.width, ha⟩) i hi (by omega)
      (by omega)

omit [DecidableEq K] in
theorem card_mid :
    Fintype.card ((Fin t → F) × (Fin ρ → K)) = Fintype.card F ^ Z.midSize := by
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, Z.card_K, midSize]
  ring

omit [Fintype F] [Fintype K] [DecidableEq K] in
/-- **A challenge of one element of `K` decodes injectively** from its `δ` coordinates. -/
theorem decK_injective :
    Function.Injective fun v : Fin Z.acc.width → F => Z.decK (List.ofFn v) := by
  intro v v' h
  funext ⟨i, hi⟩
  exact Z.eq_of_decK_drop (a := 0) (by omega) (by simpa using h) i hi (Nat.zero_le _) (by omega)

/-! ## The bad lists of each squeeze -/

variable {V V' : Type*} [AddCommGroup V] [Module K V] [DecidableEq V] [AddCommGroup V']
  [Module K V'] [DecidableEq V']

/-- The lists of `headSize` elements that the head squeeze decodes to `τ_i`, `τ` and `ω` with
some draw in its bad set. -/
noncomputable def headBad (Ts : Fin Z.fresh.width → (Fin m → Bool) → V)
    (T : (Fin Z.fresh.width → Fin m → K) → (Fin lam → Bool) → V')
    (p : (Fin Z.fresh.width → Fin m → K) → (Fin lam → K) → K × K) : Finset (List F) :=
  listsWhere Z.headSize fun l => headHits Ts T p (Z.decodeHead l)

/-- The lists of `δ` elements that decode to a challenge in `B`. -/
noncomputable def roundBad (B : Finset K) : Finset (List F) :=
  listsWhere Z.acc.width fun l => Z.decK l ∈ B

/-- The rates of `r` elements whose first `δ` decode to a challenge in `B`. -/
noncomputable def rateBad (r : ℕ) (B : Finset K) : Finset (Fin r → F) :=
  hitSet fun w => Z.decK (List.ofFn w) ∈ B

/-- The lists of `midSize` elements that the mid squeeze decodes to shift queries in `S`, or to a
`ξ` with a coordinate in its bad set against the table `T` of the shift queries. -/
noncomputable def midBad (S : Finset (Fin t → Fin ν → Bool))
    (T : (Fin t → Fin ν → Bool) → (Fin ρ → Bool) → V) : Finset (List F) :=
  listsWhere Z.midSize fun l => midHits S T (Z.decodeMid l)

/-- **The head squeeze.** At most a `(ℓ₁ m + λ + 1) / |K|` share of the lists of `headSize`
elements decode to a draw in its bad set. -/
theorem card_headBad_le (Ts : Fin Z.fresh.width → (Fin m → Bool) → V)
    (T : (Fin Z.fresh.width → Fin m → K) → (Fin lam → Bool) → V')
    (p : (Fin Z.fresh.width → Fin m → K) → (Fin lam → K) → K × K) :
    (#(Z.headBad Ts T p) : ℝ) ≤
      ((Z.fresh.width * m + lam + 1 : ℕ) : ℝ) / Fintype.card K *
        (Fintype.card F : ℝ) ^ Z.headSize :=
  card_listsWhere_le Z.decodeHead Z.decodeHead_injective Z.card_head _
    (density_headHits_le Ts T p)

/-- The number `β` of the head squeeze: `(ℓ₁ m + λ + 1) |F|^(headSize − δ)`. -/
def headBound : ℕ :=
  (Z.fresh.width * m + lam + 1) * Fintype.card F ^ (Z.headSize - Z.acc.width)

/-- **The head squeeze, as a number of lists.** -/
theorem card_headBad_le_headBound (Ts : Fin Z.fresh.width → (Fin m → Bool) → V)
    (T : (Fin Z.fresh.width → Fin m → K) → (Fin lam → Bool) → V')
    (p : (Fin Z.fresh.width → Fin m → K) → (Fin lam → K) → K × K) :
    #(Z.headBad Ts T p) ≤ Z.headBound := by
  have h := Z.card_headBad_le Ts T p
  have hle : Z.acc.width ≤ Z.headSize := Nat.le_mul_of_pos_left _ (Nat.succ_pos _)
  have hq : (0 : ℝ) < Fintype.card F := by exact_mod_cast Fintype.card_pos
  have hsplit : (Fintype.card F : ℝ) ^ Z.headSize =
      (Fintype.card F : ℝ) ^ (Z.headSize - Z.acc.width) * (Fintype.card F : ℝ) ^ Z.acc.width := by
    rw [← pow_add, Nat.sub_add_cancel hle]
  rw [Z.card_K, hsplit] at h
  have hpow : (0 : ℝ) < (Fintype.card F : ℝ) ^ Z.acc.width := pow_pos hq _
  have heq : ((Z.fresh.width * m + lam + 1 : ℕ) : ℝ) / ((Fintype.card F ^ Z.acc.width : ℕ) : ℝ) *
      ((Fintype.card F : ℝ) ^ (Z.headSize - Z.acc.width) * (Fintype.card F : ℝ) ^ Z.acc.width) =
      ((Z.headBound : ℕ) : ℝ) := by
    unfold headBound
    push_cast
    field_simp
  rw [heq] at h
  exact_mod_cast h

omit [DecidableEq K] in
/-- **A challenge of one element.** The lists of `δ` elements that decode to a challenge in `B`
number at most `#B`. -/
theorem card_roundBad_le (B : Finset K) : #(Z.roundBad B) ≤ #B := by
  have h := card_listsWhere_le (ε := density B) Z.decK Z.decK_injective Z.card_K (fun x => x ∈ B)
    (by rw [hitSet_mem])
  have hB := card_eq_density_mul B
  rw [Z.card_K, Nat.cast_pow] at hB
  rw [← hB] at h
  exact_mod_cast h

omit [Fintype K] [DecidableEq K] in
/-- **A challenge of one element, as rates.** The rates of `r ≥ δ` elements whose first `δ`
decode to a challenge in `B` number at most `#B · |F|^(r − δ)`, the form `spongeEscapes_le`
takes. -/
theorem card_rateBad_le {r : ℕ} (hr : Z.acc.width ≤ r) (B : Finset K) :
    #(Z.rateBad r B) ≤ #B * Fintype.card F ^ (r - Z.acc.width) := by
  classical
  have hcard : #(B ×ˢ (univ : Finset (Fin (r - Z.acc.width) → F))) =
      #B * Fintype.card F ^ (r - Z.acc.width) := by
    rw [card_product, card_univ, Fintype.card_fun, Fintype.card_fin]
  rw [← hcard]
  refine card_le_card_of_injOn
    (fun w => (Z.decK (List.ofFn w), fun j : Fin (r - Z.acc.width) =>
      w ⟨Z.acc.width + j, by omega⟩))
    (fun w hw => mem_coe.mpr (mem_product.mpr
      ⟨(mem_hitSet (P := fun w : Fin r → F => Z.decK (List.ofFn w) ∈ B)).mp (mem_coe.mp hw),
        mem_univ _⟩))
    (fun w _ w' _ h => ?_)
  simp only [Prod.mk.injEq] at h
  funext ⟨i, hi⟩
  by_cases hiw : i < Z.acc.width
  · exact Z.eq_of_decK_drop (a := 0) (by omega) (by simpa using h.1) i hi (Nat.zero_le _)
      (by omega)
  · have hj := congrFun h.2 ⟨i - Z.acc.width, by omega⟩
    have e : Z.acc.width + (i - Z.acc.width) = i := by omega
    simp only [e] at hj
    exact hj

omit [DecidableEq K] in
/-- **The mid squeeze.** For values that are distinct and below `|F|`, and shift queries' bad
set of density at most `ε`, at most an `ε (1 + 2^ν/|F|)^t + ρ / |K|` share of the lists of
`midSize` elements decode to a draw in its bad set. -/
theorem card_midBad_le (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F)
    (S : Finset (Fin t → Fin ν → Bool)) (T : (Fin t → Fin ν → Bool) → (Fin ρ → Bool) → V)
    {ε : ℝ} (hS : density S ≤ ε) :
    (#(Z.midBad S T) : ℝ) ≤
      (ε * (1 + (2 ^ ν : ℝ) / Fintype.card F) ^ t + ρ / Fintype.card K) *
        (Fintype.card F : ℝ) ^ Z.midSize :=
  card_listsWhere_le Z.decodeMidRaw Z.decodeMidRaw_injective Z.card_mid
    (fun y => midHits S T (shiftOf Z.val ν y.1, y.2)) (density_midHits_le hval hlt S T hS)

/-! ## The numbers at the bad sets of `stepGame` -/

/-- The number `β` of a round of the first sum-check: `⌊(D/|K| + 2^(λ−1) err) |K|⌋` for round
degree `D` and pair error `err`. -/
noncomputable def roundBound (err : ℚ) : ℕ :=
  ⌊(Z.step.roundDegree / (Fintype.card K : ℝ) + 2 ^ (lam - 1) * (err : ℝ)) * Fintype.card K⌋₊

/-- The number `β` of the mid squeeze: the shift queries' density `((2^ν − e − 1)/2^ν)^t` times
the bias `(1 + 2^ν/|F|)^t`, plus `ρ / |K|`, as a share of the lists of `midSize` elements. -/
noncomputable def midBound : ℕ :=
  ⌊((((2 ^ ν - Z.step.radius - 1 : ℕ) : ℝ) / (2 ^ ν : ℕ)) ^ t *
      (1 + (2 ^ ν : ℝ) / Fintype.card F) ^ t + ρ / Fintype.card K) *
    (Fintype.card F : ℝ) ^ Z.midSize⌋₊

/-- **A round of the first sum-check.** The lists that decode to `γ_j` in `firstBad` at a level
with `j + 1 ≤ λ` rounds left number at most `roundBound err`. -/
theorem card_firstRoundBad_le (hdeg : Z.step.system.degree ≤ Z.step.degree) {err : ℚ}
    (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K))
      Z.step.radius err)
    {j : ℕ} (hj : j + 1 ≤ lam) (L : Level K m κ ν (j + 1))
    (msg : Fin (Z.step.roundDegree + 1) → K) :
    #(Z.roundBad (firstBad Z.step L msg)) ≤ Z.roundBound err := by
  refine (Z.card_roundBad_le _).trans (Nat.le_floor ?_)
  rw [card_eq_density_mul]
  refine mul_le_mul_of_nonneg_right ((density_firstBad_le Z.step hdeg hmca L msg).trans ?_)
    (Nat.cast_nonneg _)
  have herr' : (0 : ℝ) ≤ err := by exact_mod_cast herr
  have hpow : (2 : ℝ) ^ j ≤ 2 ^ (lam - 1) := pow_le_pow_right₀ (by norm_num) (by omega)
  have := mul_le_mul_of_nonneg_right hpow herr'
  linarith

/-- **A round of the second sum-check.** The lists that decode to `α_j` among the zeros of a
polynomial of degree at most `2` number at most `2`. -/
theorem card_secondRoundBad_le {p : K[X]} (hp : p.natDegree ≤ 2) :
    #(Z.roundBad (zeros p)) ≤ 2 :=
  (Z.card_roundBad_le _).trans (zeros_card_le_of_natDegree_le hp)

/-- **The mid squeeze at `shiftBad`.** The lists that decode to shift queries in `shiftBad` at
the step's radius, or to a `ξ` with a coordinate in its bad set, number at most `midBound`. -/
theorem card_midBad_le_midBound (hval : Function.Injective Z.val)
    (hlt : ∀ x, Z.val x < Fintype.card F) (u g : (Fin ν → Bool) → K)
    (T : (Fin t → Fin ν → Bool) → (Fin ρ → Bool) → V) :
    #(Z.midBad (shiftBad Z.step.radius t u g) T) ≤ Z.midBound :=
  Nat.le_floor (Z.card_midBad_le hval hlt _ T (density_shiftBad_le _ _ _ _))

end CompiledStep

/-! ## The error terms as a rate per query -/

/-- `Duplex.treeError` at `N ≤ B` queries is at most `N` times its rate at `B`. -/
theorem treeError_le_mul (ρ a m Cc D : ℕ) {N B : ℕ} (hN : N ≤ B) :
    Duplex.treeError ρ a m Cc D N ≤
      N * (((B + ρ : ℕ) : ℚ) / (Cc - 1 : ℕ) +
        (((a + 1) * B + 2 * (a + m) : ℕ) : ℚ) / (D : ℕ)) := by
  rw [Duplex.treeError, mul_add (N : ℚ), ← mul_div_assoc, ← mul_div_assoc, ← Nat.cast_mul,
    ← Nat.cast_mul]
  refine add_le_add (div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _))
    (div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _))
  · have h : N ^ 2 + ρ * N ≤ N * (B + ρ) := by nlinarith
    exact_mod_cast h
  · have h : (a + 1) * (N * (N - 1)) + 2 * (a + m) * N ≤ N * ((a + 1) * B + 2 * (a + m)) := by
      have h1 : N - 1 ≤ B := by omega
      nlinarith [Nat.mul_le_mul_left ((a + 1) * N) h1]
    exact_mod_cast h

/-- `Duplex.spongeError` at `N ≤ B` queries is at most `N` times its rate at `B`. -/
theorem spongeError_le_mul (ρ β Rr Cc : ℕ) {N B : ℕ} (hN : N ≤ B) :
    Duplex.spongeError ρ β Rr Cc N ≤
      N * (((B + ρ : ℕ) : ℚ) / (Cc - 1 : ℕ) + ((β * Cc : ℕ) : ℚ) / (Rr * (Cc - 1) : ℕ)) := by
  rw [Duplex.spongeError, mul_add (N : ℚ), ← mul_div_assoc, ← mul_div_assoc, ← Nat.cast_mul,
    ← Nat.cast_mul]
  refine add_le_add (div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)) (le_of_eq ?_)
  · have h : N ^ 2 + ρ * N ≤ N * (B + ρ) := by nlinarith
    exact_mod_cast h
  · push_cast
    ring

/-- `Duplex.walkError` at `N ≤ B` queries, for a draw of `b` blocks whose bad tuples of rates have
density at most `δ`, is at most `N` times the collisions' rate at `B` plus
`δ / (1 − b (B + b)/(Rr · Cc))`. No power of `b` remains to evaluate. -/
theorem walkError_le_mul (Rr Cc b βb : ℕ) {N B : ℕ} (hN : N ≤ B) (hR : 0 < Rr) (hC : 0 < Cc)
    {δ : ℚ} (hδ : (βb : ℚ) ≤ δ * (Rr : ℚ) ^ b) (hroom : b * (B + b) < Rr * Cc) :
    Duplex.walkError Rr Cc N b βb ≤
      N * (((b * ((2 * (B + b) + 1) * Rr) : ℕ) : ℚ) / (Rr * Cc - B - b + 1 : ℕ) +
        δ / (1 - ((b * (B + b) : ℕ) : ℚ) / (Rr * Cc : ℕ))) := by
  have hRq : (0 : ℚ) < Rr := by exact_mod_cast hR
  have hCq : (0 : ℚ) < Cc := by exact_mod_cast hC
  have hM : (0 : ℚ) < (Rr * Cc : ℕ) := by exact_mod_cast Nat.mul_pos hR hC
  have hδ0 : 0 ≤ δ := by
    by_contra h
    have : δ * (Rr : ℚ) ^ b < 0 := mul_neg_of_neg_of_pos (not_le.mp h) (pow_pos hRq b)
    linarith [(Nat.cast_nonneg βb : (0 : ℚ) ≤ βb)]
  have hDB : (0 : ℚ) < (Rr * Cc - B - b + 1 : ℕ) := by exact_mod_cast Nat.succ_pos _
  have hD : (0 : ℚ) < (Rr * Cc - N - b + 1 : ℕ) := by exact_mod_cast Nat.succ_pos _
  have hx : ((b * (B + b) : ℕ) : ℚ) / (Rr * Cc : ℕ) < 1 := by
    rw [div_lt_one hM]
    exact_mod_cast hroom
  rw [Duplex.walkError, MultiBlock.walkRate]
  refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) (Nat.cast_nonneg _)
  · refine div_le_div₀ (Nat.cast_nonneg _) ?_ hDB ?_
    · have h : b * ((2 * (N + b) + 1) * Rr) ≤ b * ((2 * (B + b) + 1) * Rr) := by gcongr
      exact_mod_cast h
    · have h : Rr * Cc - B - b + 1 ≤ Rr * Cc - N - b + 1 := by omega
      exact_mod_cast h
  · have hratio : 1 - ((b * (B + b) : ℕ) : ℚ) / (Rr * Cc : ℕ) ≤
        (((Rr * Cc - N - b + 1 : ℕ) : ℚ) / (Rr * Cc : ℕ)) ^ b := by
      rcases Nat.eq_zero_or_pos b with rfl | hb
      · simp
      · have hy : ((B + b : ℕ) : ℚ) / (Rr * Cc : ℕ) ≤ 1 := by
          rw [div_le_one hM]
          have h : B + b ≤ Rr * Cc := by nlinarith
          exact_mod_cast h
        have hbern := one_add_mul_le_pow (a := -(((B + b : ℕ) : ℚ) / (Rr * Cc : ℕ)))
          (by linarith) b
        have hbase : 1 + -(((B + b : ℕ) : ℚ) / (Rr * Cc : ℕ)) ≤
            ((Rr * Cc - N - b + 1 : ℕ) : ℚ) / (Rr * Cc : ℕ) := by
          rw [le_div_iff₀ hM, add_mul, one_mul, neg_mul, div_mul_cancel₀ _ hM.ne']
          have h : Rr * Cc ≤ (Rr * Cc - N - b + 1) + (B + b) := by omega
          have h' : ((Rr * Cc : ℕ) : ℚ) ≤ ((Rr * Cc - N - b + 1 : ℕ) : ℚ) + ((B + b : ℕ) : ℚ) := by
            exact_mod_cast h
          linarith
        have hpow := pow_le_pow_left₀ (by linarith) hbase b
        refine le_trans ?_ (hbern.trans hpow)
        push_cast
        apply le_of_eq
        ring
    have hpos : 0 < 1 - ((b * (B + b) : ℕ) : ℚ) / (Rr * Cc : ℕ) := by linarith
    calc ((βb * Cc ^ b : ℕ) : ℚ) / ((Rr * Cc - N - b + 1) ^ b : ℕ)
        ≤ δ * (Rr : ℚ) ^ b * (Cc : ℚ) ^ b / ((Rr * Cc - N - b + 1 : ℕ) : ℚ) ^ b := by
          push_cast
          exact div_le_div_of_nonneg_right
            (mul_le_mul_of_nonneg_right hδ (pow_nonneg hCq.le b)) (pow_nonneg (by positivity) b)
      _ = δ / (((Rr * Cc - N - b + 1 : ℕ) : ℚ) / (Rr * Cc : ℕ)) ^ b := by
          rw [div_pow, Nat.cast_mul Rr Cc, mul_pow]
          field_simp
      _ ≤ δ / (1 - ((b * (B + b) : ℕ) : ℚ) / (Rr * Cc : ℕ)) :=
          div_le_div_of_nonneg_left hδ0 hpos hratio

/-- `Duplex.walkError` is at least `N` times its collisions' rate at `N` plus the density of the
bad tuples of rates. -/
theorem mul_div_le_walkError (Rr Cc N b βb : ℕ) (hb : 0 < b) (hR : 0 < Rr) (hC : 0 < Cc) :
    (N : ℚ) * (((b * ((2 * (N + b) + 1) * Rr) : ℕ) : ℚ) / (Rr * Cc - N - b + 1 : ℕ) +
        (βb : ℚ) / (Rr : ℚ) ^ b) ≤ Duplex.walkError Rr Cc N b βb := by
  have hRq : (0 : ℚ) < Rr := by exact_mod_cast hR
  have hCq : (0 : ℚ) < Cc := by exact_mod_cast hC
  have hD : (0 : ℚ) < (Rr * Cc - N - b + 1 : ℕ) := by exact_mod_cast Nat.succ_pos _
  have hDM : ((Rr * Cc - N - b + 1 : ℕ) : ℚ) ≤ (Rr : ℚ) * Cc := by
    have h : Rr * Cc - N - b + 1 ≤ Rr * Cc := by
      have := Nat.mul_pos hR hC
      omega
    exact_mod_cast h
  rw [Duplex.walkError, MultiBlock.walkRate]
  refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
  refine add_le_add le_rfl ?_
  rw [Nat.cast_mul βb, Nat.cast_pow, Nat.cast_pow,
    div_le_div_iff₀ (pow_pos hRq b) (pow_pos hD b)]
  calc (βb : ℚ) * ((Rr * Cc - N - b + 1 : ℕ) : ℚ) ^ b ≤ βb * ((Rr : ℚ) * Cc) ^ b := by
        gcongr
    _ = βb * (Cc : ℚ) ^ b * (Rr : ℚ) ^ b := by ring

end ProtogaLattice.Protocols.HashAccumulation
