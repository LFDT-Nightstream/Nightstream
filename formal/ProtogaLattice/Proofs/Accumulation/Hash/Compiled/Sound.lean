import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Bridge
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Parse
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Target

/-!
# Knowledge soundness of the compiled step over one permutation

Paper: ePrint 2025/753, Definition 10.2 and Theorem 10.3, whose proof cites three works that do
not state it; Chiesa and Orrù, ePrint 2025/536, Theorem 6.2, for the shape of the bound.
Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The probability bound. A failure with no escape of `compiledEsc` visits one of three squeeze
events (`fails_visits`). The escapes are counted by `card_compiledEscapes_le` and each squeeze
event by `Duplex.card_squeezeEvent_le` at the number of bad lists `card_stageBad_le` gives, so
the failures are at most their union.

* `permEscapeSum_mono`, `permEscapeSum_add`, `permEscapeSum_fiber_le`, `quad_div_le_mul`: the
  escape sum is monotone and additive in its counts, and a digest event's sum in closed form.
* `Duplex.walkError_bounds_of_pos`: `Duplex.walkError_bounds` with no bound on the queries, for a
  draw of at least one block.
* `le_squeezeBlocks_mul`, `squeezeBlocks_pos`: a squeeze fits its blocks, and takes one if it
  has an element.
* `roots`, `soundError`: the five capacities, and the error: the escape sum of
  `compiledEscBound` at five roots plus `squeezeError` at `stageBound` for the head's size, a
  round's and the mid's.
* `card_visits_stageBad_le`, `card_fails_le`: the two counts as shares of the permutations.
* `compiled_sound`: `SoundWithin` at `soundError` of the adversary's queries plus
  `verifyCalls r`, for every number of queries.
* `compiledEscSum_le`, `escRate`, `compiledEscSum_le_mul`, `squeezeRate`,
  `squeezeError_le_mul`, `soundRate`, `soundError_le_mul`: at `N ≤ B` queries `soundError` is
  at most `N · soundRate` at `B`, with no power of a number of blocks to evaluate.

The three squeeze sizes may coincide. The union then counts an event more than once, and
`stageBound` at the shared size is the largest of the bounds that apply.
-/

namespace ProtogaLattice.RoK

open Finset Equiv

theorem permEscapeSum_mono {g g' : ℕ → ℕ} (h : ∀ k, g k ≤ g' k) (M k Q : ℕ) :
    permEscapeSum g M k Q ≤ permEscapeSum g' M k Q :=
  sum_le_sum fun j _ =>
    div_le_div_of_nonneg_right (by exact_mod_cast h (k + j)) (Nat.cast_nonneg _)

theorem permEscapeSum_add (g₁ g₂ : ℕ → ℕ) (M k Q : ℕ) :
    permEscapeSum (fun j => g₁ j + g₂ j) M k Q =
      permEscapeSum g₁ M k Q + permEscapeSum g₂ M k Q := by
  simp only [permEscapeSum]
  rw [← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  push_cast
  ring

/-- The escape sum of a digest event in closed form: with `N ≤ |R|`, `2 ≤ |C|` and
`φ D = |R||C|`, the sum of `(α k + β) φ / (|R||C| − k)` over `k < N` is at most
`(α N (N − 1) + 2 β N)/D`. -/
theorem permEscapeSum_fiber_le {Rr Cc φ D : ℕ} (α β : ℕ) {N : ℕ} (hφ : φ * D = Rr * Cc)
    (hN : N ≤ Rr) (hC : 2 ≤ Cc) (hD : 0 < D) :
    permEscapeSum (fun k => (α * k + β) * φ) (Rr * Cc) 0 N ≤
      ((α * (N * (N - 1)) + 2 * β * N : ℕ) : ℚ) / D := by
  have hD' : (0 : ℚ) < D := by exact_mod_cast hD
  have hterm : ∀ k ∈ range N, (((α * k + β) * φ : ℕ) : ℚ) / (Rr * Cc - 0 - k : ℕ) ≤
      ((2 * (α * k + β) : ℕ) : ℚ) / D := by
    intro k hk
    have hk : k < N := mem_range.mp hk
    have hRC : 2 * Rr ≤ Rr * Cc := by
      rw [Nat.mul_comm 2]
      exact Nat.mul_le_mul_left Rr hC
    have hden : 0 < Rr * Cc - 0 - k := by omega
    rw [div_le_div_iff₀ (by exact_mod_cast hden) hD']
    have hnat : (α * k + β) * φ * D ≤ 2 * (α * k + β) * (Rr * Cc - 0 - k) := by
      rw [Nat.mul_assoc, hφ, Nat.mul_assoc 2, Nat.mul_left_comm 2]
      exact Nat.mul_le_mul_left _ (by omega)
    exact_mod_cast hnat
  calc permEscapeSum (fun k => (α * k + β) * φ) (Rr * Cc) 0 N
      = ∑ k ∈ range N, (((α * k + β) * φ : ℕ) : ℚ) / (Rr * Cc - 0 - k : ℕ) := by
        simp only [permEscapeSum, zero_add]
    _ ≤ ∑ k ∈ range N, ((2 * (α * k + β) : ℕ) : ℚ) / D := sum_le_sum hterm
    _ = _ := by rw [← Finset.sum_div, ← Nat.cast_sum, HashTree.sum_range_two_mul_affine]

/-- `(α N (N − 1) + 2 β N)/D` at `N ≤ B` is at most `N (α B + 2 β)/D`. -/
theorem quad_div_le_mul (α β D : ℕ) {N B : ℕ} (hN : N ≤ B) :
    ((α * (N * (N - 1)) + 2 * β * N : ℕ) : ℚ) / D ≤ N * (((α * B + 2 * β : ℕ) : ℚ) / D) := by
  rw [← mul_div_assoc]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
  have h : α * (N * (N - 1)) + 2 * β * N ≤ N * (α * B + 2 * β) := by
    have h₁ : α * (N * (N - 1)) ≤ α * (N * B) :=
      Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (by omega))
    calc α * (N * (N - 1)) + 2 * β * N ≤ α * (N * B) + 2 * β * N := Nat.add_le_add_right h₁ _
      _ = N * (α * B + 2 * β) := by ring
  exact_mod_cast h

namespace Duplex

variable {F : Type*} [AddCommGroup F] [DecidableEq F] [Fintype F] {r c : ℕ}

open Classical in
/-- `walkError_bounds` for a draw of at least one block, at any number of queries: past the room
that `card_squeezeEvent_le` asks, `walkError` is at least `1` or the computation makes no
query. -/
theorem walkError_bounds_of_pos {α : Type*} (m n β : ℕ) (hm : 0 < m) (hn : n ≤ m * r)
    (bad : List (Block F r c × Block F r c) → Block F r c → Finset (List F))
    (hβ : ∀ h x, #(bad h x) ≤ β)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Perm (Block F r c) |
        PermutationVisits.visits (squeezeEvent n bad) A [] σ ()} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      walkError (Fintype.card (Fin r → F)) (Fintype.card (Fin c → F)) Q m
        (β * Fintype.card F ^ (m * r - n)) := by
  by_cases hroom : Q + m ≤ Fintype.card (Block F r c)
  · exact walkError_bounds m n β hn bad hβ hA hroom
  have hfact : (0 : ℚ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  rcases Nat.eq_zero_or_pos Q with rfl | hQ
  · have hempty : #{σ : Perm (Block F r c) |
        PermutationVisits.visits (squeezeEvent n bad) A [] σ ()} = 0 := by
      rw [card_eq_zero, filter_eq_empty_iff]
      intro σ _
      cases hA
      exact id
    rw [hempty]
    simp [walkError]
  · have hle : (#{σ : Perm (Block F r c) |
        PermutationVisits.visits (squeezeEvent n bad) A [] σ ()} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤ 1 := by
      rw [div_le_one hfact]
      exact_mod_cast (card_le_univ _).trans_eq Fintype.card_perm
    refine hle.trans ?_
    have hz : Fintype.card (Fin r → F) * Fintype.card (Fin c → F) - Q - m = 0 := by
      have hb : Fintype.card (Block F r c) =
          Fintype.card (Fin r → F) * Fintype.card (Fin c → F) := Fintype.card_prod _ _
      omega
    have hR : 0 < Fintype.card (Fin r → F) := Fintype.card_pos
    rw [walkError, MultiBlock.walkRate, hz]
    simp only [zero_add, Nat.cast_one, div_one, one_pow]
    have hone : 1 ≤ Q * (m * ((2 * (Q + m) + 1) * Fintype.card (Fin r → F)) +
        β * Fintype.card F ^ (m * r - n) * Fintype.card (Fin c → F) ^ m) :=
      Nat.one_le_iff_ne_zero.mpr (by positivity)
    exact_mod_cast hone

end Duplex

end ProtogaLattice.RoK

namespace ProtogaLattice.Protocols.HashAccumulation

theorem le_squeezeBlocks_mul {r : ℕ} (hr : 0 < r) (n : ℕ) : n ≤ squeezeBlocks r n * r := by
  have h := Nat.div_add_mod (n + r - 1) r
  have hlt := Nat.mod_lt (n + r - 1) hr
  rw [squeezeBlocks, Nat.mul_comm]
  omega

theorem squeezeBlocks_pos {r n : ℕ} (hr : 0 < r) (hn : 0 < n) : 0 < squeezeBlocks r n :=
  Nat.div_pos (by omega) hr

open ProtogaLattice.RoK in
/-- The rate per query of `squeezeError` at `B` queries, for a squeeze of `n` elements whose bad
lists have density at most `δ`: the collisions of its `squeezeBlocks r n` blocks, and
`δ / (1 − b (B + b)/q^(r + c))`. -/
def squeezeRate (q r c n : ℕ) (δ : ℚ) (B : ℕ) : ℚ :=
  ((squeezeBlocks r n * ((2 * (B + squeezeBlocks r n) + 1) * q ^ r) : ℕ) : ℚ) /
      (q ^ r * q ^ c - B - squeezeBlocks r n + 1 : ℕ) +
    δ / (1 - ((squeezeBlocks r n * (B + squeezeBlocks r n) : ℕ) : ℚ) / (q ^ r * q ^ c : ℕ))

/-- **`squeezeError` is linear in the queries.** At `N ≤ B` queries, for at most `δ q^n` bad
lists, `squeezeError` is at most `N · squeezeRate` at `B`. -/
theorem squeezeError_le_mul (q r c n β : ℕ) {N B : ℕ} (hN : N ≤ B) (hq : 0 < q) (hr : 0 < r)
    {δ : ℚ} (hδ : (β : ℚ) ≤ δ * (q : ℚ) ^ n)
    (hroom : squeezeBlocks r n * (B + squeezeBlocks r n) < q ^ r * q ^ c) :
    squeezeError q r c n β N ≤ N * squeezeRate q r c n δ B := by
  have hq' : (0 : ℚ) < q := by exact_mod_cast hq
  refine walkError_le_mul (q ^ r) (q ^ c) (squeezeBlocks r n) _ hN (Nat.pow_pos hq)
    (Nat.pow_pos hq) ?_ hroom
  push_cast
  calc (β : ℚ) * (q : ℚ) ^ (squeezeBlocks r n * r - n)
      ≤ δ * (q : ℚ) ^ n * (q : ℚ) ^ (squeezeBlocks r n * r - n) :=
        mul_le_mul_of_nonneg_right hδ (pow_nonneg hq'.le _)
    _ = δ * ((q : ℚ) ^ r) ^ squeezeBlocks r n := by
        rw [mul_assoc, ← pow_add, Nat.add_sub_cancel' (le_squeezeBlocks_mul hr n), ← pow_mul,
          Nat.mul_comm]

namespace CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec ProtogaLattice.Compression

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [Fintype K] [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- The transcript's capacity and each tree's two. -/
def roots : Finset (Fin c → F) :=
  {Z.tag, Z.fresh.leafRoot, Z.fresh.nodeRoot, Z.acc.leafRoot, Z.acc.nodeRoot}

omit [Fintype F] [Fintype K] [DecidableEq K] in
theorem card_roots_le : #Z.roots ≤ 5 :=
  card_le_five

omit [DecidableEq F] [Fintype K] [DecidableEq K] in
theorem compiledEscBound_mono (r : ℕ) {n n' : ℕ} (h : n ≤ n') (k : ℕ) :
    Z.compiledEscBound r n k ≤ Z.compiledEscBound r n' k := by
  unfold compiledEscBound
  gcongr

/-- **The error of the compiled step at `N` queries**, at rate `r` and pair error `err`: the
escapes of `compiledEsc` under at most five capacities (`card_compiledEscapes_le`), and one
`squeezeError` for each of the three squeeze sizes at the number of bad lists `stageBound`
(`card_stageBad_le`). -/
noncomputable def soundError (r : ℕ) (err : ℚ) (N : ℕ) : ℚ :=
  permEscapeSum (Z.compiledEscBound r 5) (Fintype.card F ^ r * Fintype.card F ^ c) 0 N +
    squeezeError (Fintype.card F) r c Z.headSize (Z.stageBound err Z.headSize) N +
    squeezeError (Fintype.card F) r c Z.acc.width (Z.stageBound err Z.acc.width) N +
    squeezeError (Fintype.card F) r c Z.midSize (Z.stageBound err Z.midSize) N

omit [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- **The escapes of the compiled step in closed form.** With `N` at most the rates, at least
two capacities and digests within the rate, the escape sum of `compiledEscBound` at `n` roots is
at most the capacity collisions `(N² + n N)/(|F|^c − 1)` plus, for each tree, the digest events
`(α N (N − 1) + 2 β N)/|F|^digest`. -/
theorem compiledEscSum_le (n : ℕ) {N : ℕ} (hN : N ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) (hfr : Z.fresh.digest ≤ r) (har : Z.acc.digest ≤ r) :
    permEscapeSum (Z.compiledEscBound r n) (Fintype.card F ^ r * Fintype.card F ^ c) 0 N ≤
      ((N ^ 2 + n * N : ℕ) : ℚ) / (Fintype.card F ^ c - 1 : ℕ) +
        (((Z.fresh.arity + 2) * (N * (N - 1)) + 2 * (Z.fresh.arity + 1) * N : ℕ) : ℚ) /
          (Fintype.card F ^ Z.fresh.digest : ℕ) +
        (((Z.acc.arity + l₂ + 2) * (N * (N - 1)) + 2 * (Z.acc.arity + l₂ + 1) * N : ℕ) : ℚ) /
          (Fintype.card F ^ Z.acc.digest : ℕ) := by
  have hq : 0 < Fintype.card F := Fintype.card_pos
  have hsplit : Z.compiledEscBound r n = fun k =>
      (2 * k + 1 + n) * Fintype.card F ^ r +
        ((Z.fresh.arity + 2) * k + (Z.fresh.arity + 1)) *
          (Fintype.card F ^ (r - Z.fresh.digest) * Fintype.card F ^ c) +
        ((Z.acc.arity + l₂ + 2) * k + (Z.acc.arity + l₂ + 1)) *
          (Fintype.card F ^ (r - Z.acc.digest) * Fintype.card F ^ c) := by
    funext k
    simp only [compiledEscBound, Fintype.card_fun, Fintype.card_fin]
    ring
  rw [hsplit, permEscapeSum_add, permEscapeSum_add]
  have hcap := permEscapeSum_digest_le (Rr := Fintype.card F ^ r) (Cc := Fintype.card F ^ c)
    (φ := Fintype.card F ^ r * Fintype.card F ^ c) (D := 1) n 0 0 (Nat.mul_one _) hN hC
    Nat.one_pos
  have hf := permEscapeSum_fiber_le (Z.fresh.arity + 2) (Z.fresh.arity + 1)
    (SpongeTree.digest_fiber_mul (F := F) (c := c) hfr) hN hC (Nat.pow_pos hq)
  have ha := permEscapeSum_fiber_le (Z.acc.arity + l₂ + 2) (Z.acc.arity + l₂ + 1)
    (SpongeTree.digest_fiber_mul (F := F) (c := c) har) hN hC (Nat.pow_pos hq)
  simp only [Nat.zero_mul, Nat.mul_zero, Nat.cast_zero, zero_div, add_zero] at hcap
  exact add_le_add (add_le_add hcap hf) ha

/-- The rate per query of the escapes of the compiled step at `B` queries and `n` roots. -/
def escRate (n B : ℕ) : ℚ :=
  ((B + n : ℕ) : ℚ) / (Fintype.card F ^ c - 1 : ℕ) +
    (((Z.fresh.arity + 2) * B + 2 * (Z.fresh.arity + 1) : ℕ) : ℚ) /
      (Fintype.card F ^ Z.fresh.digest : ℕ) +
    (((Z.acc.arity + l₂ + 2) * B + 2 * (Z.acc.arity + l₂ + 1) : ℕ) : ℚ) /
      (Fintype.card F ^ Z.acc.digest : ℕ)

omit [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- **The escapes of the compiled step are linear in the queries**: at `N ≤ B` queries, at most
`N · escRate` at `B`. -/
theorem compiledEscSum_le_mul (n : ℕ) {N B : ℕ} (hN : N ≤ B) (hB : B ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) (hfr : Z.fresh.digest ≤ r) (har : Z.acc.digest ≤ r) :
    permEscapeSum (Z.compiledEscBound r n) (Fintype.card F ^ r * Fintype.card F ^ c) 0 N ≤
      N * Z.escRate n B := by
  refine (Z.compiledEscSum_le n (hN.trans hB) hC hfr har).trans ?_
  have hcap : ((N ^ 2 + n * N : ℕ) : ℚ) / (Fintype.card F ^ c - 1 : ℕ) ≤
      N * (((B + n : ℕ) : ℚ) / (Fintype.card F ^ c - 1 : ℕ)) := by
    rw [← mul_div_assoc]
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
    have h : N ^ 2 + n * N ≤ N * (B + n) := by
      calc N ^ 2 + n * N = N * (N + n) := by ring
        _ ≤ N * (B + n) := Nat.mul_le_mul_left _ (by omega)
    exact_mod_cast h
  have hf := quad_div_le_mul (Z.fresh.arity + 2) (Z.fresh.arity + 1)
    (Fintype.card F ^ Z.fresh.digest) hN
  have ha := quad_div_le_mul (Z.acc.arity + l₂ + 2) (Z.acc.arity + l₂ + 1)
    (Fintype.card F ^ Z.acc.digest) hN
  refine (add_le_add (add_le_add hcap hf) ha).trans (le_of_eq ?_)
  rw [escRate]
  ring

/-- **The rate per query of `soundError` at `B` queries**, for bad lists of densities at most
`δh`, `δr` and `δm` in the head squeeze, a round's and the mid squeeze. -/
noncomputable def soundRate (r : ℕ) (δh δr δm : ℚ) (B : ℕ) : ℚ :=
  Z.escRate 5 B + squeezeRate (Fintype.card F) r c Z.headSize δh B +
    squeezeRate (Fintype.card F) r c Z.acc.width δr B +
    squeezeRate (Fintype.card F) r c Z.midSize δm B

omit [DecidableEq F] [DecidableEq K] in
/-- **The error of the compiled step is linear in the queries.** At `N ≤ B` queries, with `B`
at most the rates, at least two capacities, digests within the rate, the three numbers
`stageBound` at densities at most `δh`, `δr`, `δm`, and room for each squeeze's blocks,
`soundError` is at most `N · soundRate` at `B`. No power of a number of blocks remains to
evaluate. -/
theorem soundError_le_mul {err : ℚ} {N B : ℕ} (hN : N ≤ B) (hB : B ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) (hr : 0 < r) (hfr : Z.fresh.digest ≤ r)
    (har : Z.acc.digest ≤ r) {δh δr δm : ℚ}
    (hδh : (Z.stageBound err Z.headSize : ℚ) ≤ δh * (Fintype.card F : ℚ) ^ Z.headSize)
    (hδr : (Z.stageBound err Z.acc.width : ℚ) ≤ δr * (Fintype.card F : ℚ) ^ Z.acc.width)
    (hδm : (Z.stageBound err Z.midSize : ℚ) ≤ δm * (Fintype.card F : ℚ) ^ Z.midSize)
    (hhead : squeezeBlocks r Z.headSize * (B + squeezeBlocks r Z.headSize) <
      Fintype.card F ^ r * Fintype.card F ^ c)
    (hround : squeezeBlocks r Z.acc.width * (B + squeezeBlocks r Z.acc.width) <
      Fintype.card F ^ r * Fintype.card F ^ c)
    (hmid : squeezeBlocks r Z.midSize * (B + squeezeBlocks r Z.midSize) <
      Fintype.card F ^ r * Fintype.card F ^ c) :
    Z.soundError r err N ≤ N * Z.soundRate r δh δr δm B := by
  have hq : 0 < Fintype.card F := Fintype.card_pos
  rw [soundError, soundRate, mul_add, mul_add, mul_add]
  exact add_le_add (add_le_add (add_le_add (Z.compiledEscSum_le_mul 5 hN hB hC hfr har)
    (squeezeError_le_mul _ r c _ _ hN hq hr hδh hhead))
    (squeezeError_le_mul _ r c _ _ hN hq hr hδr hround))
    (squeezeError_le_mul _ r c _ _ hN hq hr hδm hmid)

section Sound

variable {Z} {d : ℕ} {C₀ : Code.LinearCode F k (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)} {err : ℚ}

open Classical in
/-- A squeeze of `n ≥ 1` elements in `stageBad` is visited on at most a `squeezeError` share of
the permutations, at `stageBound err n` bad lists. -/
theorem card_visits_stageBad_le (hr : 0 < r) (hmid : 0 < Z.midSize)
    (hdeg : Z.step.system.degree ≤ Z.step.degree) (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K))
      Z.step.radius err)
    (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F)
    (roots : Finset (Fin c → F)) {n : ℕ} (hn : 0 < n) {α : Type*}
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Perm (Block F r c) |
        PermutationVisits.visits (Duplex.squeezeEvent n (Z.stageBad roots n)) A [] σ ()} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      squeezeError (Fintype.card F) r c n (Z.stageBound err n) Q := by
  have h := Duplex.walkError_bounds_of_pos (squeezeBlocks r n) n (Z.stageBound err n)
    (squeezeBlocks_pos hr hn) (le_squeezeBlocks_mul hr n) (Z.stageBad roots n)
    (card_stageBad_le hr hmid hdeg herr hmca hval hlt n) hA
  simpa [squeezeError] using h

open Classical in
/-- **The failures of the compiled step, counted.** The share of the permutations on which the
compiled step fails against an adversary of at most `Q` queries is at most `soundError` at
`Q + verifyCalls r`, the queries of `game`. -/
theorem card_fails_le (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdist : HasDist (Set.range Z.step.code.encode) d) (he : 2 * Z.step.radius < d)
    (hec : IsErasureCorrector (Set.range Z.step.code.encode) d ec)
    (hdeg : Z.step.system.degree ≤ Z.step.degree) (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K))
      Z.step.radius err)
    (hr : 0 < r) (hmid : 0 < Z.midSize)
    (hfd : 0 < Z.fresh.digest) (hfr : Z.fresh.digest ≤ r)
    (hfa : Z.fresh.arity * Z.fresh.digest ≤ r)
    (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r)
    (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c)
      (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof)} {Q : ℕ}
    (hA : A.QueryBound Q) :
    (#{σ : Perm (Block F r c) | Z.Fails C₀ ec A σ} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤ Z.soundError r err (Q + Z.verifyCalls r) := by
  have hG := Z.game_queryBound hr Z.acc_width_pos hmid hA
  have hfact : (0 : ℚ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have hsub : (univ.filter fun σ : Perm (Block F r c) => Z.Fails C₀ ec A σ) ⊆
      (univ.filter fun σ : Perm (Block F r c) =>
          PermEscapes (Z.compiledEsc Z.roots) (Z.game A) [] σ) ∪
        (univ.filter fun σ : Perm (Block F r c) => PermutationVisits.visits
          (Duplex.squeezeEvent Z.headSize (Z.stageBad Z.roots Z.headSize)) (Z.game A) [] σ ()) ∪
        (univ.filter fun σ : Perm (Block F r c) => PermutationVisits.visits
          (Duplex.squeezeEvent Z.acc.width (Z.stageBad Z.roots Z.acc.width)) (Z.game A) [] σ
          ()) ∪
        (univ.filter fun σ : Perm (Block F r c) => PermutationVisits.visits
          (Duplex.squeezeEvent Z.midSize (Z.stageBad Z.roots Z.midSize)) (Z.game A) [] σ ()) := by
    intro σ hσ
    have hfail : Z.Fails C₀ ec A σ := (mem_filter.mp hσ).2
    simp only [mem_union, mem_filter, mem_univ, true_and]
    by_contra hnot
    simp only [not_or] at hnot
    obtain ⟨n, hn, hv⟩ := Z.fails_visits C₀ hcode hdist he hec (roots := Z.roots)
      (by simp [roots]) (by simp [roots]) (by simp [roots]) (by simp [roots]) (by simp [roots])
      hfd hfr had har hfa haa hmid hnot.1.1.1 hfail
    simp only [mem_insert, mem_singleton] at hn
    rcases hn with rfl | rfl | rfl
    · exact hnot.1.1.2 hv
    · exact hnot.1.2 hv
    · exact hnot.2 hv
  have hesc : (#{σ : Perm (Block F r c) |
      PermEscapes (Z.compiledEsc Z.roots) (Z.game A) [] σ} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      permEscapeSum (Z.compiledEscBound r 5) (Fintype.card F ^ r * Fintype.card F ^ c) 0
        (Q + Z.verifyCalls r) := by
    rw [div_le_iff₀ hfact]
    have h := card_compiledEscapes_le (roots := Z.roots) hr hmid hfr har hG
    have hcard : permEscapeSum (Z.compiledEscBound r #Z.roots) (Fintype.card (Block F r c)) 0
          (Q + Z.verifyCalls r) =
        permEscapeSum (Z.compiledEscBound r #Z.roots)
          (Fintype.card F ^ r * Fintype.card F ^ c) 0 (Q + Z.verifyCalls r) := by
      simp
    rw [hcard] at h
    refine le_trans ?_ (h.trans (mul_le_mul_of_nonneg_right
      (permEscapeSum_mono (Z.compiledEscBound_mono r Z.card_roots_le) _ _ _) hfact.le))
    exact_mod_cast le_of_eq (by congr)
  have hhead := card_visits_stageBad_le hr hmid hdeg herr hmca hval hlt Z.roots
    (n := Z.headSize) (Nat.mul_pos (Nat.succ_pos _) Z.acc_width_pos) hG
  have hround := card_visits_stageBad_le hr hmid hdeg herr hmca hval hlt Z.roots
    Z.acc_width_pos hG
  have hmidv := card_visits_stageBad_le hr hmid hdeg herr hmca hval hlt Z.roots hmid hG
  have hcard := (card_le_card hsub).trans ((card_union_le _ _).trans (Nat.add_le_add_right
    ((card_union_le _ _).trans (Nat.add_le_add_right (card_union_le _ _) _)) _))
  have hq : (#{σ : Perm (Block F r c) | Z.Fails C₀ ec A σ} : ℚ) ≤ _ := Nat.cast_le.mpr hcard
  rw [div_le_iff₀ hfact] at hesc hhead hround hmidv ⊢
  push_cast at hq
  rw [soundError]
  linarith

open Classical in
/-- **Knowledge soundness of the compiled step over one permutation** (ePrint 2025/753,
Theorem 10.3, at Definition 10.2). Let the step's code be the extension of `C₀`, of distance `d`
with `2 · radius < d`, let `ec` correct its erasures, let the system have degree at most the
declared one, and let the pair generator have mutual correlated agreement at the radius with
error `err`, the hypotheses of `step_restore_sound`. Let the rate and the mid squeeze be
positive, let a digest of each tree be positive and, with a node's children, fit the rate, and
let the values that name positions be distinct and below `|F|`. Then every adversary of at most
`Q` forward and backward queries fails on at most a `soundError` share of the permutations, at
`Q + verifyCalls r` queries: it outputs a statement, a new accumulator and a proof that the
verifier accepts and whose outcome does not have `Extracts`. Off the failures
`relaxed_of_not_fails` gives the witnesses. -/
theorem compiled_sound (hcode : Z.step.code = (C₀.extend K).onCube)
    (hdist : HasDist (Set.range Z.step.code.encode) d) (he : 2 * Z.step.radius < d)
    (hec : IsErasureCorrector (Set.range Z.step.code.encode) d ec)
    (hdeg : Z.step.system.degree ≤ Z.step.degree) (herr : 0 ≤ err)
    (hmca : MutualCorrelatedAgreement (Set.range Z.step.code.encode) (pairGen (F := K))
      Z.step.radius err)
    (hr : 0 < r) (hmid : 0 < Z.midSize)
    (hfd : 0 < Z.fresh.digest) (hfr : Z.fresh.digest ≤ r)
    (hfa : Z.fresh.arity * Z.fresh.digest ≤ r)
    (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r)
    (hval : Function.Injective Z.val) (hlt : ∀ x, Z.val x < Fintype.card F) :
    Z.SoundWithin C₀ ec r fun N => ((Z.soundError r err (N + Z.verifyCalls r) : ℚ) : ℝ) := by
  intro Q A hA
  have h := card_fails_le hcode hdist he hec hdeg herr hmca hr hmid hfd hfr hfa had har haa hval
    hlt (C₀ := C₀) (ec := ec) hA
  have hcast := (Rat.cast_le (K := ℝ)).mpr h
  push_cast at hcast
  convert hcast using 3

end Sound

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
