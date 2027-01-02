import ProtogaLattice.Proofs.Transcript.HashTree.Unqueried

/-!
# The reader's error in closed form

The shares of `Proofs.Transcript.HashTree.Game` and `Proofs.Transcript.HashTree.Unqueried` are
sums over the queries. Here they are closed, as `capCollision_le`
(`Proofs.Transcript.Duplex.Capacity`) closes the capacity term. Write `N` for the adversary's
queries plus the check's calls, `|C| = |F|^c` for the capacities and `|F|^d` for the digests.

* `permEscapeSum_digest_le`: with `N ≤ |R|` and `2 ≤ |C|`, the sum of
  `((2k + 1 + ρ) |R| + (α k + β) φ) / (|R||C| − k)` over `k < N` is at most
  `(N² + ρ N)/(|C| − 1) + (α N (N − 1) + 2 β N)/D`, where `φ D = |R||C|`.
* `SpongeTree.readTree_ne_le`: on the game's trace, the reader misses a verifying path on at
  most a `(N² + #roots · N)/(|C| − 1) + N (N − 1)/|F|^d` share of the permutations.
* `SpongeTree.readTree_adversary_ne_le`: on the adversary's queries alone, on at most a
  `(N² + #roots · N)/(|C| − 1) + (arity + 1) (N (N − 1) + 2 N)/|F|^d` share.
-/

namespace ProtogaLattice.RoK.HashTree

open Finset Equiv PermQuery

theorem sum_range_two_mul_affine (α β N : ℕ) :
    ∑ k ∈ range N, 2 * (α * k + β) = α * (N * (N - 1)) + 2 * β * N := by
  induction N with
  | zero => simp
  | succ N ih =>
    rw [sum_range_succ, ih]
    cases N with
    | zero => simp
    | succ m =>
      simp only [Nat.add_sub_cancel]
      ring

/-- The escape sum of capacity and digest events in closed form: with `N ≤ |R|`, `2 ≤ |C|` and
`φ D = |R||C|`, at most `(N² + ρ N)/(|C| − 1) + (α N (N − 1) + 2 β N)/D`. -/
theorem permEscapeSum_digest_le {Rr Cc φ D : ℕ} (ρ α β : ℕ) {N : ℕ} (hφ : φ * D = Rr * Cc)
    (hN : N ≤ Rr) (hC : 2 ≤ Cc) (hD : 0 < D) :
    permEscapeSum (fun k => (2 * k + 1 + ρ) * Rr + (α * k + β) * φ) (Rr * Cc) 0 N ≤
      ((N ^ 2 + ρ * N : ℕ) : ℚ) / (Cc - 1 : ℕ) +
        ((α * (N * (N - 1)) + 2 * β * N : ℕ) : ℚ) / D := by
  have hD' : (0 : ℚ) < D := by exact_mod_cast hD
  have hterm : ∀ k ∈ range N,
      (((2 * k + 1 + ρ) * Rr + (α * k + β) * φ : ℕ) : ℚ) / (Rr * Cc - 0 - k : ℕ) ≤
        ((2 * k + 1 + ρ : ℕ) : ℚ) / (Cc - 1 : ℕ) + ((2 * (α * k + β) : ℕ) : ℚ) / D := by
    intro k hk
    have hk : k < N := mem_range.mp hk
    have hR : 0 < Rr := by omega
    have hlow : Rr * (Cc - 1) ≤ Rr * Cc - 0 - k := by
      rw [Nat.sub_zero, Nat.mul_sub_one]
      omega
    have hpos : (0 : ℚ) < (Rr * (Cc - 1) : ℕ) := by
      exact_mod_cast Nat.mul_pos hR (by omega)
    have hR' : (Rr : ℚ) ≠ 0 := by exact_mod_cast hR.ne'
    have hX : ((Rr * (Cc - 1) : ℕ) : ℚ) = (Rr : ℚ) * ((Cc - 1 : ℕ) : ℚ) := Nat.cast_mul _ _
    have hφn : φ * D ≤ 2 * (Rr * (Cc - 1)) := by
      have := Nat.mul_le_mul_left Rr hC
      rw [hφ, Nat.mul_sub_one]
      omega
    have hφq : (φ : ℚ) * D ≤ 2 * ((Rr * (Cc - 1) : ℕ) : ℚ) := by exact_mod_cast hφn
    calc (((2 * k + 1 + ρ) * Rr + (α * k + β) * φ : ℕ) : ℚ) / (Rr * Cc - 0 - k : ℕ)
        ≤ (((2 * k + 1 + ρ) * Rr + (α * k + β) * φ : ℕ) : ℚ) / (Rr * (Cc - 1) : ℕ) :=
          div_le_div_of_nonneg_left (Nat.cast_nonneg _) hpos (by exact_mod_cast hlow)
      _ = ((2 * k + 1 + ρ : ℕ) : ℚ) / (Cc - 1 : ℕ) +
            ((α * k + β : ℕ) : ℚ) * φ / (Rr * (Cc - 1) : ℕ) := by
          rw [hX]
          push_cast
          rw [add_div]
          congr 1
          rw [mul_comm (Rr : ℚ) ((Cc - 1 : ℕ) : ℚ), mul_div_mul_right _ _ hR']
      _ ≤ ((2 * k + 1 + ρ : ℕ) : ℚ) / (Cc - 1 : ℕ) + ((2 * (α * k + β) : ℕ) : ℚ) / D := by
          refine add_le_add le_rfl ?_
          rw [div_le_div_iff₀ hpos hD']
          calc ((α * k + β : ℕ) : ℚ) * φ * D = ((α * k + β : ℕ) : ℚ) * (φ * D) := by ring
            _ ≤ ((α * k + β : ℕ) : ℚ) * (2 * ((Rr * (Cc - 1) : ℕ) : ℚ)) :=
                mul_le_mul_of_nonneg_left hφq (Nat.cast_nonneg _)
            _ = ((2 * (α * k + β) : ℕ) : ℚ) * ((Rr * (Cc - 1) : ℕ) : ℚ) := by
                rw [Nat.cast_mul 2]
                push_cast
                ring
  calc permEscapeSum (fun k => (2 * k + 1 + ρ) * Rr + (α * k + β) * φ) (Rr * Cc) 0 N
      = ∑ k ∈ range N,
          (((2 * k + 1 + ρ) * Rr + (α * k + β) * φ : ℕ) : ℚ) / (Rr * Cc - 0 - k : ℕ) := by
        simp only [permEscapeSum, zero_add]
    _ ≤ ∑ k ∈ range N,
          (((2 * k + 1 + ρ : ℕ) : ℚ) / (Cc - 1 : ℕ) + ((2 * (α * k + β) : ℕ) : ℚ) / D) :=
        sum_le_sum hterm
    _ = _ := by
        rw [sum_add_distrib, ← Finset.sum_div, ← Finset.sum_div, ← Nat.cast_sum, ← Nat.cast_sum,
          sum_range_two_mul_add_one_add, sum_range_two_mul_affine]

/-- A base with a power of at least two is positive. -/
theorem pos_of_two_le_pow {b c : ℕ} (h : 2 ≤ b ^ c) : 0 < b := by
  rcases Nat.eq_zero_or_pos b with rfl | hb
  · rcases Nat.eq_zero_or_pos c with rfl | hc
    · simp at h
    · rw [zero_pow hc.ne'] at h
      omega
  · exact hb

namespace SpongeTree

variable {F : Type*} [AddCommGroup F] [DecidableEq F] [Fintype F] {r c : ℕ} (T : SpongeTree F c)

omit [AddCommGroup F] [DecidableEq F] in
/-- The states of one digest times the digests are all the states. -/
theorem digest_fiber_mul {d : ℕ} (hdr : d ≤ r) :
    Fintype.card F ^ (r - d) * Fintype.card F ^ c * Fintype.card F ^ d =
      Fintype.card F ^ r * Fintype.card F ^ c := by
  rw [mul_right_comm, ← pow_add, Nat.sub_add_cancel hdr]

/-- **Extraction over a uniform permutation, closed form.** With `N = Q + verifyCalls` at most
`|F|^r` and at least two capacities, the path verifies and the reader, on the adversary's queries
and the check's calls, misses its leaf on at most a
`(N² + #roots · N)/(|F|^c − 1) + N (N − 1)/|F|^d` share of the permutations. -/
theorem readTree_ne_le {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) T.Claim} {Q H : ℕ}
    (hA : A.QueryBound Q) (hH : A.Ensures fun cl => cl.2.2.length ≤ H)
    (hN : Q + T.verifyCalls r H ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c) :
    (#{σ : Perm (Block F r c) |
        T.VerifiesOn σ (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2 ∧
        T.readTree ((T.openGame A).trace (answer σ)) (A.run (answer σ)).1
          ((A.run (answer σ)).2.2.map Prod.fst) ≠ some (A.run (answer σ)).2.1} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      (((Q + T.verifyCalls r H) ^ 2 + #roots * (Q + T.verifyCalls r H) : ℕ) : ℚ) /
          (Fintype.card F ^ c - 1 : ℕ) +
        (((Q + T.verifyCalls r H) * (Q + T.verifyCalls r H - 1) : ℕ) : ℚ) /
          (Fintype.card F ^ T.digest : ℕ) := by
  have hfact : (0 : ℚ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  rw [div_le_iff₀ hfact]
  refine (T.card_readTree_ne_le hleaf hnode hd hdr hA hH).trans
    (mul_le_mul_of_nonneg_right ?_ hfact.le)
  have hcard : Fintype.card (Block F r c) = Fintype.card F ^ r * Fintype.card F ^ c := by simp
  have hR : Fintype.card (Fin r → F) = Fintype.card F ^ r := by simp
  have h := permEscapeSum_digest_le #roots 1 0 (digest_fiber_mul (c := c) hdr) hN hC
    (pow_pos (pos_of_two_le_pow hC) T.digest)
  simpa [hcard, hR] using h

/-- **Extraction on the adversary's queries, closed form.** For a tree whose nodes' children are
within the rate, with `N = Q + verifyCalls` at most `|F|^r` and at least two capacities, the path
verifies and the reader, on the adversary's queries alone, misses its leaf on at most a
`(N² + #roots · N)/(|F|^c − 1) + (arity + 1) (N (N − 1) + 2 N)/|F|^d` share of the
permutations. -/
theorem readTree_adversary_ne_le {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hd : 0 < T.digest) (hdr : T.digest ≤ r)
    (har : T.arity * T.digest ≤ r)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) T.Claim} {Q H : ℕ}
    (hA : A.QueryBound Q) (hH : A.Ensures fun cl => cl.2.2.length ≤ H)
    (hN : Q + T.verifyCalls r H ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c) :
    (#{σ : Perm (Block F r c) |
        T.VerifiesOn σ (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2 ∧
        T.readTree (A.trace (answer σ)) (A.run (answer σ)).1
          ((A.run (answer σ)).2.2.map Prod.fst) ≠ some (A.run (answer σ)).2.1} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      (((Q + T.verifyCalls r H) ^ 2 + #roots * (Q + T.verifyCalls r H) : ℕ) : ℚ) /
          (Fintype.card F ^ c - 1 : ℕ) +
        (((T.arity + 1) * ((Q + T.verifyCalls r H) * (Q + T.verifyCalls r H - 1)) +
            2 * (T.arity + 1) * (Q + T.verifyCalls r H) : ℕ) : ℚ) /
          (Fintype.card F ^ T.digest : ℕ) := by
  have hfact : (0 : ℚ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  rw [div_le_iff₀ hfact]
  refine (T.card_readTree_adversary_ne_le hleaf hnode hd hdr har hA hH).trans
    (mul_le_mul_of_nonneg_right ?_ hfact.le)
  have hcard : Fintype.card (Block F r c) = Fintype.card F ^ r * Fintype.card F ^ c := by simp
  have hR : Fintype.card (Fin r → F) = Fintype.card F ^ r := by simp
  have hg : (fun k => (2 * k + 1 + #roots) * Fintype.card F ^ r +
      (k + (k + 1) * T.arity + 1) * (Fintype.card F ^ (r - T.digest) * Fintype.card F ^ c)) =
      fun k => (2 * k + 1 + #roots) * Fintype.card F ^ r +
        ((T.arity + 1) * k + (T.arity + 1)) *
          (Fintype.card F ^ (r - T.digest) * Fintype.card F ^ c) := by
    funext k
    ring
  have h := permEscapeSum_digest_le #roots (T.arity + 1) (T.arity + 1)
    (digest_fiber_mul (c := c) hdr) hN hC
    (pow_pos (pos_of_two_le_pow hC) T.digest)
  rw [hcard, hR, hg]
  exact_mod_cast h

end SpongeTree

end ProtogaLattice.RoK.HashTree
