import ProtogaLattice.Proofs.Transcript.HashTree.Stable

/-!
# The word under a root is stable over a uniform permutation

`paper/decisions/DR-041-refresh-certificate.md`, section 3: the probabilistic form of
`SpongeTree.readWord_append_eq` (`Proofs.Transcript.HashTree.Stable`). An adversary runs in two
parts. The first outputs a set of at most `m` roots, the roots a transcript has absorbed so far.
The second continues with any forward and backward queries, the checks of openings among them.

* `rootsEsc d tgts`: the states whose digest is one of the roots `tgts` reads off the known
  pairs. `stableEsc`: its union with `treeEsc` and `chunkEsc`.
* `SpongeTree.permEscapes_of_readWord_append_ne`: a permutation on which the word under one of
  the roots differs between the first part's trace and the whole trace draws one of the events.
* `SpongeTree.card_readWord_append_ne_le`, `SpongeTree.readWord_append_ne_le`: so that happens
  on at most a
  `(N² + #roots · N)/(|F|^c − 1) + ((arity + 1) N (N − 1) + 2 (arity + m) N)/|F|^d` share of the
  permutations, with `N` the queries of both parts.

One escape event covers every root of the set and every position, so the bound has no factor for
the number of commitments beyond `m` in its last term.
-/

namespace ProtogaLattice.RoK.HashTree

open Finset Equiv PermQuery

section Escapes

variable {F : Type*} {r c : ℕ} [Fintype F] [DecidableEq F] [Zero F]

/-- The escape sets of a guessed root: the states whose digest is one of those `tgts` reads off
the known pairs. -/
def rootsEsc (d : ℕ) (tgts : List (Block F r c × Block F r c) → Finset (Fin d → F))
    (h : List (Block F r c × Block F r c)) (_t : PermQuery (Block F r c)) :
    Finset (Block F r c) :=
  univ.filter fun s => digestOf d s.1 ∈ tgts h

/-- The escape sets of the events that change the word under a fixed root: a known capacity, a
known output's digest, a child of a known input, or one of the fixed roots. -/
def stableEsc (roots : Finset (Fin c → F)) (a d : ℕ)
    (tgts : List (Block F r c × Block F r c) → Finset (Fin d → F))
    (h : List (Block F r c × Block F r c)) (t : PermQuery (Block F r c)) :
    Finset (Block F r c) :=
  treeEsc roots (digestOf d) h t ∪ chunkEsc a d h t ∪ rootsEsc d tgts h t

theorem card_stableEsc_le (roots : Finset (Fin c → F)) (a : ℕ) {d φ m : ℕ}
    (hφ : ∀ g, #{s : Block F r c | digestOf d s.1 = g} ≤ φ)
    (tgts : List (Block F r c × Block F r c) → Finset (Fin d → F)) (hm : ∀ h, #(tgts h) ≤ m)
    (h : List (Block F r c × Block F r c)) (t : PermQuery (Block F r c)) :
    #(stableEsc roots a d tgts h t) ≤
      (2 * #(dom h) + 1 + #roots) * Fintype.card (Fin r → F) +
        (#(dom h) + (#(dom h) + 1) * a + m) * φ := by
  have h₁ := card_treeEsc_le roots (digestOf d) hφ h t
  have h₂ := card_chunkEsc_le a hφ h t
  have h₃ : #(rootsEsc d tgts h t) ≤ m * φ :=
    (card_filter_dig_mem_le (digestOf d) hφ _).trans (Nat.mul_le_mul_right _ (hm h))
  calc #(stableEsc roots a d tgts h t)
      ≤ #(treeEsc roots (digestOf d) h t) + #(chunkEsc a d h t) + #(rootsEsc d tgts h t) :=
        (card_union_le _ _).trans (Nat.add_le_add_right (card_union_le _ _) _)
    _ ≤ ((2 * #(dom h) + 1 + #roots) * Fintype.card (Fin r → F) + #(dom h) * φ) +
          (#(dom h) + 1) * a * φ + m * φ := Nat.add_le_add (Nat.add_le_add h₁ h₂) h₃
    _ = _ := by ring

end Escapes

namespace SpongeTree

variable {F : Type*} [AddCommGroup F] [DecidableEq F] [Fintype F] {r c : ℕ} (T : SpongeTree F c)
  {β γ : Type*}

/-- A permutation on which the word under a root the first part outputs differs between the
first part's trace and the whole trace draws one of the events of `stableEsc`. -/
theorem permEscapes_of_readWord_append_ne {roots : Finset (Fin c → F)}
    (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots) (har : T.arity * T.digest ≤ r)
    (n h : ℕ) (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (Finset T.Digest × β))
    (B : Finset T.Digest × β → OracleComp (PermQuery (Block F r c)) (Block F r c) γ)
    {σ : Perm (Block F r c)}
    (hne : ∃ rt ∈ (A.run (answer σ)).1,
      T.readWord n h ((A.bind B).trace (answer σ)) rt ≠ T.readWord n h (A.trace (answer σ)) rt) :
    PermEscapes (stableEsc roots T.arity T.digest fun g => (A.run (answerFrom g)).1)
      (A.bind B) [] σ := by
  rw [permEscapes_iff_traceEscapes, OracleComp.trace_bind]
  by_contra hE
  obtain ⟨rt, hrt, hne⟩ := hne
  rw [OracleComp.trace_bind] at hne
  refine hne (T.readWord_append_eq (σ := σ) hleaf hnode har
    (fun e he => ?_)
    (fun _ _ => subset_union_left.trans (subset_union_left.trans subset_union_left))
    (fun _ _ => subset_union_right.trans (subset_union_left.trans subset_union_left))
    (fun _ _ => subset_union_right.trans subset_union_left)
    (fun h' hsub hag' t => ?_) hE n h)
  · rcases List.mem_append.mp he with he | he <;> exact OracleComp.eq_of_mem_trace he
  · have hreplay : (A.run (answerFrom h')).1 = (A.run (answer σ)).1 := by
      rw [run_answerFrom hag' A fun e he => hsub _ (mem_known.mpr (Or.inr ⟨e, he, rfl⟩))]
    refine Subset.trans (fun s hs => ?_) subset_union_right
    simp only [mem_filter, mem_univ, true_and] at hs
    simp [rootsEsc, hreplay, hs, hrt]

/-- **Stability over a uniform permutation.** An adversary of at most `Q₁` forward and backward
queries outputs at most `m` roots, and then continues with at most `Q₂` queries, for a tree whose
nodes' children are within the rate. On at most a
`∑_{k < Q₁ + Q₂} ((2k + 1 + #roots) |R| + (k + (k + 1) arity + m) φ) / (|R||C| − k)` share of the
permutations of the sponge's states `R × C`, the word read under one of those roots on the whole
trace differs from the word read on the first part's trace. Here `φ = |F|^(r - d) · |F|^c`. -/
theorem card_readWord_append_ne_le {roots : Finset (Fin c → F)}
    (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots) (hdr : T.digest ≤ r)
    (har : T.arity * T.digest ≤ r) (n h : ℕ)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (Finset T.Digest × β)}
    {B : Finset T.Digest × β → OracleComp (PermQuery (Block F r c)) (Block F r c) γ}
    {Q₁ Q₂ m : ℕ} (hA : A.QueryBound Q₁) (hB : ∀ o, (B o).QueryBound Q₂)
    (hm : A.Ensures fun o => #o.1 ≤ m) :
    (#{σ : Perm (Block F r c) | ∃ rt ∈ (A.run (answer σ)).1,
        T.readWord n h ((A.bind B).trace (answer σ)) rt ≠
          T.readWord n h (A.trace (answer σ)) rt} : ℚ) ≤
      permEscapeSum (fun k => (2 * k + 1 + #roots) * Fintype.card (Fin r → F) +
          (k + (k + 1) * T.arity + m) * (Fintype.card F ^ (r - T.digest) * Fintype.card F ^ c))
        (Fintype.card (Block F r c)) 0 (Q₁ + Q₂) *
        (Fintype.card (Block F r c)).factorial := by
  refine le_trans ?_ (card_permEscapes_le _ _
    (fun g t _ => card_stableEsc_le roots T.arity (fun g => card_digestOf_eq_le hdr g)
      (fun g => (A.run (answerFrom g)).1) (fun g => hm.run _) g t)
    (hA.bind (OracleComp.Ensures.of_forall (fun _ => trivial) A) fun o _ => hB o))
  exact_mod_cast card_le_card fun σ hσ => by
    simp only [mem_filter, mem_univ, true_and] at hσ ⊢
    exact T.permEscapes_of_readWord_append_ne hleaf hnode har n h A B hσ

/-- **Stability over a uniform permutation, closed form.** With `N = Q₁ + Q₂` at most `|F|^r`
and at least two capacities, the word under one of the at most `m` roots that the first part
outputs changes after it on at most a
`(N² + #roots · N)/(|F|^c − 1) + ((arity + 1) N (N − 1) + 2 (arity + m) N)/|F|^d` share of the
permutations. -/
theorem readWord_append_ne_le {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots)
    (hnode : T.nodeRoot ∈ roots) (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r) (n h : ℕ)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (Finset T.Digest × β)}
    {B : Finset T.Digest × β → OracleComp (PermQuery (Block F r c)) (Block F r c) γ}
    {Q₁ Q₂ m : ℕ} (hA : A.QueryBound Q₁) (hB : ∀ o, (B o).QueryBound Q₂)
    (hm : A.Ensures fun o => #o.1 ≤ m) (hN : Q₁ + Q₂ ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) :
    (#{σ : Perm (Block F r c) | ∃ rt ∈ (A.run (answer σ)).1,
        T.readWord n h ((A.bind B).trace (answer σ)) rt ≠
          T.readWord n h (A.trace (answer σ)) rt} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      (((Q₁ + Q₂) ^ 2 + #roots * (Q₁ + Q₂) : ℕ) : ℚ) / (Fintype.card F ^ c - 1 : ℕ) +
        (((T.arity + 1) * ((Q₁ + Q₂) * (Q₁ + Q₂ - 1)) + 2 * (T.arity + m) * (Q₁ + Q₂) : ℕ) :
          ℚ) / (Fintype.card F ^ T.digest : ℕ) := by
  have hfact : (0 : ℚ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  rw [div_le_iff₀ hfact]
  refine (T.card_readWord_append_ne_le hleaf hnode hdr har n h hA hB hm).trans
    (mul_le_mul_of_nonneg_right ?_ hfact.le)
  have hcard : Fintype.card (Block F r c) = Fintype.card F ^ r * Fintype.card F ^ c := by simp
  have hR : Fintype.card (Fin r → F) = Fintype.card F ^ r := by simp
  have hg : (fun k => (2 * k + 1 + #roots) * Fintype.card F ^ r +
      (k + (k + 1) * T.arity + m) * (Fintype.card F ^ (r - T.digest) * Fintype.card F ^ c)) =
      fun k => (2 * k + 1 + #roots) * Fintype.card F ^ r +
        ((T.arity + 1) * k + (T.arity + m)) *
          (Fintype.card F ^ (r - T.digest) * Fintype.card F ^ c) := by
    funext k
    ring
  have hb := permEscapeSum_digest_le #roots (T.arity + 1) (T.arity + m)
    (digest_fiber_mul (c := c) hdr) hN hC
    (pow_pos (pos_of_two_le_pow hC) T.digest)
  rw [hcard, hR, hg]
  exact_mod_cast hb

end SpongeTree

end ProtogaLattice.RoK.HashTree
