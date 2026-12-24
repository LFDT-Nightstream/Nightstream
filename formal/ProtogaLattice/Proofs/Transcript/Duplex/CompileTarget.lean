import ProtogaLattice.Proofs.Transcript.Duplex.Separation
import ProtogaLattice.Proofs.Transcript.Duplex.Squeeze
import ProtogaLattice.Proofs.Transcript.HashTree.StableBound
import ProtogaLattice.Spec.Compression.Game.Restoration

/-!
# The error terms of a scheme compiled over one permutation

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The terms of the error of a non-interactive scheme over the duplex sponge's permutation, each the
bound of one lemma, and the paths of a game that a failure names. The target statement that uses
them is `CompiledStep.CompiledTarget` (`Proofs.Accumulation.Hash.Compiled.Target`), for the
concrete accumulation step.

The shape follows the straight-line case of Chiesa and Orrù, "A Fiat-Shamir Transformation From
Duplex Sponges" (ePrint 2025/536), Theorem 6.2, Section 6, p. 55: the error of the compiled
argument against a prover with `t` permutation queries is the state-restoration error of the
interactive protocol at `t` moves plus an additive term in `t²/|Σ|^c`, and the extractor reads
the prover's query trace and the verifier's. The state-restoration game is that of Holmgren, "On
Round-By-Round Soundness and State Restoration Attacks" (ePrint 2019/1261), Definitions 2.7 and
2.8, Section 2, p. 3; `Compression.Game.restore_sound` bounds it by the query count times the
density. Reading the committed words from the trace of tree queries follows Baweja, Mishra,
Mopuri and Shtepel, "FICS and FACS" (ePrint 2025/737), Lemma B.12, Appendix B.4, pp. 76-77, where
the tree's oracle and the challenge oracle are two independent random oracles. Here they are one
permutation, and the three terms below take the place of that independence.

* `Compression.Game.Pos.outcome`, `Pos.Hits`: the result at the end of a path of a game, and
  whether a draw on the path is in its bad set. `Avoids.outcome_of_not_hits`: in a game whose
  paths off the bad sets end in `Q`, a path ends in `Q` unless it hits.
* `treeError`, `spongeError`, `walkError`: the bounds of
  `HashTree.SpongeTree.readWord_append_ne_le`, `spongeEscapes_le` and
  `Duplex.card_squeezeEvent_le`, restated with these names as `treeError_bounds`,
  `spongeError_bounds` and `walkError_bounds`. The capacity term `(N² + ρ N)/(|C| − 1)` is in
  both of the first two.
  `spongeError_eq_add`, `walkError_eq_add`: each of the last two is its collisions plus `N`
  times the share of its bad set.
-/

namespace ProtogaLattice.Compression.Game

variable {α : Type}

/-- The result at the end of a path, if the path reaches one. -/
def Pos.outcome : (g : Game α) → Pos g → Option α
  | pure a, _ => some a
  | draw _ _ _, none => none
  | draw _ _ next, some ⟨c, p⟩ => Pos.outcome (next c) p
  | recv _ _, none => none
  | recv _ next, some ⟨m, p⟩ => Pos.outcome (next m) p

/-- Some draw on the path is in its bad set. -/
def Pos.Hits : (g : Game α) → Pos g → Prop
  | pure _, _ => False
  | draw _ _ _, none => False
  | draw _ bad next, some ⟨c, p⟩ => c ∈ bad ∨ Pos.Hits (next c) p
  | recv _ _, none => False
  | recv _ next, some ⟨m, p⟩ => Pos.Hits (next m) p

/-- A path of a game whose paths off the bad sets end in `Q` ends in `Q`, unless one of its draws
is in its bad set. -/
theorem Avoids.outcome_of_not_hits {Q : α → Prop} {g : Game α} (avoids : g.Avoids Q) :
    ∀ (p : Pos g) (a : α), ¬ Pos.Hits g p → Pos.outcome g p = some a → Q a := by
  induction g with
  | pure b =>
    intro p a _ equal
    simp only [Pos.outcome, Option.some.injEq] at equal
    exact equal ▸ avoids
  | draw C bad next ih =>
    intro p a clean equal
    match p with
    | none => simp [Pos.outcome] at equal
    | some ⟨c, p⟩ =>
      simp only [Pos.Hits, not_or] at clean
      exact ih c (avoids c clean.1) p a clean.2 equal
  | recv M next ih =>
    intro p a clean equal
    match p with
    | none => simp [Pos.outcome] at equal
    | some ⟨m, p⟩ => exact ih m (avoids m) p a clean equal

end ProtogaLattice.Compression.Game

namespace ProtogaLattice.RoK.Duplex

open Equiv Finset PermQuery

/-! ## The error, term by term -/

/-- The bound of `HashTree.SpongeTree.readWord_append_ne_le` at `N` queries: the capacity
collisions among `N` queries and `ρ` tags over `Cc` capacities, and the digest collisions of a
tree of arity `a` under at most `m` roots over `D` digests. -/
def treeError (ρ a m Cc D N : ℕ) : ℚ :=
  ((N ^ 2 + ρ * N : ℕ) : ℚ) / (Cc - 1 : ℕ) +
    (((a + 1) * (N * (N - 1)) + 2 * (a + m) * N : ℕ) : ℚ) / (D : ℕ)

/-- The bound of `spongeEscapes_le` at `N` queries: the capacity collisions, and `N` times the
density `β/Rr` of a bad set of rates times `Cc/(Cc − 1)`. -/
def spongeError (ρ β Rr Cc N : ℕ) : ℚ :=
  ((N ^ 2 + ρ * N : ℕ) : ℚ) / (Cc - 1 : ℕ) + ((N * (β * Cc) : ℕ) : ℚ) / (Rr * (Cc - 1) : ℕ)

/-- The bound of `card_squeezeEvent_le` at `N` queries, for challenges of `b` blocks with at most
`βb` bad tuples of rates. -/
noncomputable def walkError (Rr Cc N b βb : ℕ) : ℚ :=
  N * MultiBlock.walkRate (Rr * Cc) Rr Cc N b βb

section Terms

variable {F : Type*} [AddCommGroup F] [DecidableEq F] [Fintype F] {r c : ℕ}

/-- `HashTree.SpongeTree.readWord_append_ne_le`, with its bound named. -/
theorem treeError_bounds (T : HashTree.SpongeTree F c) {β γ : Type*}
    {roots : Finset (Fin c → F)} (hleaf : T.leafRoot ∈ roots) (hnode : T.nodeRoot ∈ roots)
    (hdr : T.digest ≤ r) (har : T.arity * T.digest ≤ r) (n h : ℕ)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (Finset T.Digest × β)}
    {B : Finset T.Digest × β → OracleComp (PermQuery (Block F r c)) (Block F r c) γ}
    {Q₁ Q₂ m : ℕ} (hA : A.QueryBound Q₁) (hB : ∀ o, (B o).QueryBound Q₂)
    (hm : A.Ensures fun o => #o.1 ≤ m) (hN : Q₁ + Q₂ ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) :
    (#{σ : Perm (Block F r c) | ∃ rt ∈ (A.run (answer σ)).1,
        T.readWord n h ((A.bind B).trace (answer σ)) rt ≠
          T.readWord n h (A.trace (answer σ)) rt} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      treeError #roots T.arity m (Fintype.card F ^ c) (Fintype.card F ^ T.digest) (Q₁ + Q₂) :=
  T.readWord_append_ne_le hleaf hnode hdr har n h hA hB hm hN hC

/-- `spongeEscapes_le` on the sponge's states, with its bound named. -/
theorem spongeError_bounds (roots : Finset (Fin c → F))
    {bad : (Fin c → F) × List (Fin r → F) → Finset (Fin r → F)} {β : ℕ}
    (hβ : ∀ nd, #(bad nd) ≤ β) {α : Type*}
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {Q : ℕ} (hA : A.QueryBound Q)
    (hQ : Q ≤ Fintype.card (Fin r → F)) (hC : 2 ≤ Fintype.card (Fin c → F)) :
    (#{σ : Perm (Block F r c) | PermEscapes (spongeEsc roots bad) A [] σ} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      spongeError #roots β (Fintype.card (Fin r → F)) (Fintype.card (Fin c → F)) Q :=
  spongeEscapes_le roots hβ hA hQ hC

open Classical in
/-- `card_squeezeEvent_le` as a share of the permutations, with its bound named. -/
theorem walkError_bounds {α : Type*} (m n β : ℕ) (hn : n ≤ m * r)
    (bad : List (Block F r c × Block F r c) → Block F r c → Finset (List F))
    (hβ : ∀ h x, #(bad h x) ≤ β)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {Q : ℕ} (hA : A.QueryBound Q)
    (hroom : Q + m ≤ Fintype.card (Block F r c)) :
    (#{σ : Perm (Block F r c) |
        PermutationVisits.visits (squeezeEvent n bad) A [] σ ()} : ℚ) /
        (Fintype.card (Block F r c)).factorial ≤
      walkError (Fintype.card (Fin r → F)) (Fintype.card (Fin c → F)) Q m
        (β * Fintype.card F ^ (m * r - n)) := by
  have hfact : (0 : ℚ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  rw [div_le_iff₀ hfact, walkError, ← Fintype.card_prod]
  exact card_squeezeEvent_le m n β hn bad hβ hA hroom

end Terms

/-- `walkError` is its collisions, the value at no bad tuple, plus `N` times the bad tuples'
share `βb · Cc^b / (Rr Cc − N − b + 1)^b`. -/
theorem walkError_eq_add (Rr Cc N b βb : ℕ) :
    walkError Rr Cc N b βb = walkError Rr Cc N b 0 +
      N * (((βb * Cc ^ b : ℕ) : ℚ) / ((Rr * Cc - N - b + 1) ^ b : ℕ)) := by
  simp only [walkError, MultiBlock.walkRate, Nat.zero_mul, Nat.cast_zero, zero_div, add_zero]
  ring

/-- `spongeError` is its capacity collisions, the value at no bad rate, plus `N` times the bad
rates' share `β · Cc / (Rr (Cc − 1))`. -/
theorem spongeError_eq_add (ρ β Rr Cc N : ℕ) :
    spongeError ρ β Rr Cc N = spongeError ρ 0 Rr Cc N +
      N * (((β * Cc : ℕ) : ℚ) / (Rr * (Cc - 1) : ℕ)) := by
  simp only [spongeError, Nat.zero_mul, Nat.mul_zero, Nat.cast_zero, zero_div, add_zero]
  push_cast
  ring

end ProtogaLattice.RoK.Duplex
