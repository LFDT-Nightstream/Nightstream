import ProtogaLattice.Proofs.Transcript.Duplex.Separation
import ProtogaLattice.Proofs.Transcript.Duplex.Squeeze
import ProtogaLattice.Proofs.Transcript.Duplex.IndexDraw
import ProtogaLattice.Proofs.Transcript.HashTree.StableBound
import ProtogaLattice.Spec.Compression.Game.Restoration

/-!
# Target statement: the compiled scheme over one permutation

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`CompileTarget` is the statement a later module has to prove. It is not proved here, and no
declaration takes it as a hypothesis. What this module proves is that each term of its error is
the bound of one lemma, and that a failure of a scheme that plays a game names a path of the game
with a draw in its bad set.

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
* `Compiled`: a verifier, a straight-line extractor that reads the query trace, and the relation
  the extracted witness has to satisfy. `Compiled.Fails`, `Compiled.SoundWithin`: its failures
  and their share of the permutations.
* `Compiled.Plays`: the path of a game that an accepted proof and its trace name, complete, and
  ending in a result that puts the extracted witness in the relation when it satisfies `Q`.
  `Compiled.Plays.hits_of_fails`: a failure's path has a draw in its bad set. A `Plays` does not
  say that the draws on the path are the sponge's squeezes. That needs the step's transcript,
  which the later module supplies.
* `treeError`, `spongeError`, `walkError`: the bounds of
  `HashTree.SpongeTree.readWord_append_ne_le`, `spongeEscapes_le` and
  `Duplex.card_squeezeEvent_le`, restated with these names as `treeError_bounds`,
  `spongeError_bounds` and `walkError_bounds`. `compileError` is their sum. The capacity term
  `(N² + ρ N)/(|C| − 1)` is in both of the first two and is counted twice.
  `spongeError_eq_add`, `walkError_eq_add`: each of the last two is its collisions plus `N`
  times the share of its bad set.
* `card_position_mem_le_floor`, `floor_mul_pow_le`: a bad set of `t` positions among `n` of
  density at most `ε` is drawn by at most `⌊ε (1 + n/q)^t q^t⌋` tuples of field elements
  (`IndexDraw.density_position_le`), and that many times `q^k` is at most
  `⌊ε (1 + n/q)^t q^(t + k)⌋`.
* `CompileTarget`: for a scheme over the sponge's states that plays a game of density at most
  `ε`, soundness within `compileError` at the adversary's queries plus the verifier's, with
  `⌊ε (1 + n/q)^t |R|⌋` bad rates for a challenge of one block and `⌊ε (1 + n/q)^t |R|^b⌋` bad
  tuples of rates for a challenge of `b` blocks.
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

/-- A non-interactive scheme over a permutation of `S`. `verify` reads the step's public inputs,
the new accumulator and the proof. `extract` also reads the trace of the adversary's queries
followed by the verifier's and makes no query. `holds` may depend on the permutation, as a
relation on committed words does. -/
structure Compiled (S Stmt Acc Prf Wit : Type) where
  verify : Stmt → Acc → Prf → OracleComp (PermQuery S) S Bool
  extract : Stmt → Acc → Prf → List (PermQuery S × S) → Wit
  holds : Perm S → Stmt → Acc → Wit → Prop

variable {S Stmt Acc Prf Wit : Type}

/-- The verifier accepts what `A` outputs under `σ`, and the witness extracted from the trace of
`A` followed by the verifier is not in the relation. -/
def Compiled.Fails (P : Compiled S Stmt Acc Prf Wit)
    (A : OracleComp (PermQuery S) S (Stmt × Acc × Prf)) (σ : Perm S) : Prop :=
  (A.bind fun o => P.verify o.1 o.2.1 o.2.2).run (answer σ) = true ∧
    ¬ P.holds σ (A.run (answer σ)).1 (A.run (answer σ)).2.1
      (P.extract (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2
        ((A.bind fun o => P.verify o.1 o.2.1 o.2.2).trace (answer σ)))

open Classical in
/-- Every adversary with at most `Q` queries fails on at most an `err Q` share of the
permutations of `S`. -/
def Compiled.SoundWithin [Fintype S] (P : Compiled S Stmt Acc Prf Wit) (err : ℕ → ℝ) : Prop :=
  ∀ (Q : ℕ) (A : OracleComp (PermQuery S) S (Stmt × Acc × Prf)), A.QueryBound Q →
    (#{σ : Perm S | P.Fails A σ} : ℝ) / (Fintype.card S).factorial ≤ err Q

open Compression.Game in
/-- How the scheme `P` plays the game `g` towards `Q`. `path` is the path of `g` that an output
and the trace of the adversary followed by the verifier name. On an accepted output the path
reaches a result (`complete`), and if the result satisfies `Q` the extracted witness is in the
relation (`sound`). Nothing here says which draws the path takes. -/
structure Compiled.Plays {α : Type} (P : Compiled S Stmt Acc Prf Wit) (g : Compression.Game α)
    (Q : α → Prop) where
  path : Stmt → Acc → Prf → List (PermQuery S × S) → Pos g
  complete : ∀ (σ : Perm S) (A : OracleComp (PermQuery S) S (Stmt × Acc × Prf)),
    (A.bind fun o => P.verify o.1 o.2.1 o.2.2).run (answer σ) = true →
      ∃ a, Pos.outcome g (path (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2
        ((A.bind fun o => P.verify o.1 o.2.1 o.2.2).trace (answer σ))) = some a
  sound : ∀ (σ : Perm S) (A : OracleComp (PermQuery S) S (Stmt × Acc × Prf)) (a : α),
    (A.bind fun o => P.verify o.1 o.2.1 o.2.2).run (answer σ) = true →
      Pos.outcome g (path (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2
        ((A.bind fun o => P.verify o.1 o.2.1 o.2.2).trace (answer σ))) = some a → Q a →
        P.holds σ (A.run (answer σ)).1 (A.run (answer σ)).2.1
          (P.extract (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2
            ((A.bind fun o => P.verify o.1 o.2.1 o.2.2).trace (answer σ)))

open Compression.Game in
/-- **A failure hits a bad set.** Let `P` play a game whose paths off the bad sets end in `Q`.
Where `P` fails, the path that the adversary's output and the trace name has a draw in its bad
set. -/
theorem Compiled.Plays.hits_of_fails {α : Type} {P : Compiled S Stmt Acc Prf Wit}
    {g : Compression.Game α} {Q : α → Prop} (pl : P.Plays g Q) (avoids : g.Avoids Q)
    {A : OracleComp (PermQuery S) S (Stmt × Acc × Prf)} {σ : Perm S} (fails : P.Fails A σ) :
    Pos.Hits g (pl.path (A.run (answer σ)).1 (A.run (answer σ)).2.1 (A.run (answer σ)).2.2
      ((A.bind fun o => P.verify o.1 o.2.1 o.2.2).trace (answer σ))) := by
  obtain ⟨a, ha⟩ := pl.complete σ A fails.1
  by_contra clean
  exact fails.2 (pl.sound σ A a fails.1 ha (avoids.outcome_of_not_hits _ a clean ha))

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

/-- The error of the target at `N` queries: `treeError`, `spongeError` and `walkError`. -/
noncomputable def compileError (ρ a m Rr Cc D b β βb N : ℕ) : ℚ :=
  treeError ρ a m Cc D N + spongeError ρ β Rr Cc N + walkError Rr Cc N b βb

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

/-! ## Bad sets of positions, counted in field elements -/

/-- A set of `t`-tuples of positions among `n` of density at most `ε` is drawn by at most
`⌊ε (1 + n/q)^t q^t⌋` of the `t`-tuples of the `q` elements, each read as `val x mod n`. -/
theorem card_position_mem_le_floor {X : Type*} [Fintype X] {val : X → ℕ} {q n : ℕ} [NeZero n]
    (hval : Function.Injective val) (hlt : ∀ x, val x < q) (hq : Fintype.card X = q)
    (hqpos : 0 < q) {t : ℕ} (B : Finset (Fin t → Fin n)) {ε : ℝ}
    (hε : (#B : ℝ) / (n : ℝ) ^ t ≤ ε) :
    #{xs : Fin t → X | (fun i => IndexDraw.position val n (xs i)) ∈ B} ≤
      ⌊ε * (1 + (n : ℝ) / q) ^ t * (q : ℝ) ^ t⌋₊ := by
  have hq' : (0 : ℝ) < (q : ℝ) ^ t := pow_pos (by exact_mod_cast hqpos) t
  have hcard : (Fintype.card (Fin t → X) : ℝ) = (q : ℝ) ^ t := by
    rw [Fintype.card_fun, Fintype.card_fin, hq]
    push_cast
    rfl
  have h := IndexDraw.density_position_le hval hlt hq hqpos B
  rw [hcard, div_le_iff₀ hq'] at h
  exact Nat.le_floor (h.trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_right hε (by positivity)) hq'.le))

/-- `⌊x q^t⌋ · q^k ≤ ⌊x q^(t + k)⌋` for `0 ≤ x`. -/
theorem floor_mul_pow_le {x : ℝ} (hx : 0 ≤ x) (q t k : ℕ) :
    ⌊x * (q : ℝ) ^ t⌋₊ * q ^ k ≤ ⌊x * (q : ℝ) ^ (t + k)⌋₊ := by
  refine Nat.le_floor ?_
  push_cast
  rw [pow_add, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right (Nat.floor_le (by positivity)) (by positivity)

/-! ## The target -/

/-- Target statement, proved nowhere and assumed nowhere. `P` is a scheme over the states of the
sponge of rate `r` and capacity `c` on a field `F` of `q` elements, with a tree of arity `a` and
digests of `d` elements, `ρ` capacities that sponges start from, at most `m` roots in a
transcript, challenges of at most `b` blocks, and positions drawn `t` at a time among `n`. Let
`P` play the game `g` towards `Q`, let the paths of `g` off the bad sets end in `Q`, let every
draw of `g` have density at most `ε`, and let the verifier make at most `QV` queries. Then `P` is
sound within `compileError` at the adversary's queries plus `QV`, with
`⌊ε (1 + n/q)^t q^r⌋` bad rates for a challenge of one block and `⌊ε (1 + n/q)^t q^(r b)⌋` bad
tuples of rates for a challenge of `b` blocks. The later module instantiates `P`, `g` and `Q`,
and shows that the draws on the path of `P.Plays` are the sponge's squeezes. -/
def CompileTarget {F : Type} [Fintype F] {r c : ℕ} {α : Type}
    (P : Compiled (Block F r c) Stmt Acc Prf Wit) (g : Compression.Game α) (Q : α → Prop)
    (ε : ℝ) (ρ a d m b n t QV : ℕ) : Prop :=
  Nonempty (P.Plays g Q) → g.Avoids Q → g.DensityLe ε →
    (∀ x acc π, (P.verify x acc π).QueryBound QV) →
      P.SoundWithin fun N =>
        ((compileError ρ a m (Fintype.card F ^ r) (Fintype.card F ^ c) (Fintype.card F ^ d) b
          ⌊ε * (1 + (n : ℝ) / Fintype.card F) ^ t * (Fintype.card F : ℝ) ^ r⌋₊
          ⌊ε * (1 + (n : ℝ) / Fintype.card F) ^ t * (Fintype.card F : ℝ) ^ (r * b)⌋₊
          (N + QV) : ℚ) : ℝ)

end ProtogaLattice.RoK.Duplex
