import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.JointAux
import tests.Compression.GameCompileRate8

/-!
# The compiled verifier and an event of its queries on one permutation, at two rounds

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.
`Game.compiled_joint_composed` (`Proofs.Transcript.Duplex.GameCompile.JointSound`) at the game
`twoRounds` of `tests.Compression.GameCompileRate8`, rate 8 and capacity 4, with an event that
reads the pairs that the queries revealed: the verifier accepts with a zero challenge and at
most `Q + 2` pairs were revealed. No prover with positions has the event on a path off the bad
sets, so the bound for the provers holds with `δ = 0`.

* `twoRounds_joint`: the share of the permutations with the event is at most
  `permSlack |F|^12 (Q + 2) · (Q + 2)/|F|` plus the capacity collisions.

`Game.compiled_joint_checked` (`Proofs.Transcript.Duplex.GameCompile.JointChecked`) at the same
game, followed by a check that calls the permutation once from another root.

* `rootCall`, `rootCall_offTag`: the call at the zero rate and a root other than the tag, which
  is a chain of no call from that root.
* `twoRounds_checked`: the share of the permutations on which the verifier accepts with a zero
  challenge, whatever the call returns, is at most `permSlack |F|^12 (Q + 3) · (Q + 3)/|F|` plus
  the capacity collisions of `Q + 3` queries with two roots.

`Game.compiled_aux_checked` (`Proofs.Transcript.Duplex.GameCompile.JointAux`) at the same game,
for an adversary that returns an element with its proof.

* `auxCall`, `auxCall_offTag`: the call from the other root with the element in its rate.
* `twoRounds_aux_checked`: the same bound for the event that the verifier accepts with a zero
  challenge and the call returns the adversary's element in its first rate position.
-/

namespace ProtogaLattice.Tests.GameCompileJoint

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game
open ProtogaLattice.Tests.GameCompileRate8

variable (F : Type) [Field F] [Fintype F]

/-- The verifier accepts with a zero challenge, and at most `n` pairs were revealed. -/
def ZeroAmong (n : ℕ) (b : (List F × Option (Result F)) × Unit)
    (h : List (Block F 8 4 × Block F 8 4)) : Prop :=
  h.length ≤ n ∧ ∃ a, b.1.2 = some a ∧ (a.2.1 = 0 ∨ a.2.2.2 = 0)

open Classical in
/-- **The bound at two rounds, on one permutation.** For every adversary of at most `Q`
permutation queries, the share of the permutations on which the compiled verifier accepts with a
zero challenge and the adversary and the verifier revealed at most `Q + 2` pairs is at most
`permSlack |F|^12 (Q + 2) · (Q + 2)/|F|` plus the capacity collisions of `Q + 2` queries. -/
theorem twoRounds_joint [DecidableEq F] (tag : Fin 4 → F)
    (A : OracleComp (PermQuery (Block F 8 4)) (Block F 8 4) (List F)) (Q : ℕ)
    (hA : A.QueryBound Q) (hQ : Q + 2 ≤ Fintype.card F ^ 8) (hC : 2 ≤ Fintype.card F ^ 4) :
    (#{σ : Perm (Block F 8 4) |
        ((compiledThen (twoRounds F) tag (twoRoundsCodec F) A
          fun _ => OracleComp.pure ()).run (PermQuery.answer σ)).1.2.isSome ∧
        ZeroAmong F (Q + 2)
          ((compiledThen (twoRounds F) tag (twoRoundsCodec F) A
            fun _ => OracleComp.pure ()).run (PermQuery.answer σ))
          (known [] ((compiledThen (twoRounds F) tag (twoRoundsCodec F) A
            fun _ => OracleComp.pure ()).trace (PermQuery.answer σ)))} : ℝ) /
        (Fintype.card F ^ 12).factorial ≤
      permSlack (Fintype.card F ^ 12) (Q + 2) * (((Q + 2 : ℕ) : ℝ) * (1 / Fintype.card F)) +
        ((Duplex.spongeError 1 0 (Fintype.card F ^ 8) (Fintype.card F ^ 4) (Q + 2) : ℚ) : ℝ) := by
  have bound := compiled_joint_composed (twoRounds F) (twoRoundsCodec F)
    (twoRounds_positive F) (twoRounds_runs F)
    (by decide : 0 < 8) (mem_singleton_self tag) (fun a => a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0)
    (twoRounds_avoids F) (twoRounds_density F) (by positivity) (δ := 0) hA
    (post := fun _ => OracleComp.pure ()) (Pq := 0) (fun _ => .pure () 0)
    (by rw [calls_twoRounds]; exact hQ) hC (ZeroAmong F (Q + 2)) le_rfl
    (fun X _ _ => by
      refine le_of_eq ?_
      have never : ∀ σ : Perm (Block F 8 4),
          Interaction.prob (PermQuery.answer σ) (X.erase [])
            (fun tr y => (∀ a, y.2 = some a → a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0) ∧
              Simulated {tag} tag
                (fun b : (List F × Option (Result F)) × Unit => b.1.2) (ZeroAmong F (Q + 2))
                (known [] tr) y.1 y.2) = 0 := fun σ =>
        Interaction.prob_eq_zero _ _ fun tr y both => by
          obtain ⟨inside, ⟨a, result, verdict⟩, ⟨-, a', verdict', zero⟩, -⟩ := both
          obtain rfl : a = a' := Option.some.inj (verdict.symm.trans verdict')
          obtain ⟨first, last⟩ := inside a result
          exact zero.elim first last
      rw [Interaction.share, Finset.sum_congr rfl fun σ _ => never σ, Finset.sum_const_zero,
        zero_div])
  rw [calls_twoRounds, card_block] at bound
  simpa using bound

/-- One call of the permutation at the zero rate and the capacity `root`. -/
def rootCall (root : Fin 4 → F) : BlockComp F 8 4 (Block F 8 4) :=
  .query (0, root) .pure

omit [Fintype F] in
theorem rootCall_offTag [DecidableEq F] {tag root : Fin 4 → F} (hne : root ≠ tag) :
    OffTag {tag, root} tag (rootCall F root) := by
  intro O p hp
  obtain rfl : p = ((0, root), O (0, root)) := List.mem_singleton.mp hp
  exact ⟨[], mem_insert_of_mem (mem_singleton_self root), hne⟩

open Classical in
/-- **The bound at two rounds with a check on the same permutation.** For every adversary of at
most `Q` permutation queries, the share of the permutations on which the compiled verifier
accepts with a zero challenge, followed by one call of the permutation from another root, is at
most `permSlack |F|^12 (Q + 3) · (Q + 3)/|F|` plus the capacity collisions of `Q + 3` queries
with two roots. -/
theorem twoRounds_checked [DecidableEq F] {tag root : Fin 4 → F} (hne : root ≠ tag)
    (A : OracleComp (PermQuery (Block F 8 4)) (Block F 8 4) (List F)) (Q : ℕ)
    (hA : A.QueryBound Q) (hQ : Q + 2 + 1 ≤ Fintype.card F ^ 8) (hC : 2 ≤ Fintype.card F ^ 4) :
    (#{σ : Perm (Block F 8 4) |
        ((compiledThen (twoRounds F) tag (twoRoundsCodec F) A
          fun _ => (rootCall F root).mapQuery Sum.inl).run (PermQuery.answer σ)).1.2.isSome ∧
        ∃ a, ((compiledThen (twoRounds F) tag (twoRoundsCodec F) A
          fun _ => (rootCall F root).mapQuery Sum.inl).run (PermQuery.answer σ)).1.2 = some a ∧
          (a.2.1 = 0 ∨ a.2.2.2 = 0)} : ℝ) /
        (Fintype.card F ^ 12).factorial ≤
      permSlack (Fintype.card F ^ 12) (Q + 2 + 1) *
          (((Q + 2 + 1 : ℕ) : ℝ) * (1 / Fintype.card F)) +
        ((Duplex.spongeError 2 0 (Fintype.card F ^ 8) (Fintype.card F ^ 4) (Q + 2 + 1) : ℚ) :
          ℝ) := by
  have bound := compiled_joint_checked (twoRounds F) (twoRoundsCodec F)
    (twoRounds_positive F) (twoRounds_runs F)
    (by decide : 0 < 8) (mem_insert_self tag {root}) (fun a => a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0)
    (twoRounds_avoids F) (twoRounds_density F) (by positivity) (δ := 0) hA
    (chk := fun _ => rootCall F root) (Pq := 1)
    (fun _ => .query (Q := 0) fun u => .pure u 0) (fun _ => rootCall_offTag F hne)
    (by rw [calls_twoRounds]; exact hQ) hC
    (fun out => ∃ a, out.1.2 = some a ∧ (a.2.1 = 0 ∨ a.2.2.2 = 0)) le_rfl
    (fun X _ _ => by
      refine le_of_eq ?_
      have never : ∀ σ : Perm (Block F 8 4),
          Interaction.prob (PermQuery.answer σ) (X.erase [])
            (fun _ y => (∀ a, y.2 = some a → a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0) ∧
              (∃ a, y.2 = some a ∧ y.1.1.1.2 = some a) ∧
              (∃ a, y.1.1.1.2 = some a ∧ (a.2.1 = 0 ∨ a.2.2.2 = 0)) ∧
              (rootCall F root).run σ = y.1.1.2) = 0 := fun σ =>
        Interaction.prob_eq_zero _ _ fun tr y both => by
          obtain ⟨inside, ⟨a, result, verdict⟩, ⟨a', verdict', zero⟩, -⟩ := both
          obtain rfl : a = a' := Option.some.inj (verdict.symm.trans verdict')
          obtain ⟨first, last⟩ := inside a result
          exact zero.elim first last
      rw [Interaction.share, Finset.sum_congr rfl fun σ _ => never σ, Finset.sum_const_zero,
        zero_div])
  have two : #({tag, root} : Finset (Fin 4 → F)) = 2 := card_pair (Ne.symm hne)
  rw [calls_twoRounds, card_block, two] at bound
  simpa using bound

/-- One call of the permutation from the capacity `root` with the element `a` in its rate. -/
def auxCall (root : Fin 4 → F) (a : F) : BlockComp F 8 4 (Block F 8 4) :=
  .query (fun _ => a, root) .pure

omit [Field F] [Fintype F] in
theorem auxCall_offTag [DecidableEq F] {tag root : Fin 4 → F} (hne : root ≠ tag) (a : F) :
    OffTag {tag, root} tag (auxCall F root a) := by
  intro O p hp
  obtain rfl : p = ((fun _ => a, root), O (fun _ => a, root)) := List.mem_singleton.mp hp
  exact ⟨[], mem_insert_of_mem (mem_singleton_self root), hne⟩

open Classical in
/-- **The bound at two rounds with a check of the adversary's element.** For every adversary of
at most `Q` permutation queries that returns a proof and an element, the share of the
permutations on which the compiled verifier accepts with a zero challenge, and the call from
another root with the element in its rate returns the element in its first rate position, is at
most `permSlack |F|^12 (Q + 3) · (Q + 3)/|F|` plus the capacity collisions of `Q + 3` queries
with two roots. -/
theorem twoRounds_aux_checked [DecidableEq F] {tag root : Fin 4 → F} (hne : root ≠ tag)
    (A : OracleComp (PermQuery (Block F 8 4)) (Block F 8 4) (List F × F)) (Q : ℕ)
    (hA : A.QueryBound Q) (hQ : Q + 2 + 1 ≤ Fintype.card F ^ 8) (hC : 2 ≤ Fintype.card F ^ 4) :
    (#{σ : Perm (Block F 8 4) |
        ((compiledAux (twoRounds F) tag (twoRoundsCodec F) A
          fun x => auxCall F root x.1.2).run (PermQuery.answer σ)).1.2.isSome ∧
        ((compiledAux (twoRounds F) tag (twoRoundsCodec F) A
          fun x => auxCall F root x.1.2).run (PermQuery.answer σ)).2.1 0 =
          ((compiledAux (twoRounds F) tag (twoRoundsCodec F) A
            fun x => auxCall F root x.1.2).run (PermQuery.answer σ)).1.1.2 ∧
        ∃ a, ((compiledAux (twoRounds F) tag (twoRoundsCodec F) A
          fun x => auxCall F root x.1.2).run (PermQuery.answer σ)).1.2 = some a ∧
          (a.2.1 = 0 ∨ a.2.2.2 = 0)} : ℝ) /
        (Fintype.card F ^ 12).factorial ≤
      permSlack (Fintype.card F ^ 12) (Q + 2 + 1) *
          (((Q + 2 + 1 : ℕ) : ℝ) * (1 / Fintype.card F)) +
        ((Duplex.spongeError 2 0 (Fintype.card F ^ 8) (Fintype.card F ^ 4) (Q + 2 + 1) : ℚ) :
          ℝ) := by
  have bound := compiled_aux_checked (twoRounds F) (twoRoundsCodec F)
    (twoRounds_positive F) (twoRounds_runs F)
    (by decide : 0 < 8) (mem_insert_self tag {root}) (fun a => a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0)
    (twoRounds_avoids F) (twoRounds_density F) (by positivity) (δ := 0) hA
    (chk := fun x => auxCall F root x.1.2) (Pq := 1)
    (fun _ => .query (Q := 0) fun u => .pure u 0) (fun x => auxCall_offTag F hne x.1.2)
    (by rw [calls_twoRounds]; exact hQ) hC
    (fun out => out.2.1 0 = out.1.1.2 ∧ ∃ a, out.1.2 = some a ∧ (a.2.1 = 0 ∨ a.2.2.2 = 0)) le_rfl
    (fun X _ _ => by
      refine le_of_eq ?_
      have never : ∀ σ : Perm (Block F 8 4),
          Interaction.prob (PermQuery.answer σ) (X.erase [])
            (fun _ y => (∀ a, y.2 = some a → a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0) ∧
              (∃ a, y.2 = some a ∧ y.1.1.1.2 = some a) ∧
              (y.1.1.2.1 0 = y.1.1.1.1.2 ∧
                ∃ a, y.1.1.1.2 = some a ∧ (a.2.1 = 0 ∨ a.2.2.2 = 0)) ∧
              (auxCall F root y.1.1.1.1.2).run σ = y.1.1.2) = 0 := fun σ =>
        Interaction.prob_eq_zero _ _ fun tr y both => by
          obtain ⟨inside, ⟨a, result, verdict⟩, ⟨-, a', verdict', zero⟩, -⟩ := both
          obtain rfl : a = a' := Option.some.inj (verdict.symm.trans verdict')
          obtain ⟨first, last⟩ := inside a result
          exact zero.elim first last
      rw [Interaction.share, Finset.sum_congr rfl fun σ _ => never σ, Finset.sum_const_zero,
        zero_div])
  have two : #({tag, root} : Finset (Fin 4 → F)) = 2 := card_pair (Ne.symm hne)
  rw [calls_twoRounds, card_block, two] at bound
  simpa using bound

end ProtogaLattice.Tests.GameCompileJoint

#audit_axioms ProtogaLattice.Tests.GameCompileJoint.twoRounds_joint
#audit_axioms ProtogaLattice.Tests.GameCompileJoint.rootCall_offTag
#audit_axioms ProtogaLattice.Tests.GameCompileJoint.twoRounds_checked
#audit_axioms ProtogaLattice.Compression.Game.Interaction.prob_mono_answered
#audit_axioms ProtogaLattice.Compression.Game.Interaction.share_mono_answered
#audit_axioms ProtogaLattice.Compression.Game.OffTag.pure
#audit_axioms ProtogaLattice.Compression.Game.OffTag.bind
#audit_axioms ProtogaLattice.Compression.Game.OffTag.run
#audit_axioms ProtogaLattice.Compression.Game.run_eq_of_offTag
#audit_axioms ProtogaLattice.Compression.Game.compiled_joint_checked
#audit_axioms ProtogaLattice.Tests.GameCompileJoint.auxCall_offTag
#audit_axioms ProtogaLattice.Tests.GameCompileJoint.twoRounds_aux_checked
#audit_axioms ProtogaLattice.Compression.Game.run_compiledAux
#audit_axioms ProtogaLattice.Compression.Game.trace_compiledAux
#audit_axioms ProtogaLattice.Compression.Game.compiledAux_queryBound
#audit_axioms ProtogaLattice.Compression.Game.compiledAux_plays
#audit_axioms ProtogaLattice.Compression.Game.compiled_aux_checked
#audit_axioms ProtogaLattice.Compression.Game.pendValue_le_of_le
#audit_axioms ProtogaLattice.Compression.Game.expect_pendValue_le_of_expect
#audit_axioms ProtogaLattice.Compression.Game.Restorer.AtMost.mono
#audit_axioms ProtogaLattice.Compression.Game.restorerScore_nonneg
#audit_axioms ProtogaLattice.Compression.Game.restorerScore_le_one
#audit_axioms ProtogaLattice.Compression.Game.bddAbove_restorerScore
#audit_axioms ProtogaLattice.Compression.Game.jointValue_nonneg
#audit_axioms ProtogaLattice.Compression.Game.jointValue_le_one
#audit_axioms ProtogaLattice.Compression.Game.restorerScore_le_jointValue
#audit_axioms ProtogaLattice.Compression.Game.jointValue_le_of_forall
#audit_axioms ProtogaLattice.Compression.Game.jointValue_mono
#audit_axioms ProtogaLattice.Compression.Game.mem_drawn_log
#audit_axioms ProtogaLattice.Compression.Game.prob_erase_congr
#audit_axioms ProtogaLattice.Compression.Game.jointValue_congr
#audit_axioms ProtogaLattice.Compression.Game.nonempty_restorer_within
#audit_axioms ProtogaLattice.Compression.Game.exists_near_jointValue
#audit_axioms ProtogaLattice.Compression.Game.expect_jointValue_draw_le
#audit_axioms ProtogaLattice.Compression.Game.one_le_jointValue
#audit_axioms ProtogaLattice.Compression.Game.agreeing_reveal
#audit_axioms ProtogaLattice.Compression.Game.card_agreeing_le_mul
#audit_axioms ProtogaLattice.Compression.Game.expect_jointValue_query_le
#audit_axioms ProtogaLattice.Compression.Game.Site.chain
#audit_axioms ProtogaLattice.Compression.Game.JointInv.again
#audit_axioms ProtogaLattice.Compression.Game.joint_fresh
#audit_axioms ProtogaLattice.Compression.Game.card_fails_le_jointValue
#audit_axioms ProtogaLattice.Compression.Game.run_compiledThen
#audit_axioms ProtogaLattice.Compression.Game.trace_compiledThen
#audit_axioms ProtogaLattice.Compression.Game.compiledThen_queryBound
#audit_axioms ProtogaLattice.Compression.Game.compiledThen_plays
#audit_axioms ProtogaLattice.Compression.Game.compiled_le_jointValue
#audit_axioms ProtogaLattice.Compression.Game.compiled_le_restorers
#audit_axioms ProtogaLattice.Compression.Game.Restorer.share_le_add
#audit_axioms ProtogaLattice.Compression.Game.compiled_joint_composed
