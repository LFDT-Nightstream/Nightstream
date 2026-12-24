import ProtogaLattice.Implementation.Circuits.Gadgets.Ternary
import tests.Meta.AxiomAudit

/-!
# Variant R's sponge, path and position gadgets, counted

Decision record: `paper/decisions/DR-041-refresh-certificate.md`. The gadgets of
`Implementation.Circuits.Gadgets.SpongeGen`, `TreePath` and `Ternary` at the sizes of the refresh
circuit that verifies one accumulation certificate: both trees of arity 3 with digests of 4
elements and height 16, 65 fresh words a leaf of the fresh tree, one element of the challenge
field a leaf of an accumulator's tree, positions of 25 bits, and 132 queries.

* `rPathCalls`: a path of the fresh tree is 22 permutation calls and a path of an accumulator's
  tree 17. `rFreshPath_sized`, `rAccPath_sized`: 3,492 and 2,742 columns.
* `rPosition_sized`: a position is 114 columns and 132 rows. `rPosition_fits`,
  `rPosition_sound`, `rPosition_complete`: the hypotheses of the position's soundness and
  completeness hold at 25 bits and height 16.
* `rFreshOpen_sized`, `rQueryColumns`: an opening of the fresh tree with its position is 3,606
  columns, one query on both trees with one position 6,348, and 132 queries 837,936.
* `rSqueezeBlocks`: a head squeeze of 6,532 elements is 545 calls, one of 6,792 is 566, the mid
  squeeze of 164 is 14 and a round challenge of 4 is 1. `rHead_sized`: the transcript up to a
  head squeeze of 6,532 elements after `n` absorbed ones is `150 · (⌊(n − 1)/12⌋ + 545)`
  columns.
-/

namespace ProtogaLattice.Tests.RGadgetCounts

open ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.Duplex ProtogaLattice.Exec
  ProtogaLattice.Exec.Circuit ProtogaLattice.Protocols.HashAccumulation

local notation "Q" => ProtogaLattice.Params.v1Modulus

/-- The fresh tree of variant R: arity 3, 65 fresh words a leaf, digests of 4 elements. -/
abbrev rFresh (leafRoot nodeRoot : Fin 4 → ZMod Q) : SpongeTree (ZMod Q) 4 :=
  ⟨3, 65, 4, leafRoot, nodeRoot⟩

/-- An accumulator's tree of variant R: arity 3, one element of the challenge field a leaf. -/
abbrev rAcc (leafRoot nodeRoot : Fin 4 → ZMod Q) : SpongeTree (ZMod Q) 4 :=
  ⟨3, 4, 4, leafRoot, nodeRoot⟩

theorem hashCalls_twelve (n d : ℕ) : hashCalls 12 n d = (n - 1) / 12 + (d + 11) / 12 :=
  hashCalls_eq (by norm_num) n d

variable (leafRoot nodeRoot : Fin 4 → ZMod Q)

/-- At height 16 a path of the fresh tree is 22 permutation calls, 6 for the leaf, and a path of
an accumulator's tree 17. -/
theorem rPathCalls :
    (rFresh leafRoot nodeRoot).pathCalls 12 16 = 22 ∧
      (rAcc leafRoot nodeRoot).pathCalls 12 16 = 17 := by
  simp only [SpongeTree.pathCalls, hashCalls_twelve]
  norm_num

/-- A path check of the fresh tree at height 16: 3,492 columns and 3,496 rows. -/
theorem rFreshPath_sized (root : Fin 4 → Lin Q) (leaf : Fin 65 → Lin Q)
    (path : List (PathStep Q 3 4)) (h : path.length = 16) :
    (pathFC (rFresh leafRoot nodeRoot) root leaf path).Sized 3492 3496 :=
  (pathFC_sized (rFresh leafRoot nodeRoot) root leaf path).congr
    (by rw [h, (rPathCalls leafRoot nodeRoot).1]; rfl)
    (by rw [h, (rPathCalls leafRoot nodeRoot).1]; rfl)

/-- A path check of an accumulator's tree at height 16: 2,742 columns and 2,746 rows. -/
theorem rAccPath_sized (root : Fin 4 → Lin Q) (leaf : Fin 4 → Lin Q)
    (path : List (PathStep Q 3 4)) (h : path.length = 16) :
    (pathFC (rAcc leafRoot nodeRoot) root leaf path).Sized 2742 2746 :=
  (pathFC_sized (rAcc leafRoot nodeRoot) root leaf path).congr
    (by rw [h, (rPathCalls leafRoot nodeRoot).2]; rfl)
    (by rw [h, (rPathCalls leafRoot nodeRoot).2]; rfl)

theorem rArity : 0 < 3 ∧ 2 * 3 ≤ Q := by
  rw [Q_val]
  norm_num

/-- Positions of 25 bits fit the canonical 64, the digits of height 16 are unique below `q`, and
a tree of arity 3 and height 16 has a leaf for each position. -/
theorem rPosition_fits : 25 ≤ 64 ∧ 3 ^ 16 < Q ∧ 2 ^ 25 ≤ 3 ^ 16 := by
  rw [Q_val]
  norm_num

/-- A tree of arity 3 and height 15 has fewer than `2^25` leaves, so 16 is the least height. -/
theorem rHeight_least : ¬ 2 ^ 25 ≤ 3 ^ 15 := by norm_num

/-- A position of 25 bits as 16 ternary digits: 114 columns and 132 rows. -/
theorem rPosition_sized (x : Lin Q) :
    (positionFC x 25 3 16 rArity.1 rArity.2).Sized 114 132 :=
  positionFC_sized x 25 3 16 rArity.1 rArity.2

/-- At variant R's sizes the position's rows mark the digits of the shift query the compiled
verifier reads from the squeezed element. -/
theorem rPosition_sound (x : Lin Q) {n : ℕ} (env : Env Q) (hx : x.DependsBelow n)
    (hrows : RowsHold env (rows ((positionFC x 25 3 16 rArity.1 rArity.2).main.ops n))) :
    ∃ pos : List (Fin 3),
      List.Forall₂ (fun e i => OneHot env e i)
          ((positionFC x 25 3 16 rArity.1 rArity.2).main.output n) pos ∧
        pos = digits 3 16 (binEquiv 25 ((binEquiv 25).symm
          (IndexDraw.position ZMod.val (2 ^ 25) (x.zval env)))) :=
  position_rows_sound x 25 3 16 rArity.1 rArity.2 env rPosition_fits.1 rPosition_fits.2.1 hx hrows

/-- At variant R's sizes the position's prover makes every row hold, from any assignment. -/
theorem rPosition_complete (x : Lin Q) {n : ℕ} (env : Env Q) (hx : x.DependsBelow n) :
    AgreesOutside env (fill ((positionFC x 25 3 16 rArity.1 rArity.2).main.ops n) env) n
        (width ((positionFC x 25 3 16 rArity.1 rArity.2).main.ops n)) ∧
      RowsHold (fill ((positionFC x 25 3 16 rArity.1 rArity.2).main.ops n) env)
        (rows ((positionFC x 25 3 16 rArity.1 rArity.2).main.ops n)) :=
  position_complete x 25 3 16 rArity.1 rArity.2 env rPosition_fits.1 rPosition_fits.2.2 hx

/-- An opening of the fresh tree with its position: 3,606 columns and 3,628 rows. -/
theorem rFreshOpen_sized (x : Lin Q) (root : Fin 4 → Lin Q) (leaf : Fin 65 → Lin Q)
    (kids : List (Fin 3 → Fin 4 → Lin Q)) (h : kids.length = 16) :
    (openFC (rFresh leafRoot nodeRoot) rArity.1 rArity.2 x 25 16 root leaf kids).Sized 3606 3628 :=
  (openFC_sized (rFresh leafRoot nodeRoot) rArity.1 rArity.2 x 25 16 root leaf kids h).congr
    (by rw [(rPathCalls leafRoot nodeRoot).1]; rfl) (by rw [(rPathCalls leafRoot nodeRoot).1]; rfl)

/-- The columns of one query: one position, a path of the fresh tree and a path of an
accumulator's tree. -/
def rQueryColumns : ℕ := 114 + 3492 + 2742

theorem rQueryColumns_eq : rQueryColumns = 6348 ∧ 132 * rQueryColumns = 837936 := by
  norm_num [rQueryColumns]

/-- The permutation calls of the transcript's squeezes: 545 for a head of 6,532 elements, 566 for
one of 6,792, 14 for the mid of 164, and 1 for a round challenge of 4. -/
theorem rSqueezeBlocks :
    hashCalls 12 0 6532 = 545 ∧ hashCalls 12 0 6792 = 566 ∧ hashCalls 12 0 164 = 14 ∧
      hashCalls 12 0 4 = 1 := by
  simp only [hashCalls_twelve]
  norm_num

/-- One absorb and one squeeze from a fresh sponge call the permutation as a hash does. -/
theorem calls_pair {F : Type} (xs : List F) (k : ℕ) :
    calls 12 [SpongeOp.absorb xs, SpongeOp.squeeze k] = hashCalls 12 xs.length k := by
  rw [calls, callsFrom, callsFrom, callsFrom, stepCalls, stepCalls, hashCalls]
  rfl

/-- The transcript up to a head squeeze of 6,532 elements, after `xs.length` absorbed ones:
`150` columns and rows for each of `⌊(n − 1)/12⌋ + 545` permutation calls. -/
theorem rHead_sized (root : Fin 4 → Lin Q) (xs : List (Lin Q)) :
    (transcriptFC root [.absorb xs, .squeeze 6532]).Sized
      (150 * ((xs.length - 1) / 12 + 545)) (150 * ((xs.length - 1) / 12 + 545)) := by
  have hc : calls 12 [SpongeOp.absorb xs, SpongeOp.squeeze 6532] =
      (xs.length - 1) / 12 + 545 := by
    rw [calls_pair, hashCalls_twelve]
  rw [← hc]
  exact transcriptFC_sized root _

end ProtogaLattice.Tests.RGadgetCounts

#audit_axioms ProtogaLattice.RoK.Duplex.mapState_addAt
#audit_axioms ProtogaLattice.RoK.Duplex.readAt_mapState
#audit_axioms ProtogaLattice.RoK.Duplex.mapState_init
#audit_axioms ProtogaLattice.RoK.Duplex.run_absorbOne_map
#audit_axioms ProtogaLattice.RoK.Duplex.foldl_absorbOne_map
#audit_axioms ProtogaLattice.RoK.Duplex.run_absorb_map
#audit_axioms ProtogaLattice.RoK.Duplex.run_squeezeOne_map
#audit_axioms ProtogaLattice.RoK.Duplex.run_squeeze_map
#audit_axioms ProtogaLattice.RoK.Duplex.run_hash_map
#audit_axioms ProtogaLattice.RoK.Duplex.run_hashVec_map
#audit_axioms ProtogaLattice.Exec.Duplex.transports_poseidonZ
#audit_axioms ProtogaLattice.Exec.Circuit.erase_opZ
#audit_axioms ProtogaLattice.Exec.Circuit.calls_opZ
#audit_axioms ProtogaLattice.Exec.Circuit.zState_init
#audit_axioms ProtogaLattice.Exec.Circuit.absorbFC_run
#audit_axioms ProtogaLattice.Exec.Circuit.squeezeFC_run
#audit_axioms ProtogaLattice.Exec.Circuit.hashFC_run
#audit_axioms ProtogaLattice.Exec.Circuit.init_stateDepends
#audit_axioms ProtogaLattice.Exec.Circuit.hashFC_assume
#audit_axioms ProtogaLattice.Exec.Circuit.hashFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.hashVecFC_run
#audit_axioms ProtogaLattice.Exec.Circuit.hashVecFC_assume
#audit_axioms ProtogaLattice.Exec.Circuit.hashVecFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.hashVecFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.transcriptFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.transcriptFC_sized_spec
#audit_axioms ProtogaLattice.Exec.Circuit.transcriptFC_assume
#audit_axioms ProtogaLattice.Exec.Circuit.transcriptFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.opsFC_run
#audit_axioms ProtogaLattice.Exec.Circuit.transcriptFC_run
#audit_axioms ProtogaLattice.Exec.Circuit.transcript_rows_sound
#audit_axioms ProtogaLattice.Exec.Circuit.transcript_complete
#audit_axioms ProtogaLattice.Exec.Circuit.hash_rows_run
#audit_axioms ProtogaLattice.Exec.Circuit.hash_rows_complete
#audit_axioms ProtogaLattice.Exec.Circuit.zval_capForms
#audit_axioms ProtogaLattice.Exec.Circuit.capForms_depends
#audit_axioms ProtogaLattice.Exec.Circuit.OneHot.congr
#audit_axioms ProtogaLattice.Exec.Circuit.selectCircuit_assume
#audit_axioms ProtogaLattice.Exec.Circuit.placeFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.placeFC_assume
#audit_axioms ProtogaLattice.Exec.Circuit.placeFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.placeFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.PathDepends.mono
#audit_axioms ProtogaLattice.Exec.Circuit.zPath_length
#audit_axioms ProtogaLattice.Exec.Circuit.zPath_map_fst
#audit_axioms ProtogaLattice.Exec.Circuit.oneHot_zip
#audit_axioms ProtogaLattice.Exec.Circuit.zPath_zip
#audit_axioms ProtogaLattice.Exec.Circuit.zOpen_congr
#audit_axioms ProtogaLattice.Exec.Circuit.path_congr
#audit_axioms ProtogaLattice.Exec.Circuit.pathDigestFC_run
#audit_axioms ProtogaLattice.Exec.Circuit.pathFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.pathDigestFC_assume
#audit_axioms ProtogaLattice.Exec.Circuit.pathDigestFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.pathFC_assume
#audit_axioms ProtogaLattice.Exec.Circuit.path_rows_sound
#audit_axioms ProtogaLattice.Exec.Circuit.pathFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.pathFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.pathFC_complete_openAt
#audit_axioms ProtogaLattice.Exec.Circuit.pathDigestFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.pathFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.eq_zero_of_wsum_one_eq_zero
#audit_axioms ProtogaLattice.Exec.Circuit.exists_mark_of_wsum_one
#audit_axioms ProtogaLattice.Exec.Circuit.wsum_mark
#audit_axioms ProtogaLattice.Exec.Circuit.hotExpr_eval
#audit_axioms ProtogaLattice.Exec.Circuit.rows_hot
#audit_axioms ProtogaLattice.Exec.Circuit.width_hot
#audit_axioms ProtogaLattice.Exec.Circuit.fill_hot
#audit_axioms ProtogaLattice.Exec.Circuit.fill_hot_mark
#audit_axioms ProtogaLattice.Exec.Circuit.hotForms_depends
#audit_axioms ProtogaLattice.Exec.Circuit.oneHot_hotForms
#audit_axioms ProtogaLattice.Exec.Circuit.hot_sound
#audit_axioms ProtogaLattice.Exec.Circuit.hotRows_depends
#audit_axioms ProtogaLattice.Exec.Circuit.hot_complete
#audit_axioms ProtogaLattice.Exec.Circuit.hotCircuit_sized
#audit_axioms ProtogaLattice.Exec.Circuit.residual_toZ
#audit_axioms ProtogaLattice.Exec.Circuit.digitsFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.residual_depends
#audit_axioms ProtogaLattice.Exec.Circuit.digitsFC_assume
#audit_axioms ProtogaLattice.Exec.Circuit.digitsFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.digitsFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.digitsFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.low_bits_val
#audit_axioms ProtogaLattice.Exec.Circuit.positionFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.positionFC_draw
#audit_axioms ProtogaLattice.Exec.Circuit.positionFC_assume
#audit_axioms ProtogaLattice.Exec.Circuit.positionFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.positionFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.position_rows_sound
#audit_axioms ProtogaLattice.Exec.Circuit.position_complete
#audit_axioms ProtogaLattice.Exec.Circuit.positionFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.openFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.openFC_assume
#audit_axioms ProtogaLattice.Exec.Circuit.openFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.openFC_sized
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.hashCalls_twelve
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rPathCalls
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rFreshPath_sized
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rAccPath_sized
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rArity
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rPosition_fits
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rHeight_least
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rPosition_sized
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rPosition_sound
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rPosition_complete
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rFreshOpen_sized
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rQueryColumns_eq
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rSqueezeBlocks
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.rHead_sized
#audit_axioms ProtogaLattice.Tests.RGadgetCounts.calls_pair
