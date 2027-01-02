import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Sound
import tests.Meta.AxiomAudit

/-!
# The compile theorem at rate 8 and capacity 4

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.
`Game.compiled_le_density` and `Game.compiled_le_density_closed`
(`Proofs.Transcript.Duplex.GameCompile.Sound`) at the sponge shape of v1, rate 8 and capacity 4,
over any finite field, for a game of two rounds and every adversary of `Q` permutation queries.

* `twoRounds`: the prover sends two elements, the verifier draws one, the prover sends one more
  and the verifier draws again. Zero is the bad challenge of each draw.
* `twoRoundsCodec`: the messages are encoded as themselves, and each challenge is the first
  squeezed element. `calls_twoRounds`: the verifier calls the permutation twice.
* `twoRounds_bound`: the share of the permutations on which the verifier accepts with a zero
  challenge is at most `permSlack · (Q + 2)/|F|` plus the capacity collisions.
  `twoRounds_bound_closed`: the same with `1/(1 − (Q + 2)²/|F|^12)` for the slack.
* `pairDraw`, `pairDraw_bound`: a message and then two challenges with no message between them,
  which one permutation answer holds. The verifier calls once, and the bound charges two
  restorations a call.
* `side_conditions`: the hypotheses on `Q` hold at `|F| = 2^64 − 59` for `Q ≤ 2^64`.
-/

namespace ProtogaLattice.Tests.GameCompileRate8

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game

section

variable (F : Type) [Field F] [Fintype F]

omit [Field F] [Fintype F] in
/-- Reading one coordinate of a vector is regular. -/
theorem regular_eval {n : ℕ} (i : Fin n) : Regular fun w : Fin n → F => w i := by
  intro a b
  refine Nat.card_congr ⟨fun w => ⟨Function.update w.1 i b, by simp⟩,
    fun w => ⟨Function.update w.1 i a, by simp⟩, fun w => ?_, fun w => ?_⟩
  · obtain ⟨w, rfl⟩ := w
    simp
  · obtain ⟨w, rfl⟩ := w
    simp

/-- The result of the game: the two messages and the two challenges. -/
abbrev Result := (F × F) × F × F × F

/-- The second challenge. -/
def lastDraw (m : F × F) (x m' : F) : Game (Result F) :=
  .draw F {0} fun y => .pure (m, x, m', y)

/-- The second message, then the second challenge. -/
def secondRound (m : F × F) (x : F) : Game (Result F) :=
  .recv F fun m' => lastDraw F m x m'

/-- The first challenge, then the second round. -/
def firstDraw (m : F × F) : Game (Result F) :=
  .draw F {0} fun x => secondRound F m x

/-- Two rounds: a message of two elements, a challenge, a message of one element, a challenge. -/
def twoRounds : Game (Result F) :=
  .recv (F × F) fun m => firstDraw F m

/-- The codec of the second challenge: the first squeezed element. -/
def lastDrawCodec (m : F × F) (x m' : F) : Codec F (lastDraw F m x m') :=
  show (l : ℕ) × {dec : (Fin l → F) → F // Regular dec} ×
      (∀ y, Codec F (Game.pure (m, x, m', y))) from
    ⟨1, ⟨fun w => w 0, regular_eval F 0⟩, fun _ => ()⟩

/-- The codec of the second round: the message is one element. -/
def secondRoundCodec (m : F × F) (x : F) : Codec F (secondRound F m x) :=
  show (l : ℕ) × {enc : F → Fin l → F // Function.Injective enc} ×
      (∀ m', Codec F (lastDraw F m x m')) from
    ⟨1, ⟨fun m' _ => m', fun _ _ same => congrFun same 0⟩, lastDrawCodec F m x⟩

/-- The codec of the first challenge: the first squeezed element. -/
def firstDrawCodec (m : F × F) : Codec F (firstDraw F m) :=
  show (l : ℕ) × {dec : (Fin l → F) → F // Regular dec} ×
      (∀ x, Codec F (secondRound F m x)) from
    ⟨1, ⟨fun w => w 0, regular_eval F 0⟩, secondRoundCodec F m⟩

/-- The codec of the game: the first message is two elements. -/
def twoRoundsCodec : Codec F (twoRounds F) :=
  show (l : ℕ) × {enc : F × F → Fin l → F // Function.Injective enc} ×
      (∀ m, Codec F (firstDraw F m)) from
    ⟨2, ⟨fun m => ![m.1, m.2], fun a b same =>
      Prod.ext (by simpa using congrFun same 0) (by simpa using congrFun same 1)⟩,
      firstDrawCodec F⟩

theorem twoRounds_positive : Codec.Positive (twoRounds F) (twoRoundsCodec F) :=
  fun _ => ⟨Nat.one_pos, fun _ _ => ⟨Nat.one_pos, fun _ => trivial⟩⟩

theorem twoRounds_runs : RunsLe 1 (twoRounds F) 0 :=
  fun _ => ⟨Nat.one_pos, fun _ _ => ⟨Nat.one_pos, fun _ => trivial⟩⟩

theorem calls_twoRounds : calls (twoRounds F) (twoRoundsCodec F) 8 = 2 := by
  simp [calls, Codec.callsFrom, twoRounds, twoRoundsCodec, firstDraw, firstDrawCodec, secondRound,
    secondRoundCodec, lastDraw, lastDrawCodec, ciSup_const, Duplex.absorbCalls,
    Duplex.squeezeCalls, Duplex.succPos]

theorem twoRounds_avoids : (twoRounds F).Avoids fun a => a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0 :=
  fun _ x hx _ y hy => ⟨by simpa using hx, by simpa using hy⟩

theorem twoRounds_density : (twoRounds F).DensityLe (1 / Fintype.card F) :=
  fun _ => ⟨by simp, fun _ _ => ⟨by simp, fun _ => trivial⟩⟩

omit [Field F] in
theorem card_block : Fintype.card (Block F 8 4) = Fintype.card F ^ 12 := by
  simp [Fintype.card_prod, ← pow_add]

open Classical in
/-- **Two rounds at rate 8 and capacity 4.** For every adversary of at most `Q` permutation
queries, the share of the permutations on which the compiled verifier accepts with a zero
challenge is at most `permSlack |F|^12 (Q + 2) · (Q + 2)/|F|` plus the capacity collisions of
`Q + 2` queries. -/
theorem twoRounds_bound [DecidableEq F] (tag : Fin 4 → F)
    (A : OracleComp (PermQuery (Block F 8 4)) (Block F 8 4) (List F)) (Q : ℕ)
    (hA : A.QueryBound Q) (hQ : Q + 2 ≤ Fintype.card F ^ 8) (hC : 2 ≤ Fintype.card F ^ 4) :
    (#{σ : Perm (Block F 8 4) | CompiledFails (twoRounds F) tag (twoRoundsCodec F)
        (fun a => ¬ (a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0)) A σ} : ℝ) /
      (Fintype.card F ^ 12).factorial ≤
      permSlack (Fintype.card F ^ 12) (Q + 2) * (((Q + 2 : ℕ) : ℝ) * (1 / Fintype.card F)) +
        ((Duplex.spongeError 1 0 (Fintype.card F ^ 8) (Fintype.card F ^ 4) (Q + 2) : ℚ) : ℝ) := by
  have bound := compiled_le_density (twoRounds F) (twoRoundsCodec F)
    (twoRounds_positive F) (twoRounds_runs F)
    (by decide : 0 < 8) (mem_singleton_self tag) (fun a => a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0)
    (twoRounds_avoids F) (twoRounds_density F) (by positivity) hA
    (by rw [calls_twoRounds]; exact hQ) hC
  rw [calls_twoRounds, card_block] at bound
  simpa using bound

open Classical in
/-- **The same bound in closed form.** With `(Q + 2)² < |F|^12`, the share is at most
`(Q + 2)/|F| / (1 − (Q + 2)²/|F|^12)` plus the capacity collisions. -/
theorem twoRounds_bound_closed [DecidableEq F] (tag : Fin 4 → F)
    (A : OracleComp (PermQuery (Block F 8 4)) (Block F 8 4) (List F)) (Q : ℕ)
    (hA : A.QueryBound Q) (hQ : Q + 2 ≤ Fintype.card F ^ 8) (hC : 2 ≤ Fintype.card F ^ 4)
    (hsq : (Q + 2) ^ 2 < Fintype.card F ^ 12) :
    (#{σ : Perm (Block F 8 4) | CompiledFails (twoRounds F) tag (twoRoundsCodec F)
        (fun a => ¬ (a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0)) A σ} : ℝ) /
      (Fintype.card F ^ 12).factorial ≤
      ((Q + 2 : ℕ) : ℝ) * (1 / Fintype.card F) /
          (1 - ((Q + 2 : ℕ) : ℝ) ^ 2 / (Fintype.card F ^ 12 : ℕ)) +
        ((Duplex.spongeError 1 0 (Fintype.card F ^ 8) (Fintype.card F ^ 4) (Q + 2) : ℚ) : ℝ) := by
  have bound := compiled_le_density_closed (twoRounds F) (twoRoundsCodec F)
    (twoRounds_positive F) (twoRounds_runs F)
    (by decide : 0 < 8) (mem_singleton_self tag) (fun a => a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0)
    (twoRounds_avoids F) (twoRounds_density F) (by positivity) hA
    (by rw [calls_twoRounds]; exact hQ) hC (by rw [calls_twoRounds, card_block]; exact hsq)
  rw [calls_twoRounds, card_block] at bound
  simpa using bound

/-- The second of two challenges with no message between them. -/
def pairSecond (m : F × F) (x : F) : Game ((F × F) × F × F) :=
  .draw F {0} fun y => .pure (m, x, y)

/-- The first of two challenges with no message between them. -/
def pairFirst (m : F × F) : Game ((F × F) × F × F) :=
  .draw F {0} fun x => pairSecond F m x

/-- A message of two elements, then two challenges that one permutation answer holds. -/
def pairDraw : Game ((F × F) × F × F) :=
  .recv (F × F) fun m => pairFirst F m

/-- The codec of the second challenge: the next squeezed element. -/
def pairSecondCodec (m : F × F) (x : F) : Codec F (pairSecond F m x) :=
  show (l : ℕ) × {dec : (Fin l → F) → F // Regular dec} × (∀ y, Codec F (Game.pure (m, x, y))) from
    ⟨1, ⟨fun w => w 0, regular_eval F 0⟩, fun _ => ()⟩

/-- The codec of the first challenge: the first squeezed element. -/
def pairFirstCodec (m : F × F) : Codec F (pairFirst F m) :=
  show (l : ℕ) × {dec : (Fin l → F) → F // Regular dec} × (∀ x, Codec F (pairSecond F m x)) from
    ⟨1, ⟨fun w => w 0, regular_eval F 0⟩, pairSecondCodec F m⟩

/-- The codec of the game: the message is two elements. -/
def pairDrawCodec : Codec F (pairDraw F) :=
  show (l : ℕ) × {enc : F × F → Fin l → F // Function.Injective enc} ×
      (∀ m, Codec F (pairFirst F m)) from
    ⟨2, ⟨fun m => ![m.1, m.2], fun a b same =>
      Prod.ext (by simpa using congrFun same 0) (by simpa using congrFun same 1)⟩,
      pairFirstCodec F⟩

theorem pairDraw_positive : Codec.Positive (pairDraw F) (pairDrawCodec F) :=
  fun _ => ⟨Nat.one_pos, fun _ => ⟨Nat.one_pos, fun _ => trivial⟩⟩

theorem pairDraw_runs : RunsLe 2 (pairDraw F) 0 :=
  fun _ => ⟨Nat.zero_lt_two, fun _ => ⟨Nat.one_lt_two, fun _ => trivial⟩⟩

theorem calls_pairDraw : calls (pairDraw F) (pairDrawCodec F) 8 = 1 := by
  simp [calls, Codec.callsFrom, pairDraw, pairDrawCodec, pairFirst, pairFirstCodec, pairSecond,
    pairSecondCodec, ciSup_const, Duplex.absorbCalls, Duplex.squeezeCalls, Duplex.succPos]

theorem pairDraw_avoids : (pairDraw F).Avoids fun a => a.2.1 ≠ 0 ∧ a.2.2 ≠ 0 :=
  fun _ x hx y hy => ⟨by simpa using hx, by simpa using hy⟩

theorem pairDraw_density : (pairDraw F).DensityLe (1 / Fintype.card F) :=
  fun _ => ⟨by simp, fun _ => ⟨by simp, fun _ => trivial⟩⟩

open Classical in
/-- **Two challenges in one answer at rate 8 and capacity 4.** The verifier calls the permutation
once and reads both challenges from the answer. For every adversary of at most `Q` permutation
queries, the share of the permutations on which it accepts with a zero challenge is at most
`2 (Q + 1)/|F| / (1 − (Q + 1)²/|F|^12)` plus the capacity collisions: two restorations a call. -/
theorem pairDraw_bound [DecidableEq F] (tag : Fin 4 → F)
    (A : OracleComp (PermQuery (Block F 8 4)) (Block F 8 4) (List F)) (Q : ℕ)
    (hA : A.QueryBound Q) (hQ : Q + 1 ≤ Fintype.card F ^ 8) (hC : 2 ≤ Fintype.card F ^ 4)
    (hsq : (Q + 1) ^ 2 < Fintype.card F ^ 12) :
    (#{σ : Perm (Block F 8 4) | CompiledFails (pairDraw F) tag (pairDrawCodec F)
        (fun a => ¬ (a.2.1 ≠ 0 ∧ a.2.2 ≠ 0)) A σ} : ℝ) /
      (Fintype.card F ^ 12).factorial ≤
      ((2 * (Q + 1) : ℕ) : ℝ) * (1 / Fintype.card F) /
          (1 - ((Q + 1 : ℕ) : ℝ) ^ 2 / (Fintype.card F ^ 12 : ℕ)) +
        ((Duplex.spongeError 1 0 (Fintype.card F ^ 8) (Fintype.card F ^ 4) (Q + 1) : ℚ) : ℝ) := by
  have bound := compiled_le_density_closed (pairDraw F) (pairDrawCodec F) (pairDraw_positive F)
    (pairDraw_runs F) (by decide : 0 < 8) (mem_singleton_self tag)
    (fun a => a.2.1 ≠ 0 ∧ a.2.2 ≠ 0) (pairDraw_avoids F) (pairDraw_density F) (by positivity) hA
    (by rw [calls_pairDraw]; exact hQ) hC (by rw [calls_pairDraw, card_block]; exact hsq)
  rw [calls_pairDraw, card_block] at bound
  simpa using bound

end

/-- The hypotheses on the query count at a field of `2^64 − 59` elements and `Q ≤ 2^64`. -/
theorem side_conditions (Q : ℕ) (hQ : Q ≤ 2 ^ 64) :
    Q + 2 ≤ (2 ^ 64 - 59) ^ 8 ∧ 2 ≤ (2 ^ 64 - 59) ^ 4 ∧ (Q + 2) ^ 2 < (2 ^ 64 - 59) ^ 12 := by
  refine ⟨?_, by norm_num, ?_⟩
  · calc Q + 2 ≤ 2 ^ 64 + 2 := by omega
      _ ≤ (2 ^ 64 - 59) ^ 8 := by norm_num
  · calc (Q + 2) ^ 2 ≤ (2 ^ 64 + 2) ^ 2 := Nat.pow_le_pow_left (by omega) 2
      _ < (2 ^ 64 - 59) ^ 12 := by norm_num

#audit_axioms ProtogaLattice.Tests.GameCompileRate8.regular_eval
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.twoRounds_positive
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.twoRounds_runs
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.calls_twoRounds
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.twoRounds_avoids
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.twoRounds_density
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.card_block
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.twoRounds_bound
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.twoRounds_bound_closed
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.pairDraw_positive
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.pairDraw_runs
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.calls_pairDraw
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.pairDraw_avoids
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.pairDraw_density
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.pairDraw_bound
#audit_axioms ProtogaLattice.Tests.GameCompileRate8.side_conditions

end ProtogaLattice.Tests.GameCompileRate8
