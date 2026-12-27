import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseNonInteractive
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseOffTag
import tests.V1R.TwoSlotRDirectCloseAccEvery
import tests.V1R.TwoSlotRDirectCloseHonest
import tests.V1R.TwoSlotRTagSeparation
import tests.Compression.GameCompileNumbers
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the non-interactive direct close

Decision records: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, and
`paper/decisions/DR-045-direct-close-compression.md`, section 10.

`Proofs.IVC.Scheme.TwoSlotRDirectCloseNonInteractive` at the constructed setups of variant R:
the game `DirectCloseCoin.game` with handles of field elements, compiled over the duplex sponge
on the permutation of the hash trees, with rate 12 and capacity 4 over `q = 2^64 − 59`.

* `noninteractive_numbers`, `value_numbers`: the right sides at the deployed numbers.
* `rRegisterSetup_lengths`, `rRegisterSetup_wireLength`, `rAccSetup_lengths`,
  `rAccSetup_wireLength`: the lengths of the two setups' messages and of the proof string.
* `rRegisterSetup_bindsOn`: the register of `rRegisterSetup` binds on every function.
* `RDirectCloseNonInteractiveFor`, `V1RDirectCloseNonInteractive`,
  `V1RDirectCloseNonInteractiveTen`: **soundness before the first refresh**, for every
  adversary of `Qn` queries of one uniform permutation: at most
  `3/2^53 + 16/15 · collisionValue`.
* `RDirectCloseNonInteractiveAcc`, `V1RDirectCloseNonInteractiveAcc`,
  `V1RDirectCloseNonInteractiveAccTen`: **past the first refresh**, the bound with the named
  term `noRunValue`, and the game alone with the trees on Poseidon2, at most `1/2^52`.
* `RNonInteractiveComplete`, `RNonInteractiveAccComplete`, `HonestRunAccepted`,
  `V1RNonInteractiveComplete`, `V1RNonInteractiveHonestRun` and their `Ten` forms: **the honest
  proof string is accepted on every function**, for a claim that the clear final verifier
  accepts and for a run on the schedule.

Not proved. A number for `collisionValue` and for `noRunValue`: the first is a probability of
producing a collision of a fixed Poseidon2 sponge, and the second needs a register that binds
on every permutation, which `rAccSetup` is not. The handles name tables through maps fixed
before the permutation; a lattice commitment with a proof of opening in their place is not
compiled here. The step circuits of the soundness statements are the ideal ones.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive

open Finset Equiv ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.GameCompileNumbers
  ProtogaLattice.Tests.TwoSlotRTagSeparation
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.RoK.PermQuery
open ProtogaLattice.Params.TwoSlot (limit digitRange)

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The bound at the deployed numbers.** For `13 · N + 2 ≤ 2^64` queries and calls, at most
`2^10` roots, a slack of at most `1/(1 − N²/q^16)`, an extraction error `δ ≤ 2^−54` and a
collision term `c`, the right side of `DirectCloseCoin.handles_accepts_no_run_le` at density
`2^−119` is at most `3/2^53 + 16/15 · c`. -/
theorem noninteractive_numbers (N ρ : ℕ) (hN : 13 * N + 2 ≤ 2 ^ 64) (hρ : ρ ≤ 2 ^ 10)
    (slack δ c : ℝ)
    (hs : slack ≤ 1 / (1 - (N : ℝ) ^ 2 / (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ)))
    (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 2 ^ 54) (hc : 0 ≤ c) :
    slack * (((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) +
          (((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) + δ + c)) +
        ((Duplex.spongeError ρ 0 ((2 ^ 64 - 59) ^ 12) ((2 ^ 64 - 59) ^ 4) N : ℚ) : ℝ) ≤
      3 / 2 ^ 53 + 16 / 15 * c := by
  have six := six_runs_at_two_pow_64 N ρ (by omega) hρ
  have hNr : (N : ℝ) ≤ 2 ^ 61 := by exact_mod_cast (by omega : N ≤ 2 ^ 61)
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have a0 : (0 : ℝ) ≤ ((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) := by positivity
  have aLe : ((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) ≤ 1 / 2 ^ 55 := by
    have top : ((6 * N : ℕ) : ℝ) ≤ 2 ^ 64 := by exact_mod_cast (by omega : 6 * N ≤ 2 ^ 64)
    calc ((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) ≤ 2 ^ 64 * (1 / 2 ^ 119) :=
          mul_le_mul_of_nonneg_right top (by positivity)
      _ = 1 / 2 ^ 55 := by norm_num
  have big : (2 : ℝ) ^ 134 ≤ (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ) := by
    exact_mod_cast (by norm_num : 2 ^ 134 ≤ (2 ^ 64 - 59) ^ 16)
  have frac : (N : ℝ) ^ 2 / (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ) ≤ 1 / 16 := by
    rw [div_le_iff₀ (lt_of_lt_of_le (by positivity) big)]
    calc (N : ℝ) ^ 2 ≤ (2 ^ 61) ^ 2 := pow_le_pow_left₀ hN0 hNr 2
      _ ≤ 1 / 16 * 2 ^ 134 := by norm_num
      _ ≤ _ := mul_le_mul_of_nonneg_left big (by norm_num)
  set a : ℝ := ((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) with ha
  set D : ℝ := 1 - (N : ℝ) ^ 2 / (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ) with hD
  have Dpos : (15 : ℝ) / 16 ≤ D := by rw [hD]; linarith
  have inv : 1 / D ≤ 16 / 15 := by
    rw [div_le_iff₀ (by linarith)]
    linarith
  have sLe : slack ≤ 16 / 15 := hs.trans inv
  have first : slack * a ≤ a / D := by
    calc slack * a ≤ 1 / D * a := mul_le_mul_of_nonneg_right hs a0
      _ = a / D := by ring
  have rest : slack * (a + δ + c) ≤ 16 / 15 * (a + δ + c) :=
    mul_le_mul_of_nonneg_right sLe (by linarith)
  have split : slack * (a + (a + δ + c)) = slack * a + slack * (a + δ + c) := by ring
  rw [split]
  linarith

/-- **The bound with a named value at the deployed numbers.** For `N ≤ 2^64` queries and calls,
at most `2^10` roots, a slack of at most `1/(1 − N²/q^16)` and a value `v`, the right side of
`DirectCloseCoin.handles_accepts_le_value` at density `2^−119` is at most
`1/2^52 + 16/15 · v`. -/
theorem value_numbers (N ρ : ℕ) (hN : N ≤ 2 ^ 64) (hρ : ρ ≤ 2 ^ 10) (slack v : ℝ)
    (hs : slack ≤ 1 / (1 - (N : ℝ) ^ 2 / (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ))) (hv : 0 ≤ v) :
    slack * (((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) + v) +
        ((Duplex.spongeError ρ 0 ((2 ^ 64 - 59) ^ 12) ((2 ^ 64 - 59) ^ 4) N : ℚ) : ℝ) ≤
      1 / 2 ^ 52 + 16 / 15 * v := by
  have six := six_runs_at_two_pow_64 N ρ (by omega) hρ
  have hNr : (N : ℝ) ≤ 2 ^ 64 := by exact_mod_cast hN
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  have a0 : (0 : ℝ) ≤ ((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) := by positivity
  have big : (2 : ℝ) ^ 134 ≤ (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ) := by
    exact_mod_cast (by norm_num : 2 ^ 134 ≤ (2 ^ 64 - 59) ^ 16)
  have frac : (N : ℝ) ^ 2 / (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ) ≤ 1 / 16 := by
    rw [div_le_iff₀ (lt_of_lt_of_le (by positivity) big)]
    calc (N : ℝ) ^ 2 ≤ (2 ^ 64) ^ 2 := pow_le_pow_left₀ hN0 hNr 2
      _ ≤ 1 / 16 * 2 ^ 134 := by norm_num
      _ ≤ _ := mul_le_mul_of_nonneg_left big (by norm_num)
  set a : ℝ := ((6 * N : ℕ) : ℝ) * (1 / 2 ^ 119) with ha
  set D : ℝ := 1 - (N : ℝ) ^ 2 / (((2 ^ 64 - 59) ^ 16 : ℕ) : ℝ) with hD
  have Dpos : (15 : ℝ) / 16 ≤ D := by rw [hD]; linarith
  have inv : 1 / D ≤ 16 / 15 := by
    rw [div_le_iff₀ (by linarith)]
    linarith
  have first : slack * a ≤ a / D := by
    calc slack * a ≤ 1 / D * a := mul_le_mul_of_nonneg_right hs a0
      _ = a / D := by ring
  have rest : slack * v ≤ 16 / 15 * v := mul_le_mul_of_nonneg_right (hs.trans inv) hv
  have split : slack * (a + v) = slack * a + slack * v := by ring
  rw [split]
  linarith

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

theorem card_fq2 : Fintype.card (Fq2 Q 2) = Q ^ 2 := Fq2.card _ _

theorem pow_card_v1 : Q ^ 2 = Fintype.card (ZMod Q) ^ 2 :=
  congrArg (fun x => x ^ 2) card_v1Field.symm

theorem card_fq2_pow : Fintype.card (Fq2 Q 2) = Fintype.card (ZMod Q) ^ 2 :=
  card_fq2.trans pow_card_v1

theorem card_four : Fintype.card (Fin 4 → Fq2 Q 2) = Fintype.card (ZMod Q) ^ (2 * 4) :=
  DirectFresh.card_vector_pow card_fq2_pow 4

theorem card_named (k : ℕ) :
    Fintype.card (Fin k → Fin 4 → Fq2 Q 2) = Fintype.card (ZMod Q) ^ (2 * 4 * k) :=
  DirectFresh.card_vector_pow card_four k

theorem card_seven : Fintype.card (Fin 7 → Fq2 Q 2) = Fintype.card (ZMod Q) ^ (2 * 7) :=
  DirectFresh.card_vector_pow card_fq2_pow 7

theorem card_round_le : Nat.card (Fin 7 → Fq2 Q 2) ≤ Fintype.card (ZMod Q) ^ (2 * 7) := by
  have same : Nat.card (Fin 7 → Fq2 Q 2) = Fintype.card (Fin 7 → Fq2 Q 2) :=
    Nat.card_eq_fintype_card
  exact (same.trans card_seven).le

theorem card_named_le (k : ℕ) :
    Nat.card (Fin k → Fin 4 → Fq2 Q 2) ≤ Fintype.card (ZMod Q) ^ (2 * 4 * k) := by
  have same : Nat.card (Fin k → Fin 4 → Fq2 Q 2) = Fintype.card (Fin k → Fin 4 → Fq2 Q 2) :=
    Nat.card_eq_fintype_card
  exact (same.trans (card_named k)).le

theorem rRegisterSetup_lengths_of (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) (k : ℕ)
    (round : ∀ V α, ((rRegisterSetup children hK params seed circuits B T Ms lays words
      tags s O).codec V α).Msg = (Fin 7 → Fq2 Q 2))
    (named : (rRegisterSetup children hK params seed circuits B T Ms lays words tags s
      O).Named = (Fin k → Fin 4 → Fq2 Q 2)) :
    (rRegisterSetup children hK params seed circuits B T Ms lays words tags s O).Lengths
      2 (2 * 7) (2 * 4 * k) (26 + s.index) := by
  have sizes := (rRegisterSetup_sizes children hK params seed circuits B T Ms lays words tags s
    O).2.2.2.2.2
  exact
    { field := card_fq2_pow
      degree := by norm_num
      spots := by rw [rSpot_queries, rSpot_queries]; norm_num
      point := by norm_num
      finite_round := fun V α => by rw [round V α]; infer_instance
      round := fun V α => by rw [round V α]; exact card_round_le
      finite_named := by rw [named]; infer_instance
      named := by rw [named]; exact card_named_le k
      rows_pos := fun V => by rw [(sizes V).1]; omega
      rows := fun V => by rw [(sizes V).1] }

theorem rRegisterSetup_lengths (s : RegisterShape)
    (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    (rRegisterSetup children hK params seed circuits B T Ms lays words tags s O).Lengths
      2 (2 * 7) (2 * 4 * cond s.both 3 2) (26 + s.index) := by
  rcases h : s.both with _ | _
  · obtain ⟨-, -, -, -, round, -, named, -⟩ := rRegisterSetup_shape children hK params seed
      circuits B T Ms lays words tags s h O
    exact rRegisterSetup_lengths_of children hK params seed circuits B T Ms lays words tags s O
      2 round named
  · obtain ⟨-, -, -, -, round, -, named, -⟩ := rRegisterSetup_shape_both children hK params
      seed circuits B T Ms lays words tags s h O
    exact rRegisterSetup_lengths_of children hK params seed circuits B T Ms lays words tags s O
      3 round named

theorem rRegisterSetup_bindsOn (s : RegisterShape)
    (O σ : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4) :
    (rRegisterSetup children hK params seed circuits B T Ms lays words tags s O).BindsOn σ :=
  (rRegisterSetup children hK params seed circuits B T Ms lays words tags s σ).binds

theorem rCoinError_nonneg (bl br N : ℕ) : 0 ≤ rCoinError bl br N := by
  unfold rCoinError
  positivity

theorem card_field_pow (k : ℕ) : Fintype.card (ZMod Q) ^ k = (2 ^ 64 - 59) ^ k := by
  rw [card_v1Field, Params.v1Modulus_eq]

theorem card_block_v1 : Fintype.card (RoK.Block (ZMod Q) 12 4) = (2 ^ 64 - 59) ^ 16 := by
  have split : Fintype.card (RoK.Block (ZMod Q) 12 4) =
      Fintype.card (ZMod Q) ^ 12 * Fintype.card (ZMod Q) ^ 4 := by simp
  rw [split, card_field_pow, card_field_pow, ← pow_add]

/-- **The length of the proof string before the first refresh**: `794 + 18 index + 8 k + 6 wVars`
elements and challenges beside the two handles, for `k` lanes of named values. -/
theorem rRegisterSetup_wireLength (s : RegisterShape)
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4) (first main k : ℕ) :
    (rRegisterSetup children hK params seed circuits B T Ms lays words tags s O).wireLength
        2 (first + 1) (main + 1) (2 * 7) (2 * 4 * k) (26 + s.index) =
      first + main + 794 + 18 * s.index + 8 * k + 6 * s.wVars := by
  have wVars := (rRegisterSetup_sizes children hK params seed circuits B T Ms lays words tags s
    O).2.2.2.2.1
  unfold DirectCloseCoin.wireLength
  rw [wVars, rSpot_queries, rSpot_queries]
  omega

open Classical in
/-- **Soundness of the non-interactive direct close before the first refresh, at variant R's
sizes.** For the layouts `L` and a shape `s`, take the setup `rRegisterSetup` on any function
`O`, and any maps from first handles of `first` elements and main handles of `main` elements
to its statements and its main messages. The game with handles has a codec over `ZMod q`
whose draws each read an element, under which the compiled verifier at rate 12 calls the
permutation at most `first + main + 794 + 18 index + 8 k + 6 wVars` times, `k` the lanes with
named values, such that the following holds.

The adversaries are all computations of at most `Qn` forward and inverse queries of one
permutation of the `q^16` blocks that return a proof string and an ideal claim: a clear claim
with at most `2^49` exported certificates a kind. The sponge of the compiled verifier starts
from the capacity of any tag `tg` of two elements. Let
`N = Qn + calls + rCoinCalls 134 (bound .light) (bound .refresh)` with `13 · N + 2 ≤ 2^64`.
Over a uniform permutation, the probability that the compiled verifier accepts the proof
string, the ideal direct close accepts the ideal claim at the drawn positions, the
certificates open the export digests, and the claim has no valid run of the application
(`AcceptedNoRun`) is at most

`permSlack · (6 · N/2^119 + 6 · N/2^119 + rCoinError + collisionValue N (6 · N))`

plus the capacity collisions of `N` queries among at most eleven roots, and that is at most
`3/2^53 + 16/15 · collisionValue N (6 · N)`.

`collisionValue` is not bounded: it is the largest probability, over the state-restoration
provers of the game with `N` queries and `6 · N` restorations, that the extractor returns a
collision of a fixed Poseidon2 sponge of the scheme on the queries of the prover's lift. The
handle maps are fixed before the permutation: a handle names one table, which is a commitment
that binds perfectly and opens ideally. -/
def RDirectCloseNonInteractiveFor {children : ℕ} {hK : children + 1 < 2 ^ 32}
    {params : List ℕ} {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)}
    {B : Block Q 4} {T : V1Tags} {Ms : CircuitKind → SideGadget}
    {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)} {words : Slots (List ℕ)}
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    (s : RegisterShape) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  ∀ (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4) (first main : ℕ)
    (toFirst : (Fin first → ZMod Q) →
      (rRegisterSetup children hK params seed circuits B T Ms lays words params s O).First)
    (toMain : (Fin first → ZMod Q) → (Fin main → ZMod Q) →
      (rRegisterSetup children hK params seed circuits B T Ms lays words params s O).Main),
    let S := (rRegisterSetup children hK params seed circuits B T Ms lays words params s
      O).restrict toFirst toMain
    ∃ cod : Codec (ZMod Q) S.game, Codec.Positive S.game cod ∧
      calls S.game cod 12 ≤
        first + main + 794 + 18 * s.index + 8 * cond s.both 3 2 + 6 * s.wVars ∧
      ∀ (tg : Fin Q × Fin Q) (bound : CircuitKind → ℕ), (∀ kind, bound kind ≤ 2 ^ 49) →
      ∀ (A : OracleComp (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (List (ZMod Q) × R.DirectCloseIdealClaim (rSpot params))) (Qn : ℕ), A.QueryBound Qn →
      13 * (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh)) + 2 ≤
        2 ^ 64 →
      (#{σ : Perm (RoK.Block (ZMod Q) 12 4) |
            ((compiledAux S.game (taggedRoot tg) cod A
              (R.closeCheck (rSpot params) bound)).run (answer σ)).1.2.isSome ∧
            R.AcceptedNoRun (rSpot params) ((compiledAux S.game (taggedRoot tg) cod A
              (R.closeCheck (rSpot params) bound)).run (answer σ))} : ℝ) /
          (Fintype.card (RoK.Block (ZMod Q) 12 4)).factorial ≤
        permSlack (Fintype.card (RoK.Block (ZMod Q) 12 4))
            (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh)) *
            (((6 * (Qn + calls S.game cod 12 +
                rCoinCalls 134 (bound .light) (bound .refresh)) : ℕ) : ℝ) * (1 / 2 ^ 119) +
              (((6 * (Qn + calls S.game cod 12 +
                  rCoinCalls 134 (bound .light) (bound .refresh)) : ℕ) : ℝ) * (1 / 2 ^ 119) +
                ((rCoinError (bound .light) (bound .refresh)
                  (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh) +
                    2 * (6 * (Qn + calls S.game cod 12 +
                      rCoinCalls 134 (bound .light) (bound .refresh)) + 1) +
                    rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) +
                S.collisionValue L rStepCode (rStepCorrector RField) bound
                  (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh))
                  (6 * (Qn + calls S.game cod 12 +
                    rCoinCalls 134 (bound .light) (bound .refresh))))) +
          ((Duplex.spongeError #(R.closeRoots (taggedRoot tg)) 0 (Fintype.card (ZMod Q) ^ 12)
            (Fintype.card (ZMod Q) ^ 4)
            (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh)) :
              ℚ) : ℝ) ∧
      (#{σ : Perm (RoK.Block (ZMod Q) 12 4) |
            ((compiledAux S.game (taggedRoot tg) cod A
              (R.closeCheck (rSpot params) bound)).run (answer σ)).1.2.isSome ∧
            R.AcceptedNoRun (rSpot params) ((compiledAux S.game (taggedRoot tg) cod A
              (R.closeCheck (rSpot params) bound)).run (answer σ))} : ℝ) /
          (Fintype.card (RoK.Block (ZMod Q) 12 4)).factorial ≤
        3 / 2 ^ 53 + 16 / 15 * S.collisionValue L rStepCode (rStepCorrector RField) bound
          (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh))
          (6 * (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh)))

theorem rDirectCloseNonInteractive_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) (off : (𝐑).TagsOffRoots)
    (s : RegisterShape) : RDirectCloseNonInteractiveFor L s := by
  intro O first main toFirst toMain
  have hval : ∀ kind, Function.Injective ((𝐑).steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, ((𝐑).steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have har : ∀ kind, ((𝐑).steps kind).acc.digest ≤ 12 := fun _ => by
    change 4 ≤ 12
    norm_num
  have hary : ∀ kind, 0 < ((𝐑).steps kind).acc.arity := fun _ => by
    change 0 < 3
    norm_num
  have hw : ∀ kind, 0 < ((𝐑).steps kind).acc.width := fun _ => by
    change 0 < 4
    norm_num
  have hmid : ∀ kind, 0 < ((𝐑).steps kind).midSize := fun _ => by
    change 0 < 164
    norm_num
  obtain ⟨cod, positive, within, bounded⟩ := DirectCloseCoin.handles_accepts_no_run_le
    (rRegisterSetup children hK params seed circuits B T Ms lays words params s O) (lay := L)
    (C₀ := rStepCode) (ec := rStepCorrector RField) har hary hval hlt (by norm_num) hw hmid
    (fun σ => rRegisterSetup_bindsOn children hK params seed circuits B T Ms lays words params s
      O σ)
    (rRegisterSetup_fits children hK params seed circuits B T Ms lays words s O)
    (rRegisterSetup_lengths children hK params seed circuits B T Ms lays words params s O)
    first main toFirst toMain
  refine ⟨cod, positive, within.trans (rRegisterSetup_wireLength children hK params seed
    circuits B T Ms lays words params s O first main _).le, fun tg bound hb A Qn hA small => ?_⟩
  have calls_eq := rScheme_coinCloseCalls children hK params seed circuits B T Ms lays words
    params bound
  have share := bounded ((𝐑).closeRoots (taggedRoot tg)) (taggedRoot tg)
    (tag_mem_closeRoots _ _) ((𝐑).stepRootsOff off tg) bound A Qn hA
  rw [calls_eq] at share
  generalize calls _ cod 12 = c at share small ⊢
  have extraction := rDirectCloseAnchoredExtraction_of children hK params seed circuits B T Ms
    lays words params L sound ranged
    (DirectCloseCoin.Out (R := 𝐑) (Ds := rSpot params) (E := Fq2 Q 2) (rt := 12) ×
      Option (Option ((𝐑).CoinTranscript (rSpot params) (Fq2 Q 2))))
    Prod.snd (VariantR.auxOf ∘ Prod.fst)
    (Qn + c + rCoinCalls 134 (bound .light) (bound .refresh) +
      2 * (6 * (Qn + c + rCoinCalls 134 (bound .light) (bound .refresh)) + 1))
    (by omega) bound hb
  have hN : Qn + c + rCoinCalls 134 (bound .light) (bound .refresh) ≤
      Fintype.card (ZMod Q) ^ 12 := by
    rw [card_field_pow]
    exact le_trans (show _ ≤ 2 ^ 64 by omega) (by norm_num)
  have hC : 2 ≤ Fintype.card (ZMod Q) ^ 4 := by
    rw [card_field_pow]
    norm_num
  have share := share hN hC _ (by exact_mod_cast rCoinError_nonneg _ _ _)
    (fun I hI => extraction.1 I hI)
  refine ⟨share, share.trans ?_⟩
  have hsq : (Qn + c + rCoinCalls 134 (bound .light) (bound .refresh)) ^ 2 <
      Fintype.card (RoK.Block (ZMod Q) 12 4) := by
    rw [card_block_v1]
    exact lt_of_le_of_lt (Nat.pow_le_pow_left (show _ ≤ 2 ^ 64 by omega) 2)
      (lt_of_lt_of_le (by norm_num : (2 ^ 64) ^ 2 < 2 ^ 134)
        (by norm_num : 2 ^ 134 ≤ (2 ^ 64 - 59) ^ 16))
  have slack := permSlack_le_inv hsq
  rw [card_block_v1] at slack
  rw [card_block_v1, card_field_pow 12, card_field_pow 4]
  exact noninteractive_numbers _ _ small ((card_closeRoots_le _ _).trans (by norm_num)) _ _ _
    slack (by exact_mod_cast rCoinError_nonneg _ _ _)
    (by
      have small := (Rat.cast_le (K := ℝ)).mpr extraction.2.le
      push_cast at small
      exact small)
    (DirectCloseCoin.collisionValue_nonneg _ _ _ _ _ _ _)

theorem card_eight : Fintype.card (Fin 8 → Fq2 Q 2) = Fintype.card (ZMod Q) ^ (2 * 8) :=
  DirectFresh.card_vector_pow card_fq2_pow 8

theorem card_two : Fintype.card (Fin 2 → Fq2 Q 2) = Fintype.card (ZMod Q) ^ (2 * 2) :=
  DirectFresh.card_vector_pow card_fq2_pow 2

theorem card_hosted (a : ℕ) : Fintype.card (Fin a → Fin 2 → Fin 4 → Fq2 Q 2) =
    Fintype.card (ZMod Q) ^ (2 * 4 * 2 * a) :=
  DirectFresh.card_vector_pow (card_named 2) a

theorem card_accNamed (a : ℕ) :
    Nat.card ((Fin 3 → Fin 4 → Fq2 Q 2) × (Fin 2 → Fq2 Q 2) ×
      (Fin a → Fin 2 → Fin 4 → Fq2 Q 2)) ≤
      Fintype.card (ZMod Q) ^ (2 * 4 * 3 + (2 * 2 + 2 * 4 * 2 * a)) := by
  have inner : Fintype.card ((Fin 2 → Fq2 Q 2) × (Fin a → Fin 2 → Fin 4 → Fq2 Q 2)) =
      Fintype.card (ZMod Q) ^ (2 * 2 + 2 * 4 * 2 * a) :=
    DirectFresh.card_prod_pow card_two (card_hosted a)
  have outer : Fintype.card ((Fin 3 → Fin 4 → Fq2 Q 2) × (Fin 2 → Fq2 Q 2) ×
      (Fin a → Fin 2 → Fin 4 → Fq2 Q 2)) =
      Fintype.card (ZMod Q) ^ (2 * 4 * 3 + (2 * 2 + 2 * 4 * 2 * a)) :=
    DirectFresh.card_prod_pow (card_named 3) inner
  exact (Nat.card_eq_fintype_card.trans outer).le

theorem card_eight_le : Nat.card (Fin 8 → Fq2 Q 2) ≤ Fintype.card (ZMod Q) ^ (2 * 8) := by
  have same : Nat.card (Fin 8 → Fq2 Q 2) = Fintype.card (Fin 8 → Fq2 Q 2) :=
    Nat.card_eq_fintype_card
  exact (same.trans card_eight).le

theorem rAccSetup_lengths (s : AccShape) :
    (rAccSetup children hK params seed circuits B T Ms lays words tags s).Lengths
      2 (2 * 8) (2 * 4 * 3 + (2 * 2 + 2 * 4 * 2 * s.hosted)) 33 := by
  obtain ⟨-, -, -, -, round, rows, named, -⟩ := rAccSetup_shape children hK params seed
    circuits B T Ms lays words tags s
  exact
    { field := card_fq2_pow
      degree := by norm_num
      spots := by rw [rSpot_queries, rSpot_queries]; norm_num
      point := by norm_num
      finite_round := fun V α => by rw [round V α]; exact inferInstanceAs (Finite (Fin 8 → _))
      round := fun V α => by rw [round V α]; exact card_eight_le
      finite_named := by rw [named]; infer_instance
      named := by rw [named]; exact card_accNamed s.hosted
      rows_pos := fun V => by rw [rows V]; exact (by norm_num : 0 < 33)
      rows := fun V => by rw [rows V]; exact le_rfl }

/-- **The length of the proof string past the first refresh**: `1188 + 16 hosted` elements and
challenges beside the two handles. -/
theorem rAccSetup_wireLength (s : AccShape) (first main : ℕ) :
    (rAccSetup children hK params seed circuits B T Ms lays words tags s).wireLength
        2 (first + 1) (main + 1) (2 * 8) (2 * 4 * 3 + (2 * 2 + 2 * 4 * 2 * s.hosted)) 33 =
      first + main + 1188 + 16 * s.hosted := by
  have wVars := (rAccSetup_sizes children hK params seed circuits B T Ms lays words tags
    s).2.2.2.2.1
  unfold DirectCloseCoin.wireLength
  rw [wVars, rSpot_queries, rSpot_queries]
  omega

open Classical in
/-- **The non-interactive direct close past the first refresh, at variant R's sizes: the
strongest statement proved.** For a shape `s`, take the setup `rAccSetup`, whose register is
on Poseidon2, and any maps from first handles of `first` elements and main handles of `main`
elements to its first and main messages. The game with handles has a codec over `ZMod q` whose
draws each read an element, under which the compiled verifier at rate 12 calls the permutation
at most `first + main + 1188 + 16 hosted` times, such that both of the following hold for the
sponge from the capacity of any tag `tg` of two elements.

* **With the check, on one uniform permutation.** For every computation of at most `Qn`
  forward and inverse queries that returns a proof string and an ideal claim, with
  `N = Qn + calls + rCoinCalls 134 (bound .light) (bound .refresh) ≤ 2^64`, the probability of
  `AcceptedNoRun` is at most `permSlack · (6 · N/2^119 + noRunValue N (6 · N))` plus the
  capacity collisions, and that is at most `1/2^52 + 16/15 · noRunValue N (6 · N)`.
* **The game alone, with the trees on Poseidon2.** For every computation of at most `Qn`
  queries that returns a proof string, with `N = Qn + calls ≤ 2^64`, the probability over the
  sponge's permutation that the compiled verifier accepts a transcript that lacks the relaxed
  predicate on Poseidon2 at its drawn elements, or is not spot-checked against the word it
  declares, is at most `1/2^52`.

`noRunValue N (6 · N)` is not bounded: it is the largest probability, over the
state-restoration provers of the game with `N` queries and `6 · N` restorations, that a prover
is accepted with valid certificates on a uniform permutation at a claim with no valid run.
The register of `rAccSetup` binds its table to the paths on Poseidon2 alone, so no theorem
bounds it. In the second statement the hash trees are on the fixed Poseidon2 and the sponge on
a uniform permutation: it is not a statement about one permutation for both. -/
def RDirectCloseNonInteractiveAcc (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (T : V1Tags) (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  ∀ (first main : ℕ)
    (toFirst : (Fin first → ZMod Q) →
      (rAccSetup children hK params seed circuits B T Ms lays words params s).First)
    (toMain : (Fin first → ZMod Q) → (Fin main → ZMod Q) →
      (rAccSetup children hK params seed circuits B T Ms lays words params s).Main),
    let S := (rAccSetup children hK params seed circuits B T Ms lays words params s).restrict
      toFirst toMain
    ∃ cod : Codec (ZMod Q) S.game, Codec.Positive S.game cod ∧
      calls S.game cod 12 ≤ first + main + 1188 + 16 * s.hosted ∧
      ∀ tg : Fin Q × Fin Q,
      (∀ (bound : CircuitKind → ℕ)
        (A : OracleComp (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
          (List (ZMod Q) × R.DirectCloseIdealClaim (rSpot params))) (Qn : ℕ),
        A.QueryBound Qn →
        Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh) ≤ 2 ^ 64 →
        (#{σ : Perm (RoK.Block (ZMod Q) 12 4) |
              ((compiledAux S.game (taggedRoot tg) cod A
                (R.closeCheck (rSpot params) bound)).run (answer σ)).1.2.isSome ∧
              R.AcceptedNoRun (rSpot params) ((compiledAux S.game (taggedRoot tg) cod A
                (R.closeCheck (rSpot params) bound)).run (answer σ))} : ℝ) /
            (Fintype.card (RoK.Block (ZMod Q) 12 4)).factorial ≤
          permSlack (Fintype.card (RoK.Block (ZMod Q) 12 4))
              (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh)) *
              (((6 * (Qn + calls S.game cod 12 +
                  rCoinCalls 134 (bound .light) (bound .refresh)) : ℕ) : ℝ) * (1 / 2 ^ 119) +
                S.noRunValue bound
                  (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh))
                  (6 * (Qn + calls S.game cod 12 +
                    rCoinCalls 134 (bound .light) (bound .refresh)))) +
            ((Duplex.spongeError #(R.closeRoots (taggedRoot tg)) 0 (Fintype.card (ZMod Q) ^ 12)
              (Fintype.card (ZMod Q) ^ 4)
              (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh)) :
                ℚ) : ℝ) ∧
        (#{σ : Perm (RoK.Block (ZMod Q) 12 4) |
              ((compiledAux S.game (taggedRoot tg) cod A
                (R.closeCheck (rSpot params) bound)).run (answer σ)).1.2.isSome ∧
              R.AcceptedNoRun (rSpot params) ((compiledAux S.game (taggedRoot tg) cod A
                (R.closeCheck (rSpot params) bound)).run (answer σ))} : ℝ) /
            (Fintype.card (RoK.Block (ZMod Q) 12 4)).factorial ≤
          1 / 2 ^ 52 + 16 / 15 * S.noRunValue bound
            (Qn + calls S.game cod 12 + rCoinCalls 134 (bound .light) (bound .refresh))
            (6 * (Qn + calls S.game cod 12 +
              rCoinCalls 134 (bound .light) (bound .refresh)))) ∧
      ∀ (A : OracleComp (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (List (ZMod Q))) (Qn : ℕ), A.QueryBound Qn → Qn + calls S.game cod 12 ≤ 2 ^ 64 →
        (#{τ : Perm (RoK.Block (ZMod Q) 12 4) | CompiledFails S.game (taggedRoot tg) cod
              (fun res => ¬ ∀ t, res = some t →
                R.DirectCloseRelaxed (rSpot params) (Duplex.poseidonZ Q) t.coins.lists
                  t.close.claim ∧ SpotChecked t) A τ} : ℝ) /
            (Fintype.card (RoK.Block (ZMod Q) 12 4)).factorial ≤ 1 / 2 ^ 52

theorem rDirectCloseNonInteractiveAcc_of (off : (𝐑).TagsOffRoots) (s : AccShape) :
    RDirectCloseNonInteractiveAcc children hK params seed circuits B T Ms lays words s := by
  intro first main toFirst toMain
  have hval : ∀ kind, Function.Injective ((𝐑).steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, ((𝐑).steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have hw : ∀ kind, 0 < ((𝐑).steps kind).acc.width := fun _ => by
    change 0 < 4
    norm_num
  have hmid : ∀ kind, 0 < ((𝐑).steps kind).midSize := fun _ => by
    change 0 < 164
    norm_num
  obtain ⟨cod, positive, within, checked, alone⟩ := DirectCloseCoin.handles_accepts_le_value
    (rAccSetup children hK params seed circuits B T Ms lays words params s) hval hlt
    (by norm_num) hw hmid (rAccSetup_fits children hK params seed circuits B T Ms lays words s)
    (rAccSetup_lengths children hK params seed circuits B T Ms lays words params s)
    first main toFirst toMain
  refine ⟨cod, positive, within.trans (rAccSetup_wireLength children hK params seed circuits B
    T Ms lays words params s first main).le, fun tg => ⟨fun bound A Qn hA small => ?_,
      fun A Qn hA small => ?_⟩⟩
  · have calls_eq := rScheme_coinCloseCalls children hK params seed circuits B T Ms lays words
      params bound
    have share := checked ((𝐑).closeRoots (taggedRoot tg)) (taggedRoot tg)
      (tag_mem_closeRoots _ _) ((𝐑).stepRootsOff off tg) bound A Qn hA
    rw [calls_eq] at share
    generalize calls _ cod 12 = c at share small ⊢
    have hN : Qn + c + rCoinCalls 134 (bound .light) (bound .refresh) ≤
        Fintype.card (ZMod Q) ^ 12 := by
      rw [card_field_pow]
      exact le_trans small (by norm_num)
    have hC : 2 ≤ Fintype.card (ZMod Q) ^ 4 := by
      rw [card_field_pow]
      norm_num
    have share := share hN hC
    refine ⟨share, share.trans ?_⟩
    have hsq : (Qn + c + rCoinCalls 134 (bound .light) (bound .refresh)) ^ 2 <
        Fintype.card (RoK.Block (ZMod Q) 12 4) := by
      rw [card_block_v1]
      exact lt_of_le_of_lt (Nat.pow_le_pow_left small 2)
        (lt_of_lt_of_le (by norm_num : (2 ^ 64) ^ 2 < 2 ^ 134)
          (by norm_num : 2 ^ 134 ≤ (2 ^ 64 - 59) ^ 16))
    have slack := permSlack_le_inv hsq
    rw [card_block_v1] at slack
    rw [card_block_v1, card_field_pow 12, card_field_pow 4]
    exact value_numbers _ _ small ((card_closeRoots_le _ _).trans (by norm_num)) _ _ slack
      (DirectCloseCoin.noRunValue_nonneg _ _ _ _)
  · have binds : (rAccSetup children hK params seed circuits B T Ms lays words params
        s).BindsOn (Duplex.poseidonZ Q) :=
      (rAccSetup children hK params seed circuits B T Ms lays words params s).binds
    have share := alone (Duplex.poseidonZ Q) binds ((𝐑).closeRoots (taggedRoot tg)) (taggedRoot tg) (tag_mem_closeRoots _ _) A Qn hA
    generalize calls _ cod 12 = c at share small ⊢
    have hN : Qn + c ≤ Fintype.card (ZMod Q) ^ 12 := by
      rw [card_field_pow]
      exact le_trans small (by norm_num)
    have hC : 2 ≤ Fintype.card (ZMod Q) ^ 4 := by
      rw [card_field_pow]
      norm_num
    refine (share hN hC).trans ?_
    have hsq : (Qn + c) ^ 2 < Fintype.card (RoK.Block (ZMod Q) 12 4) := by
      rw [card_block_v1]
      exact lt_of_le_of_lt (Nat.pow_le_pow_left small 2)
        (lt_of_lt_of_le (by norm_num : (2 ^ 64) ^ 2 < 2 ^ 134)
          (by norm_num : 2 ^ 134 ≤ (2 ^ 64 - 59) ^ 16))
    have slack := permSlack_le_inv hsq
    rw [card_block_v1] at slack
    rw [card_block_v1, card_field_pow 12, card_field_pow 4]
    have numbers := value_numbers _ _ small ((card_closeRoots_le (𝐑) (taggedRoot tg)).trans
      (by norm_num)) _ 0 slack le_rfl
    rw [add_zero, mul_zero, add_zero] at numbers
    exact numbers

/-- **The honest non-interactive proof before the first refresh is accepted on every
function.** Take a claim with no hash accumulator that the clear final verifier accepts on
`O` and that fits the shape `s`, and handles of `first` and `main ≥ 310` elements. There are
handle maps to the statements and main messages of `rRegisterSetup` such that, for every codec
of the game with handles, every tag and every answer `O'` to the forward and inverse queries,
the honest prover asks at most `calls` queries and the compiled verifier accepts its proof
string with a transcript whose clear claim is `rRoutedClaim` of the claim. So over a uniform
permutation the honest proof is accepted with probability 1. -/
def RNonInteractiveComplete (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : RegisterShape)
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (claim : (rScheme children hK params seed circuits B T Ms lays words).DirectCloseClaim
      (rSpot params))
    (p : DirectCloseProof (rScheme children hK params seed circuits B T Ms lays words).types
      (rScheme children hK params seed circuits B T Ms lays words).shape
      (SpotOpenings (rScheme children hK params seed circuits B T Ms lays words).steps
        (rSpot params))),
    claim.proof = some p →
    (rScheme children hK params seed circuits B T Ms lays words).DirectCloseAccepts
      (rSpot params) O claim →
    (∀ kind, p.close.acc kind = none) → (∀ kind, (p.close.pending kind).length ≤ s.cap) →
    (s.both = false →
      p.running.1.schedule.previous = .light ∧ p.close.pending .refresh = []) →
    ∀ (first main : ℕ), 310 ≤ main →
    ∃ (toFirst : (Fin first → ZMod Q) →
        (rRegisterSetup children hK params seed circuits B T Ms lays words params s O).First)
      (toMain : (Fin first → ZMod Q) → (Fin main → ZMod Q) →
        (rRegisterSetup children hK params seed circuits B T Ms lays words params s O).Main),
      ∀ (cod : Codec (ZMod Q) ((rRegisterSetup children hK params seed circuits B T Ms lays
          words params s O).restrict toFirst toMain).game) (tg : Fin Q × Fin Q),
        (honestProver (r := 12) (fun res => ∃ t, res = some t ∧ t.close.claim =
              rRoutedClaim children hK params seed circuits B T Ms lays words params claim)
            ((rRegisterSetup children hK params seed circuits B T Ms lays words params s
              O).restrict toFirst toMain).game (taggedRoot tg) cod).QueryBound
          (calls ((rRegisterSetup children hK params seed circuits B T Ms lays words params s
            O).restrict toFirst toMain).game cod 12) ∧
        ∀ O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4,
          ∃ t, (compiledVerify ((rRegisterSetup children hK params seed circuits B T Ms lays
                words params s O).restrict toFirst toMain).game (taggedRoot tg) cod
              ((honestProver (fun res => ∃ t, res = some t ∧ t.close.claim =
                  rRoutedClaim children hK params seed circuits B T Ms lays words params claim)
                ((rRegisterSetup children hK params seed circuits B T Ms lays words params s
                  O).restrict toFirst toMain).game (taggedRoot tg) cod).run O')).run O' =
              some (some t) ∧
            t.close.claim =
              rRoutedClaim children hK params seed circuits B T Ms lays words params claim

theorem rNonInteractiveComplete_of (T : V1Tags) :
    RNonInteractiveComplete children hK params seed T := by
  intro circuits B Ms lays words s O claim p proof accepts absent short light first main room
  have wins := (rDirectCloseSetupComplete_of children hK params seed T circuits B Ms lays words
    s O claim p proof accepts absent short light).2.2.1
  obtain ⟨toFirst, toMain, accepted⟩ := DirectCloseCoin.vector_handles_honest_accepted
    (rt := 12) (cp := 4)
    (fun t => t.close.claim =
      rRoutedClaim children hK params seed circuits B T Ms lays words params claim)
    wins card_fq2_pow first (main := main) (by rw [rSpot_queries, rSpot_queries]; omega)
  exact ⟨toFirst, toMain, fun cod tg =>
    ⟨honestProver_queryBound _ _ _ cod, fun O' => accepted cod (taggedRoot tg) O'⟩⟩

/-- **The honest non-interactive proof past the first refresh is accepted on every function.**
Take a claim that the clear final verifier accepts on Poseidon2 and that fits the shape `s`
(`AccClaimFits`), and handles of `first` and `main ≥ 310` elements. There are handle maps to
the first and main messages of `rAccSetup` such that, for every codec of the game with handles,
every tag and every answer `O'` to the forward and inverse queries of the sponge, the honest
prover asks at most `calls` queries and the compiled verifier accepts its proof string with a
transcript that has `RAccAccepted`: its clear claim is `rRoutedCoinClaim` of the claim at the
drawn elements, its declared words are the codewords of the accumulators' messages, it has the
relaxed predicate on Poseidon2 and it is spot-checked. -/
def RNonInteractiveAccComplete (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (T : V1Tags) (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (s : AccShape) : Prop :=
  ∀ (claim : (rScheme children hK params seed circuits B T Ms lays words).DirectCloseClaim
      (rSpot params))
    (p : DirectCloseProof (rScheme children hK params seed circuits B T Ms lays words).types
      (rScheme children hK params seed circuits B T Ms lays words).shape
      (SpotOpenings (rScheme children hK params seed circuits B T Ms lays words).steps
        (rSpot params))),
    claim.proof = some p →
    (rScheme children hK params seed circuits B T Ms lays words).DirectCloseAccepts
      (rSpot params) (Duplex.poseidonZ Q) claim →
    AccClaimFits (rFolds children hK params seed circuits B) Ms lays words (rVerifierStep T)
      (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos 64 s.hosted
      claim →
    ∀ (first main : ℕ), 310 ≤ main →
    ∃ (toFirst : (Fin first → ZMod Q) →
        (rAccSetup children hK params seed circuits B T Ms lays words params s).First)
      (toMain : (Fin first → ZMod Q) → (Fin main → ZMod Q) →
        (rAccSetup children hK params seed circuits B T Ms lays words params s).Main),
      ∀ (cod : Codec (ZMod Q) ((rAccSetup children hK params seed circuits B T Ms lays words
          params s).restrict toFirst toMain).game) (tg : Fin Q × Fin Q),
        (honestProver (r := 12) (fun res => ∃ t, res = some t ∧
              RAccAccepted children hK params seed circuits B T Ms lays words params
                (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words
                  params l claim)
                (accWords (rFolds children hK params seed circuits B) Ms lays words
                  (rVerifierStep T)
                  (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
                  p.close) t)
            ((rAccSetup children hK params seed circuits B T Ms lays words params s).restrict
              toFirst toMain).game (taggedRoot tg) cod).QueryBound
          (calls ((rAccSetup children hK params seed circuits B T Ms lays words params
            s).restrict toFirst toMain).game cod 12) ∧
        ∀ O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4,
          ∃ t, (compiledVerify ((rAccSetup children hK params seed circuits B T Ms lays words
                params s).restrict toFirst toMain).game (taggedRoot tg) cod
              ((honestProver (fun res => ∃ t, res = some t ∧
                  RAccAccepted children hK params seed circuits B T Ms lays words params
                    (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays
                      words params l claim)
                    (accWords (rFolds children hK params seed circuits B) Ms lays words
                      (rVerifierStep T)
                      (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
                      p.close) t)
                ((rAccSetup children hK params seed circuits B T Ms lays words params
                  s).restrict toFirst toMain).game (taggedRoot tg) cod).run O')).run O' =
              some (some t) ∧
            RAccAccepted children hK params seed circuits B T Ms lays words params
              (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words
                params l claim)
              (accWords (rFolds children hK params seed circuits B) Ms lays words
                (rVerifierStep T)
                (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
                p.close) t

theorem rNonInteractiveAccComplete_of (s : AccShape) :
    RNonInteractiveAccComplete children hK params seed circuits B T Ms lays words s := by
  intro claim p proof accepts fits first main room
  have wins := rAccSetup_complete children hK params seed circuits B T Ms lays words params s
    claim proof accepts fits
  obtain ⟨toFirst, toMain, accepted⟩ := DirectCloseCoin.vector_handles_honest_accepted
    (rt := 12) (cp := 4) _ wins card_fq2_pow first (main := main)
    (by rw [rSpot_queries, rSpot_queries]; omega)
  exact ⟨toFirst, toMain, fun cod tg =>
    ⟨honestProver_queryBound _ _ _ cod, fun O' => accepted cod (taggedRoot tg) O'⟩⟩

end Scheme

section Honest

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The honest non-interactive proof of a run is accepted on every function**, at the ideal
step circuits' side gadgets, for the run `ωs` on the schedule from `z0` and a shape. There is
a claim of the run, of `ωs.length` steps from `z0` to the run's last state, that the clear
final verifier accepts on Poseidon2, such that `RNonInteractiveAccComplete` gives its
conclusion for it: for handles of `first` and `main ≥ 310` elements there are handle maps
under which, for every codec, tag and answer to the sponge's queries, the compiled verifier
accepts the honest proof string with a transcript that has `RAccAccepted` for that claim. -/
def HonestRunAccepted
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.State)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T) lays words).shape.Witness)
    (s : AccShape) : Prop :=
  let R := rScheme children hK params seed circuits B T
    (rIdealSides children params seed circuits B T) lays words
  let Ms := rIdealSides children params seed circuits B T
  ∃ (claim : R.DirectCloseClaim (rSpot params))
    (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps (rSpot params))),
    claim.steps = ωs.length ∧ claim.z0 = z0 ∧ claim.zn = ωs.foldl R.scheme.step z0 ∧
    claim.proof = some p ∧ R.DirectCloseAccepts (rSpot params) (Duplex.poseidonZ Q) claim ∧
    ∀ (first main : ℕ), 310 ≤ main →
    ∃ (toFirst : (Fin first → ZMod Q) →
        (rAccSetup children hK params seed circuits B T Ms lays words params s).First)
      (toMain : (Fin first → ZMod Q) → (Fin main → ZMod Q) →
        (rAccSetup children hK params seed circuits B T Ms lays words params s).Main),
      ∀ (cod : Codec (ZMod Q) ((rAccSetup children hK params seed circuits B T Ms lays words
          params s).restrict toFirst toMain).game) (tg : Fin Q × Fin Q),
        (honestProver (r := 12) (fun res => ∃ t, res = some t ∧
              RAccAccepted children hK params seed circuits B T Ms lays words params
                (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words
                  params l claim)
                (accWords (rFolds children hK params seed circuits B) Ms lays words
                  (rVerifierStep T)
                  (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
                  p.close) t)
            ((rAccSetup children hK params seed circuits B T Ms lays words params s).restrict
              toFirst toMain).game (taggedRoot tg) cod).QueryBound
          (calls ((rAccSetup children hK params seed circuits B T Ms lays words params
            s).restrict toFirst toMain).game cod 12) ∧
        ∀ O' : PermQuery (RoK.Block (ZMod Q) 12 4) → RoK.Block (ZMod Q) 12 4,
          ∃ t, (compiledVerify ((rAccSetup children hK params seed circuits B T Ms lays words
                params s).restrict toFirst toMain).game (taggedRoot tg) cod
              ((honestProver (fun res => ∃ t, res = some t ∧
                  RAccAccepted children hK params seed circuits B T Ms lays words params
                    (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays
                      words params l claim)
                    (accWords (rFolds children hK params seed circuits B) Ms lays words
                      (rVerifierStep T)
                      (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
                      p.close) t)
                ((rAccSetup children hK params seed circuits B T Ms lays words params
                  s).restrict toFirst toMain).game (taggedRoot tg) cod).run O')).run O' =
              some (some t) ∧
            RAccAccepted children hK params seed circuits B T Ms lays words params
              (fun l => rRoutedCoinClaim children hK params seed circuits B T Ms lays words
                params l claim)
              (accWords (rFolds children hK params seed circuits B) Ms lays words
                (rVerifierStep T)
                (rSystems children hK params seed circuits B T Ms lays words) Nat.one_pos
                p.close) t

/-- **The honest non-interactive proof of a run is accepted, at the ideal side gadgets**: at
any number of children whose honest bound fits its digits, on the span layouts after the ideal
refresh circuit's `rows` rows and `fin` columns, when that circuit holds the rest block, for
every block that fits the light circuit with its spans, every run on the schedule of
`1 ≤ n < q` steps and every shape that hosts the run's accumulators. -/
theorem rNonInteractive_honest_run
    (fitsK : limit children Params.TwoSlot.cap ≤ digitRange children) {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T)
      (rIdealSides children params seed circuits B T .refresh) = fin)
    (rest : RRestFits rows fin) (spans : List Span)
    (fits : RStepFits (4 + 4 + 120270) 126071 B spans)
    (lat : ∀ kind, (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Layout kind)
    (z0 : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.State)
    (ω : (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (ωs : List (rSteps children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).shape.Witness)
    (valid : (rScheme children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < Q) (s : AccShape) (hosted : 1 ≤ s.hosted)
    (early : s.hosted = 1 → (ω :: ωs).length ≤ 4290) :
    HonestRunAccepted children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words z0 (ω :: ωs) s := by
  have ideal := (rDirectIdealComplete_at children hK params seed circuits B T words params
    fitsK hrows hend rest spans fits (Duplex.poseidonZ Q) lat z0 (ω :: ωs) valid short
    (fun kind => refreshCount 64 kind ((ω :: ωs).length - 1)) (fun _ => le_rfl)).1
  obtain ⟨p, proof, pending, rooted, absent, -, -, -, -⟩ :=
    rScheme_directAccWith children hK params seed circuits B T _
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words params fitsK (Duplex.poseidonZ Q) lat _ _
      (fun kind C inp out binds within kindOf _ exported =>
        rIdealStep_complete_with children hK params seed circuits B T hrows hend rest spans
          words fits kind C inp out binds within kindOf (fun _ => trivial) exported)
      (rBaseCert_verified children hK params seed circuits B T _
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (Duplex.poseidonZ Q))
      z0 ω ωs valid short
  rw [← rProveDirectIdealAt] at proof
  unfold HonestRunAccepted
  intro R Ms
  let claim : R.DirectCloseClaim (rSpot params) := ⟨(ω :: ωs).length, z0,
    (ω :: ωs).foldl R.scheme.step z0, rProveDirectIdealAt children hK params seed circuits B T
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words params (Duplex.poseidonZ Q) lat z0
      (ω :: ωs)⟩
  have held : claim.proof = some p := proof
  obtain ⟨accepts, -⟩ := (R.directCloseIdealAccepts_iff (Duplex.poseidonZ Q) _ _ claim).mp ideal
  have only : ∀ kind, ¬kindIndex kind < s.hosted → p.close.acc kind = none := fun kind far => by
    cases kind
    · exact absurd hosted far
    · exact absent (early (le_antisymm (Nat.not_lt.mp far) hosted))
  have fitsClaim : AccClaimFits (rFolds children hK params seed circuits B)
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
      (rSystems children hK params seed circuits B T
        (rIdealSides children params seed circuits B T)
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words)
      Nat.one_pos 64 s.hosted claim := fun p' eq => by
    obtain rfl : p = p' := Option.some.inj (held.symm.trans eq)
    exact ⟨pending, only, rooted⟩
  exact ⟨claim, p, rfl, rfl, rfl, held, accepts,
    rNonInteractiveAccComplete_of children hK params seed circuits B T
      (rIdealSides children params seed circuits B T)
      (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words s claim p held accepts fitsClaim⟩

end Honest

open Classical in
/-- **Soundness of the non-interactive direct close before the first refresh, with 9
children.** At the deployed words and tags, the ideal step circuits and a block whose rows
from row 120,278 end within `2^26`: `RDirectCloseNonInteractiveFor` at the ideal layouts, for
every shape of the register.

The model is a uniform permutation of the `q^16` blocks, `q = 2^64 − 59`, queried forwards and
backwards, on which the final proof's sponge, the accumulators' hash trees and the
certificates' transcripts all run. The adversaries are all computations of `Qn` queries that
return a proof string and an ideal claim with at most `2^49` certificates a kind, with
`13 · (Qn + calls + rCoinCalls) + 2 ≤ 2^64`. The probability that the compiled verifier and the
ideal direct close accept a claim with no valid run of the application is at most
`3/2^53 + 16/15 · collisionValue`.

Not proved: a number for `collisionValue`, the probability that the extractor returns a
collision of a fixed Poseidon2 sponge; and the replacement of the handles by a lattice
commitment that the prover opens. The step circuits are the ideal ones. -/
def V1RDirectCloseNonInteractive : Prop :=
  AtDeployed fun params seed T =>
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
      (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)),
      120278 + B.rows.length ≤ 2 ^ 26 → ∀ s : RegisterShape,
        RDirectCloseNonInteractiveFor
          (rIdealLayout 9 nine_children params seed circuits B T lays words) s

theorem v1RDirectCloseNonInteractive : V1RDirectCloseNonInteractive :=
  fun base seed circuits B lays words _ s =>
    rDirectCloseNonInteractive_of 9 nine_children _ seed circuits B _ _ lays words _
      (fun kind => rIdealStep_sound 9 nine_children _ seed circuits B _ lays words
        (rIdeal_refresh _ seed circuits B _).2 (by norm_num) (by omega) kind)
      (rIdealStep_ranged 9 nine_children _ seed circuits B _ lays words)
      (v1RTagSeparation base seed 9 nine_children circuits B _ lays words).2.1 s

open Classical in
/-- **The same with 10 children.** -/
def V1RDirectCloseNonInteractiveTen : Prop :=
  AtDeployed fun params seed T =>
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
      (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)),
      120278 + B.rows.length ≤ 2 ^ 26 → ∀ s : RegisterShape,
        RDirectCloseNonInteractiveFor
          (rIdealLayout 10 ten_children params seed circuits B T lays words) s

theorem v1RDirectCloseNonInteractiveTen : V1RDirectCloseNonInteractiveTen :=
  fun base seed circuits B lays words _ s =>
    rDirectCloseNonInteractive_of 10 ten_children _ seed circuits B _ _ lays words _
      (fun kind => rIdealStep_sound 10 ten_children _ seed circuits B _ lays words
        (TwoSlotRIdealTen.rIdeal_refresh_ten _ seed circuits B _).2 (by norm_num) (by omega)
        kind)
      (rIdealStep_ranged 10 ten_children _ seed circuits B _ lays words)
      (v1RTagSeparation base seed 10 ten_children circuits B _ lays words).2.1 s

open Classical in
/-- **The non-interactive direct close past the first refresh, with 9 children**:
`RDirectCloseNonInteractiveAcc` at the deployed words and tags, for every circuits, block, side
gadgets, lane layouts, lane words and shape. The bound with the check has the term
`noRunValue`, which is not bounded. -/
def V1RDirectCloseNonInteractiveAcc : Prop :=
  AtDeployed fun params seed T =>
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
      (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
      (words : Slots (List ℕ)) (s : AccShape),
      RDirectCloseNonInteractiveAcc 9 nine_children params seed circuits B T Ms lays words s

theorem v1RDirectCloseNonInteractiveAcc : V1RDirectCloseNonInteractiveAcc :=
  fun base seed circuits B Ms lays words s =>
    rDirectCloseNonInteractiveAcc_of 9 nine_children _ seed circuits B _ Ms lays words
      (v1RTagSeparation base seed 9 nine_children circuits B Ms lays words).2.1 s

open Classical in
/-- **The same with 10 children.** -/
def V1RDirectCloseNonInteractiveAccTen : Prop :=
  AtDeployed fun params seed T =>
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
      (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
      (words : Slots (List ℕ)) (s : AccShape),
      RDirectCloseNonInteractiveAcc 10 ten_children params seed circuits B T Ms lays words s

theorem v1RDirectCloseNonInteractiveAccTen : V1RDirectCloseNonInteractiveAccTen :=
  fun base seed circuits B Ms lays words s =>
    rDirectCloseNonInteractiveAcc_of 10 ten_children _ seed circuits B _ Ms lays words
      (v1RTagSeparation base seed 10 ten_children circuits B Ms lays words).2.1 s

/-- **The honest non-interactive proof before the first refresh, with 9 children**:
`RNonInteractiveComplete` at the deployed words and tags. -/
def V1RNonInteractiveComplete : Prop :=
  AtDeployed (RNonInteractiveComplete 9 nine_children)

theorem v1RNonInteractiveComplete : V1RNonInteractiveComplete := fun _ _ =>
  rNonInteractiveComplete_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RNonInteractiveCompleteTen : Prop :=
  AtDeployed (RNonInteractiveComplete 10 ten_children)

theorem v1RNonInteractiveCompleteTen : V1RNonInteractiveCompleteTen := fun _ _ =>
  rNonInteractiveComplete_of 10 ten_children _ _ _

/-- **The honest non-interactive proof of a run, with 9 children.** At the deployed words and
tags, the ideal step circuits, a block that fits the light circuit with its spans from row
120,278 and column 126,071, a run on the schedule of `1 ≤ n < q` steps and a shape of the
register that hosts the run's accumulators: `HonestRunAccepted`. The run may end before its
first refresh or past it: the register of `rAccSetup` hosts an absent accumulator. -/
def V1RNonInteractiveHonestRun : Prop :=
  AtDeployed fun params seed T =>
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
      RStepFits 120278 126071 B spans →
      let X := rSteps 9 nine_children params seed circuits B T
        (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
      let R := rScheme 9 nine_children params seed circuits B T
        (rIdealSides 9 params seed circuits B T) (rIdealLays spans) words
      ∀ (_ : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
        (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
        ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
          HonestRunAccepted 9 nine_children params seed circuits B T (rIdealLays spans) words
            z0 (ω :: ωs) s

theorem v1RNonInteractiveHonestRun : V1RNonInteractiveHonestRun :=
  fun _ seed circuits B spans words fits lat z0 ω ωs valid short s hosted early =>
    rNonInteractive_honest_run 9 nine_children _ seed circuits B _ words
      Params.TwoSlot.fits_nine (rIdeal_refresh _ seed circuits B _).2
      (rIdeal_refresh _ seed circuits B _).1 rIdealRestFits spans fits lat z0 ω ωs valid short s
      hosted early

/-- **The same with 10 children.** -/
def V1RNonInteractiveHonestRunTen : Prop :=
  AtDeployed fun params seed T =>
    ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
      (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
      RStepFits 120278 126071 B spans →
      let X := rSteps 10 ten_children params seed circuits B T
        (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
      let R := rScheme 10 ten_children params seed circuits B T
        (rIdealSides 10 params seed circuits B T) (rIdealLaysTen spans) words
      ∀ (_ : ∀ kind, X.Layout kind) (z0 : X.shape.State) (ω : X.shape.Witness)
        (ωs : List X.shape.Witness), R.ScheduledRun base z0 (ω :: ωs) → (ω :: ωs).length < Q →
        ∀ s : AccShape, 1 ≤ s.hosted → (s.hosted = 1 → (ω :: ωs).length ≤ 4290) →
          HonestRunAccepted 10 ten_children params seed circuits B T (rIdealLaysTen spans)
            words z0 (ω :: ωs) s

theorem v1RNonInteractiveHonestRunTen : V1RNonInteractiveHonestRunTen :=
  fun _ seed circuits B spans words fits lat z0 ω ωs valid short s hosted early =>
    rNonInteractive_honest_run 10 ten_children _ seed circuits B _ words
      Params.TwoSlot.fits_ten (rIdeal_refresh_ten _ seed circuits B _).2
      (rIdeal_refresh_ten _ seed circuits B _).1 rIdealRestFits_ten spans fits lat z0 ω ωs valid
      short s hosted early

end ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.noninteractive_numbers
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.value_numbers
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_fq2
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.pow_card_v1
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_fq2_pow
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_four
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_named
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_seven
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_round_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_named_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rRegisterSetup_lengths_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rRegisterSetup_lengths
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rRegisterSetup_bindsOn
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rCoinError_nonneg
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_field_pow
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_block_v1
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rRegisterSetup_wireLength
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rDirectCloseNonInteractive_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_eight
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_two
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_hosted
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_accNamed
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.card_eight_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rAccSetup_lengths
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rAccSetup_wireLength
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rDirectCloseNonInteractiveAcc_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rNonInteractiveComplete_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rNonInteractiveAccComplete_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.rNonInteractive_honest_run
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.v1RDirectCloseNonInteractive
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.v1RDirectCloseNonInteractiveTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.v1RDirectCloseNonInteractiveAcc
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.v1RDirectCloseNonInteractiveAccTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.v1RNonInteractiveComplete
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.v1RNonInteractiveCompleteTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.v1RNonInteractiveHonestRun
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseNonInteractive.v1RNonInteractiveHonestRunTen
#audit_axioms ProtogaLattice.Compression.Game.CanEnsure.of_prob_one
#audit_axioms ProtogaLattice.Compression.Game.ensuring_spec
#audit_axioms ProtogaLattice.Compression.Game.compiledRun_honest
#audit_axioms ProtogaLattice.Compression.Game.honestProof_queryBound
#audit_axioms ProtogaLattice.Compression.Game.compiledVerify_honest
#audit_axioms ProtogaLattice.Compression.Game.honestProver_queryBound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.noRunValue_le_of
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.compiled_no_run_of
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.canEnsure_handles
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.handles_honest_accepted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.handles_accepts_no_run_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.handles_accepts_le_value
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.vector_handles_honest_accepted
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.card_prod_pow
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.card_draws_le
