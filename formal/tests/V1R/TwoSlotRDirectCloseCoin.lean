import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed
import tests.V1R.TwoSlotRDirectCloseCompact
import tests.V1R.TwoSlotRDirectCloseComposed
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the compact game of the direct close with drawn positions

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 10. The game of
`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin` and the composed bound of
`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed` at the deployed instance of variant R, with
challenges in `F_q[u]/(u^2 − 2)` and 134 positions a kind.

* `rSpotDraw_values`: **the positions' draw at 134, 132 and 131 positions.** One draw of both
  kinds' positions has a bad set of density at most `2 · rSpotDensity t`. That is at most
  `2^−119`, the size of the game's other draws, from 132 positions and not at 131, and at most
  `2^−121` at 134.
* `rCompiled_spotShare`, `rScheme_spotDraw_le`: the count's share at variant R's sizes is
  `rSpotDensity 134`, and both kinds' together is at most `2^−119`.
* `rCoinCalls`, `rCoinError`, `rCoinError_mono`, `rCoinError_values`: the calls and the error
  of the ideal direct close at given positions in closed form, below `2^−54` at `2^64` queries
  and `2^49` exported certificates a kind.
* `rScheme_coinCalls`, `rScheme_coinCloseCalls`, `rScheme_coinError_le`, `rCoin_sound`:
  `coinError` at variant R's sizes is at most `rCoinError`, and knowledge soundness there.
* `RDirectCloseCoin`, `rDirectCloseCoin_of`, `V1RDirectCloseCoin`, `V1RDirectCloseCoinTen`:
  **the game at the deployed instance.**
* `RDirectCloseCoinComposedFor`, `rDirectCloseCoinComposed_of`, `V1RDirectCloseCoinComposed`,
  `V1RDirectCloseCoinComposedTen`: **the game and the ideal extractor in one experiment.**
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseCoin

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
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.TwoSlotCertificateV1
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Tests.TwoSlotRProverExplicit ProtogaLattice.Tests.DirectCloseNumbers
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseRun
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
open ProtogaLattice.RoK.PermQuery

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The numbers -/

set_option maxRecDepth 100000 in
/-- **The positions' draw.** A draw of both kinds' `t` positions has a bad set of density at
most `2 · rSpotDensity t`. It is at most `2^−119` at 132 positions and above it at 131, and at
most `2^−121` at 134. So in the game with drawn positions 132 positions a kind are the least
for which the positions' draw is no larger than the other draws, and the deployed 134 are two
more. These are values of the count, and no attack is shown. -/
theorem rSpotDraw_values :
    2 * rSpotDensity 132 ≤ 1 / 2 ^ 119 ∧ 1 / 2 ^ 119 < 2 * rSpotDensity 131 ∧
      2 * rSpotDensity 134 ≤ 1 / 2 ^ 121 := by
  refine ⟨?_, ?_, ?_⟩ <;>
  · rw [rSpotDensity, Params.v1Modulus_eq]
    norm_num

/-- The calls of the ideal direct close at given positions with at most `bl` and `br` exported
certificates of the light and the refresh kind and `t` positions a kind: for each kind, 5922
for each exported certificate and 17 for each opened path. No sponge absorbs the message. -/
def rCoinCalls (t bl br : ℕ) : ℕ :=
  (bl * 5922 + t * 17) + (br * 5922 + t * 17)

/-- **The error of the ideal direct close of variant R at given positions, in closed form**, at
`N` queries in all and at most `bl` and `br` exported certificates of the two kinds: each
kind's step error once, `(N + (b + 1) · 5922) · 2^-120`; for each of the four trees the
capacity collisions `(N² + 8N)/(q^4 − 1)` and the digest collisions `N (N − 1)/q^4`; and for
each kind's accumulator tree the escapes `(N² + 8N)/(q^4 − 1) + (5 N (N − 1) + 8 N)/q^4`. It
does not depend on the number of positions. -/
def rCoinError (bl br N : ℕ) : ℚ :=
  ((N + bl * 5922 + 5922 : ℕ) : ℚ) * (1 / 2 ^ 120) +
    ((N + br * 5922 + 5922 : ℕ) : ℚ) * (1 / 2 ^ 120) +
    4 * (((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) + ((N * (N - 1) : ℕ) : ℚ) / (Q ^ 4 : ℕ)) +
    2 * (((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) +
      (((3 + 2) * (N * (N - 1)) + 2 * (3 + 1) * N : ℕ) : ℚ) / (Q ^ 4 : ℕ))

theorem rCoinError_mono {bl br N bl' br' N' : ℕ} (hl : bl ≤ bl') (hr : br ≤ br')
    (hN : N ≤ N') : rCoinError bl br N ≤ rCoinError bl' br' N' := by
  have h1 : N * (N - 1) ≤ N' * (N' - 1) := Nat.mul_le_mul hN (Nat.sub_le_sub_right hN 1)
  unfold rCoinError
  gcongr

theorem rCoinCalls_mono {bl br bl' br' : ℕ} (hl : bl ≤ bl') (hr : br ≤ br') :
    rCoinCalls 134 bl br ≤ rCoinCalls 134 bl' br' := by
  unfold rCoinCalls
  omega

set_option maxRecDepth 100000 in
/-- **The error at `2^64` queries of the adversary.** With the ideal verifier's own calls at
134 positions and `2^49` exported certificates a kind, the closed form is below `2^−54`, and
the queries in all are at most `2^66`. -/
theorem rCoinError_values :
    rCoinError (2 ^ 49) (2 ^ 49) (2 ^ 64 + rCoinCalls 134 (2 ^ 49) (2 ^ 49)) < 1 / 2 ^ 54 ∧
      2 ^ 64 + rCoinCalls 134 (2 ^ 49) (2 ^ 49) ≤ 2 ^ 66 := by
  refine ⟨?_, by norm_num [rCoinCalls]⟩
  rw [rCoinError, rCoinCalls, Params.v1Modulus_eq]
  norm_num

/-! ## The count and the calls on the compiled step -/

section Compiled

variable {κ : ℕ} (S : EquationSystem (ZMod Q) 26 κ (2 ^ 21)) (T : V1Tags) (tags : List ℕ)
  (kind : CircuitKind)

/-- **The count's share at variant R's sizes is `rSpotDensity 134`.** -/
theorem rCompiled_spotShare :
    (rCompiled S T).spotShare (rSpot tags kind) = ((rSpotDensity 134 : ℚ) : ℝ) := by
  have h : (rCompiled S T).spotShare (rSpot tags kind) =
      (((2 ^ 25 - 15728640 - 1 : ℕ) : ℝ) / (2 ^ 25 : ℕ)) ^ 134 *
        (1 + (2 ^ 25 : ℝ) / Fintype.card (ZMod Q)) ^ 134 := rfl
  rw [h, card_v1Field, rSpotDensity]
  push_cast
  ring

/-- The decider's checks at 134 given positions make 2,278 calls: 17 for each path of 16
steps. -/
theorem rCompiled_coinCalls (S : EquationSystem (ZMod Q) 26 (4 + 4) (2 ^ 21)) :
    (rCompiled S T).coinCalls (rSpot tags kind) 12 = 134 * 17 := by
  have hpath : ∀ n d : ℕ, Duplex.hashCalls 12 n d = (n - 1) / 12 + (d + 12 - 1) / 12 :=
    fun n d => hashCalls_eq (by norm_num) n d
  rw [CompiledStep.coinCalls, SpongeTree.pathCalls]
  simp only [hpath]
  change 134 * ((4 - 1) / 12 + (4 + 12 - 1) / 12 + 16 * ((3 * 4 - 1) / 12 + (4 + 12 - 1) / 12)) =
    134 * 17
  norm_num

end Compiled

/-! ## The ideal direct close at given positions at `rScheme` -/

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

/-- **Both kinds' positions in one draw have a bad set of density at most `2^−119`** at variant
R's sizes and 134 positions a kind (`DirectCloseCoin.Fits.spot`). -/
theorem rScheme_spotDraw_le :
    ((𝐑).steps .light).spotShare (rSpot tags .light) +
        ((𝐑).steps .refresh).spotShare (rSpot tags .refresh) ≤ 1 / 2 ^ 119 := by
  have share : ∀ kind, ((𝐑).steps kind).spotShare (rSpot tags kind) =
      ((rSpotDensity 134 : ℚ) : ℝ) := fun kind =>
    rCompiled_spotShare (rSystems children hK params seed circuits B T Ms lays words kind)
      (rKindTags T kind) tags kind
  have h := (Rat.cast_le (K := ℝ)).mpr rSpotDraw_values.2.2
  push_cast at h
  rw [share, share]
  refine le_trans (le_of_eq (by ring)) (h.trans ?_)
  norm_num

theorem rScheme_coinCalls (kind : CircuitKind) :
    ((𝐑).steps kind).coinCalls (rSpot tags kind) 12 = 134 * 17 :=
  rCompiled_coinCalls (rKindTags T kind) tags kind
    (rSystems children hK params seed circuits B T Ms lays words kind)

/-- The calls of the ideal direct close at given positions at variant R's sizes are
`rCoinCalls` at 134 positions. -/
theorem rScheme_coinCloseCalls (bound : CircuitKind → ℕ) :
    coinCloseCalls (𝐑).steps (rSpot tags) 12 bound =
      rCoinCalls 134 (bound .light) (bound .refresh) := by
  rw [coinCloseCalls, coinKindCalls, coinKindCalls, rScheme_verifyCalls, rScheme_verifyCalls,
    rScheme_coinCalls, rScheme_coinCalls]
  rfl

/-- **`coinError` at variant R's sizes is at most its closed form**, up to `2^66` queries in
all. -/
theorem rScheme_coinError_le (bound : CircuitKind → ℕ) {N : ℕ} (hN : N ≤ 2 ^ 66) :
    coinError (𝐑).steps 12 (rDirectRoots tags T) rStepError bound N ≤
      ((rCoinError (bound .light) (bound .refresh) N : ℚ) : ℝ) := by
  have hc : Fintype.card (ZMod Q) = Q := card_v1Field
  have hesc := (Rat.cast_le (K := ℝ)).mpr (v1TreeEscapeShare_le (card_rDirectRoots_le tags T)
    (hN.trans (by norm_num)))
  have hB : N ≤ Fintype.card (ZMod Q) ^ 12 := by
    refine hN.trans ?_
    rw [hc, Params.v1Modulus_eq]
    norm_num
  have hC : 2 ≤ Fintype.card (ZMod Q) ^ 4 := by
    rw [hc, Params.v1Modulus_eq]
    norm_num
  have hroots : ((N ^ 2 + #(rDirectRoots tags T) * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) ≤
      ((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) := by
    refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
    exact_mod_cast Nat.add_le_add_left (Nat.mul_le_mul_right N (card_rDirectRoots_le tags T)) _
  have hcoin : ∀ kind, permEscapeSum (((𝐑).steps kind).coinEscBound 12 #(rDirectRoots tags T))
      (Fintype.card (Block (ZMod Q) 12 4)) 0 N ≤
      ((N ^ 2 + 8 * N : ℕ) : ℚ) / (Q ^ 4 - 1 : ℕ) +
        (((3 + 2) * (N * (N - 1)) + 2 * (3 + 1) * N : ℕ) : ℚ) / (Q ^ 4 : ℕ) := fun kind => by
    have h := coinEscSum_le (Z := (𝐑).steps kind) (r := 12) #(rDirectRoots tags T) hB hC
      (show 4 ≤ 12 by norm_num)
    rw [hc] at h
    exact h.trans (add_le_add hroots le_rfl)
  have hl := (Rat.cast_le (K := ℝ)).mpr (hcoin .light)
  have hr := (Rat.cast_le (K := ℝ)).mpr (hcoin .refresh)
  have hfresh : ∀ kind, ((𝐑).steps kind).fresh.digest = 4 := fun _ => rfl
  have hacc : ∀ kind, ((𝐑).steps kind).acc.digest = 4 := fun _ => rfl
  rw [coinError, CompiledStep.chainFirstError, CompiledStep.chainFirstError, rScheme_verifyCalls,
    rScheme_verifyCalls, hfresh, hfresh, hacc, hacc, rCoinError]
  simp only [rStepError]
  push_cast at hesc hl hr ⊢
  linarith

open Classical in
/-- **Knowledge soundness of the ideal direct close at given positions, at variant R's sizes.**
Let each kind's step circuit be sound for its layout with no check of a certificate, and the
layouts read depths below `q`. For an adversary of at most `n ≤ 2^64` forward and backward
queries to the permutation and at most `2^49` exported certificates a kind, the permutations on
which the ideal direct close accepts the adversary's claim at the positions of its lists, each
spot opening is spot-checked against the word under a root fixed on the adversary's trace, and
the extractor returns neither the witnesses of a valid run from `z_0` to `z_n` nor a collision
of a fixed Poseidon2 sponge are at most `rCoinError` at the adversary's and the verifier's
queries, which is below a `2^-54` share. -/
theorem rCoin_sound (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind))
    (A : OracleComp (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4)
      ((𝐑).DirectCloseCoinIdealClaim (rSpot tags)))
    {n : ℕ} (hA : A.QueryBound n)
    (hn : n ≤ 2 ^ 64) (bound : CircuitKind → ℕ) (hb : ∀ kind, bound kind ≤ 2 ^ 49) :
    (#{σ : Perm (Block (ZMod Q) 12 4) |
        (𝐑).DirectCloseCoinIdealAccepts (rSpot tags) σ bound (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            ((𝐑).steps kind).SpotAnchored (rSpot tags kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ (𝐑).IdealValid (A.run (answer σ)).1.1.statement
          ((𝐑).directExtractionOf (rSpot tags) L rStepCode (rStepCorrector RField)
            ((logGame A (coinCheckM (F := ZMod Q) (K := RField) bound)).trace (answer σ))
            (A.run (answer σ)).1)} : ℝ) ≤
      ((rCoinError (bound .light) (bound .refresh)
        (n + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) *
        (Fintype.card (Block (ZMod Q) 12 4)).factorial ∧
      rCoinError (bound .light) (bound .refresh)
        (n + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54 := by
  have hcalls : rCoinCalls 134 (bound .light) (bound .refresh) ≤
      rCoinCalls 134 (2 ^ 49) (2 ^ 49) := rCoinCalls_mono (hb .light) (hb .refresh)
  have hN : n + rCoinCalls 134 (bound .light) (bound .refresh) ≤ 2 ^ 66 :=
    (Nat.add_le_add hn hcalls).trans rCoinError_values.2
  have h := (𝐑).coinClose_knowledgeSound_trace (Ds := rSpot tags) (lay := L)
    (roots := rDirectRoots tags T) sound ranged
    (rSteps_compiles children hK params seed circuits B T Ms lays words) cap_lt
    (by norm_num [Params.v1Modulus])
    (rScheme_stepSound children hK params seed circuits B T Ms lays words)
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by simp [rDirectRoots, rRoots, rScheme_steps, rCompiled, rKindTags])
    (fun _ => by show 4 ≤ 12; norm_num) (fun _ => by show 0 < 4; norm_num)
    (fun _ => by show 4 ≤ 12; norm_num) (fun _ => by show 3 * 4 ≤ 12; norm_num) (by norm_num)
    (fun _ => by show 0 < 4; norm_num) (fun _ => by show 0 < 164; norm_num) hA bound
  rw [rScheme_coinCloseCalls] at h
  exact ⟨h.trans (mul_le_mul_of_nonneg_right
      (rScheme_coinError_le children hK params seed circuits B T Ms lays words tags bound hN)
      (Nat.cast_nonneg _)),
    lt_of_le_of_lt (rCoinError_mono (hb .light) (hb .refresh) (Nat.add_le_add hn hcalls))
      rCoinError_values.1⟩

end Scheme

/-! ## The game at the deployed instance -/

/-- **The compact game of the direct close of variant R with drawn positions** at `children`
children. At a parameter list, a seed and five tags, take any circuits, block, side gadgets,
lane layouts and lane words, and variant R over them.

* **The field and the positions.** The challenges are in `F_q[u]/(u^2 − 2)`, of `q^2` elements,
  and the verifier draws 134 field elements a kind for the positions.
* For every type `Shown` of clear values, every permutation `O` and every setup `S` of the game
  with drawn positions on `O` with at most 150 coordinates, whose one batch has at most 300 for
  rounds, degree and members together at every view, and whose register has at most 298 lanes
  and named values together:
  * **The draws fit** with error at most `2^−119`, the positions' draw among them.
  * **Knowledge with ideal openings.** A prover with `queries` queries in the state-restoration
    experiment makes the verifier accept a transcript that lacks the relaxed predicate
    `DirectCloseRelaxed` on `O` at its drawn elements, or is not spot-checked against the word
    that its first message declares, with probability at most `queries / 2^119`.
  * **Knowledge with Akita's openings.** Under DR-028's `OpeningKnowledge` for this game and
    that event, with the error `εAkita`, each prover wins with probability at most
    `queries / 2^119 + εAkita`.
  * **Composition with ideal openings**: for every property `Fails` of a transcript, the
    verifier accepts a failing transcript with probability at most `queries / 2^119` more than
    the probability that a failing transcript has what the game shows.
  * **The ideal final verifier at the drawn positions.** With certificates within the bound
    that verify on `O` and open the export digests, a claim with the relaxed predicate is
    accepted by `DirectCloseCoinIdealAccepts`.
  * **Completeness at the level of the claims.** For a claim with the relaxed predicate at the
    drawn elements whose accumulators' messages are systematic, messages of the setup that hold
    the honest two tables at the drawn positions, and a first message that declares each
    accumulator's codeword: the transcript holds the claim, has the parts that the argument
    shows at every challenge, and no challenge before the sum-check is bad.
  * **The compact game's setup.** `S.toCompact` is a setup of the game of
    `RDirectCloseCompact` with the same sizes.

`εAkita` has no number. No setup is constructed here: the register's binding at every choice of
positions (`DirectCloseCoin.binds`), the declared word, the bundled sum's rounds and the batch
are fields of the setup. -/
def RDirectCloseCoin (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    let R := rScheme children hK params seed circuits B T Ms lays words
    Fintype.card (Fq2 Q 2) = Q ^ 2 ∧
    (∀ kind, (rSpot params kind).queries = 134) ∧
    ∀ (Shown : Type) (O : Block (ZMod Q) 12 4 → Block (ZMod Q) 12 4)
      (S : R.DirectCloseCoin (rSpot params) Shown O (Fq2 Q 2)),
      S.coords ≤ 150 →
      (∀ V, (S.batch V).n + S.degree + (S.batch V).members ≤ 300) →
      S.lanes + S.values + 2 ≤ 300 →
      S.Fits (1 / 2 ^ 119) ∧
      (∀ (st : Strategy (Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2)))))
        (queries : ℕ),
        prob st (restore S.game queries [])
          (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
            R.DirectCloseRelaxed (rSpot params) O t.coins.lists t.close.claim ∧
              SpotChecked t) ≤ queries * (1 / 2 ^ 119)) ∧
      (∀ (Real : Type) (winsOf : Real → ℝ) (queries : ℕ) (εAkita : ℝ),
        OpeningKnowledge S.game winsOf
            (fun res => ¬ ∀ a, res = some a → ∀ t, a = some t →
              R.DirectCloseRelaxed (rSpot params) O t.coins.lists t.close.claim ∧
                SpotChecked t) queries εAkita →
          ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) + εAkita) ∧
      (∀ (Fails : R.CoinTranscript (rSpot params) (Fq2 Q 2) → Prop)
        (st : Strategy (Option (Option (R.CoinTranscript (rSpot params) (Fq2 Q 2)))))
        (queries : ℕ),
        prob st (restore S.game queries []) (DirectCloseCoin.AcceptsFailing Fails) ≤
          queries * (1 / 2 ^ 119) +
            prob st (restore S.game queries []) (DirectCloseCoin.RelaxedFailing O Fails)) ∧
      (∀ (claim : R.DirectCloseClaim (rSpot params)) (l : CircuitKind → List (ZMod Q))
        (bound : CircuitKind → ℕ) (certs : ∀ kind, List (R.Cert kind)),
        R.DirectCloseRelaxed (rSpot params) O l claim →
        (∀ p, claim.proof = some p →
          (∀ kind, (certs kind).length ≤ bound kind) ∧
            (∀ kind, ∀ C ∈ certs kind, R.Verified O kind C) ∧
            ∀ kind, chainDigest (R.expHash kind) ((certs kind).map R.stmt) =
              p.running.2.exp.get kind) →
        R.DirectCloseCoinIdealAccepts (rSpot params) O bound ((claim, certs), l)) ∧
      (∀ (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps (rSpot params)))
        (coeffs : CircuitKind → Fin (2 ^ 21) → RField) (steps : ℕ) (z0 zn : R.types.State)
        (x : SpotCoins (rSpot params)),
        R.DirectCloseRelaxed (rSpot params) O x.lists ⟨steps, z0, zn, some p⟩ →
        (∀ kind a W, p.close.acc kind = some (a, W) →
          W.msg = sysMessage S.generator (coeffs kind)) →
        ∀ (f : S.First) (m : S.Main), S.opening f = honestOpening p coeffs steps z0 zn →
          S.body f m = honestCoinBody p (R.placesAt (rSpot params) x.lists) →
          (∀ kind a W, p.close.acc kind = some (a, W) →
            S.word f kind = (R.steps kind).step.code.encode W.msg) →
          ∀ (point : Fin 21 → Fq2 Q 2) (batch : Fq2 Q 2),
            (S.transcript f point m batch).claim = ⟨steps, z0, zn, some p⟩ ∧
            (LaneChecked (S.transcript f point m batch) ∧
              PathsOpenAt O (R.placesAt (rSpot params) x.lists)
                (S.transcript f point m batch) ∧
              Bundled (S.transcript f point m batch) ∧
              JointClaimedAt S.generator (R.placesAt (rSpot params) x.lists)
                (S.transcript f point m batch) ∧
              JointAcceptedAt S.generator (R.placesAt (rSpot params) x.lists)
                (S.transcript f point m batch)) ∧
            S.spotExceptions f = ∅ ∧
            pointExceptions (E := Fq2 Q 2) S.generator (S.opening f) = ∅ ∧
            batchExceptionsAt S.generator (R.placesAt (rSpot params) x.lists) (S.opening f)
              point (S.body f m) = ∅ ∧
            S.toCompact.mixBad (S.transcript f point m batch) = ∅) ∧
      S.toCompact.Fits (1 / 2 ^ 119)

theorem rDirectCloseCoin_of (children : ℕ) (hK : children + 1 < 2 ^ 32)
    (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RDirectCloseCoin children hK params seed T := by
  intro circuits B Ms lays words R
  refine ⟨Fq2.card _ _, fun _ => rfl, fun Shown O S coords shared main => ?_⟩
  have hval : ∀ kind, Function.Injective (R.steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits : S.Fits (1 / 2 ^ 119) :=
    DirectCloseCoin.Fits.of_sizes S three_hundred_le
      (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words params)
      (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num) (by omega) shared main
  exact ⟨fits, fun st queries => S.sound fits hval hlt st queries,
    fun Real winsOf queries εAkita akita real =>
      S.real_sound fits hval hlt winsOf queries εAkita akita real,
    fun Fails st queries => S.composed fits hval hlt Fails st queries,
    fun claim l bound certs relaxed exports =>
      (R.directCloseCoinIdealAccepts_iff O bound certs l claim).mpr ⟨relaxed, exports⟩,
    fun p coeffs steps z0 zn x relaxed systematic f m first body declared point batch =>
      S.honest_complete relaxed systematic first body declared point batch,
    DirectCloseCompact.Fits.of_sizes S.toCompact three_hundred_le (by norm_num)
      (by change 134 + 134 + 2 ≤ 300; norm_num) (by change S.coords + S.coords ≤ 300; omega)
      shared main⟩

/-- **The compact game of the direct close of variant R with drawn positions, with 9
children.** -/
def V1RDirectCloseCoin : Prop :=
  AtDeployed (RDirectCloseCoin 9 nine_children)

theorem v1RDirectCloseCoin : V1RDirectCloseCoin := fun _ _ =>
  rDirectCloseCoin_of 9 nine_children _ _ _

/-- **The same with 10 children.** -/
def V1RDirectCloseCoinTen : Prop :=
  AtDeployed (RDirectCloseCoin 10 ten_children)

theorem v1RDirectCloseCoinTen : V1RDirectCloseCoinTen := fun _ _ =>
  rDirectCloseCoin_of 10 ten_children _ _ _

/-! ## The game and the ideal extractor in one experiment -/

/-- **The composed bound of the game with drawn positions and the ideal direct close**, for
variant R `R` at its sizes and the layouts `L`, with 134 positions a kind, **on a setup** `S σ`
of the game with drawn positions on every permutation `σ` of the certificates and the
accumulators' trees, whose sizes are at most 300.

Take an experiment `I` of
at most `n ≤ 2^64` forward and backward queries to `σ` that on each `σ` is a run of the
state-restoration experiment of `(S σ).withLog.game` with `queries` restorations whose named
positions are `LogLegal`, and a bound of at most `2^49` exported certificates a kind.

What the run restricts: each first message that the experiment names carries a list of queries
that the experiment has asked, on which each accumulator's root is fixed (`RootFixed`), and the
declared word is the one read from that list (the committed oracle read from the query table,
ePrint 2016/116). An experiment that sends a root that none of its queries fixes is not
covered. The permutation is uniform (the ideal-permutation model, ePrint 2025/536).

* **Ideal openings.** The probability of `CoinExtractionFails`, over a uniform `σ` and the
  verifier's coins, is at most `queries / 2^119 + rCoinError` at `n` queries plus the ideal
  verifier's. The event: the experiment ends with an accepted transcript, the prover's exported
  certificates for the transcript's clear claim are within the bound, verify on `σ` and open
  the export digests, and the extractor returns neither a valid run from `z_0` to `z_n` nor a
  collision of a fixed Poseidon2 sponge. The event does not mention the declared word.
* `rCoinError` there is below `2^−54`.
* **Akita's openings.** Under `OracleRestoreKnowledge` for these games, the legality `LogLegal`
  and that event with the error `εAkita`, each prover has the event with probability at most
  `queries / 2^119 + rCoinError + εAkita`. The experiment with ideal openings must be a run
  with legal positions.

The positions' draw is inside `queries / 2^119`: it costs one count for each restoration, where
the sponge of `RDirectCloseComposedFor` costs one for each query of the permutation. `εAkita`
has no number, and the register is on a uniform permutation. -/
def RDirectCloseCoinComposedOn {children : ℕ} {hK : children + 1 < 2 ^ 32} {params : List ℕ}
    {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)} {B : Block Q 4}
    {T : V1Tags} {Ms : CircuitKind → SideGadget} {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)}
    {words : Slots (List ℕ)} (tags : List ℕ)
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind)
    {Shown : Type} (S : ∀ σ : Perm (Block (ZMod Q) 12 4),
      (rScheme children hK params seed circuits B T Ms lays words).DirectCloseCoin (rSpot tags)
        Shown σ (Fq2 Q 2)) : Prop :=
  let R := rScheme children hK params seed circuits B T Ms lays words
  ∀ (Y : Type) (res : Y → Option (Option (R.CoinTranscript (rSpot tags) (Fq2 Q 2))))
      (claimOf : Y → R.DirectCloseIdealClaim (rSpot tags)) (n queries : ℕ), n ≤ 2 ^ 64 →
    ∀ bound : CircuitKind → ℕ, (∀ kind, bound kind ≤ 2 ^ 49) →
      (∀ I : Interaction (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4) Y,
        I.QueryBound n →
        (∀ σ, Interaction.Restores (answer σ) res (S σ).withLog.game (S σ).LogLegal [] queries
          [] I) →
        Interaction.share (fun σ : Perm (Block (ZMod Q) 12 4) => answer σ) I
            (R.CoinExtractionFails L rStepCode (rStepCorrector RField) bound res claimOf) ≤
          queries * (1 / 2 ^ 119) +
            ((rCoinError (bound .light) (bound .refresh)
              (n + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ)) ∧
      rCoinError (bound .light) (bound .refresh)
        (n + rCoinCalls 134 (bound .light) (bound .refresh)) < 1 / 2 ^ 54 ∧
      ∀ (Real : Type) (winsOf : Real → ℝ) (εAkita : ℝ),
        OracleRestoreKnowledge (fun σ : Perm (Block (ZMod Q) 12 4) => answer σ) res
            (fun σ => (S σ).withLog.game) (fun σ => (S σ).LogLegal) winsOf
            (R.CoinExtractionFails L rStepCode (rStepCorrector RField) bound res claimOf) n
            queries εAkita →
          ∀ real, winsOf real ≤ queries * (1 / 2 ^ 119) +
            ((rCoinError (bound .light) (bound .refresh)
              (n + rCoinCalls 134 (bound .light) (bound .refresh)) : ℚ) : ℝ) + εAkita

/-- **The composed bound for every setup with sizes of at most 300**:
`RDirectCloseCoinComposedOn` at every type of clear values and every setup `S σ` on every
permutation with at most 150 coordinates, whose one batch has at most 300 for rounds, degree
and members together and whose register has at most 298 lanes and named values together. No
setup is constructed here; `tests/V1R/TwoSlotRDirectCloseSetup.lean` has one for a run with no
hash accumulator. -/
def RDirectCloseCoinComposedFor {children : ℕ} {hK : children + 1 < 2 ^ 32} {params : List ℕ}
    {seed : List UInt8} {circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)} {B : Block Q 4}
    {T : V1Tags} {Ms : CircuitKind → SideGadget} {lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)}
    {words : Slots (List ℕ)} (tags : List ℕ)
    (L : ∀ kind, (rScheme children hK params seed circuits B T Ms lays words).Layout kind) :
    Prop :=
  ∀ (Shown : Type) (S : ∀ σ : Perm (Block (ZMod Q) 12 4),
      (rScheme children hK params seed circuits B T Ms lays words).DirectCloseCoin (rSpot tags)
        Shown σ (Fq2 Q 2)),
    (∀ σ, (S σ).coords ≤ 150) →
    (∀ σ V, ((S σ).batch V).n + (S σ).degree + ((S σ).batch V).members ≤ 300) →
    (∀ σ, (S σ).lanes + (S σ).values + 2 ≤ 300) → RDirectCloseCoinComposedOn tags L S

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words

theorem rDirectCloseCoinComposed_of (L : ∀ kind, (𝐑).Layout kind)
    (sound : ∀ kind, (𝐑).StepSound kind (L kind) fun _ _ => True)
    (ranged : ∀ kind, (𝐑).StepRanged kind (L kind)) : RDirectCloseCoinComposedFor tags L := by
  intro Shown S coords shared main Y res claimOf n queries hn bound hb
  have hval : ∀ kind, Function.Injective ((𝐑).steps kind).val := fun _ => ZMod.val_injective Q
  have hlt : ∀ kind x, ((𝐑).steps kind).val x < Fintype.card (ZMod Q) := fun _ x => by
    rw [card_v1Field]
    exact ZMod.val_lt x
  have fits (σ : Perm (Block (ZMod Q) 12 4)) : (S σ).Fits (1 / 2 ^ 119) :=
    DirectCloseCoin.Fits.of_sizes (S σ) three_hundred_le
      (rScheme_spotDraw_le children hK params seed circuits B T Ms lays words tags)
      (by norm_num) (by change 134 + 134 + 2 ≤ 300; norm_num) (by have := coords σ; omega)
      (shared σ) (main σ)
  have ideal (I : Interaction (PermQuery (Block (ZMod Q) 12 4)) (Block (ZMod Q) 12 4) Y)
      (hI : I.QueryBound n)
      (runs : ∀ σ, Interaction.Restores (answer σ) res (S σ).withLog.game (S σ).LogLegal []
        queries [] I) :=
    DirectCloseCoin.composed_extraction bound
      (fun A hA => (rCoin_sound children hK params seed circuits B T Ms lays words tags L
        sound ranged A hA hn bound hb).1) S fits hval hlt res claimOf I hI queries runs
  have hcalls : rCoinCalls 134 (bound .light) (bound .refresh) ≤
      rCoinCalls 134 (2 ^ 49) (2 ^ 49) := rCoinCalls_mono (hb .light) (hb .refresh)
  refine ⟨ideal, lt_of_le_of_lt (rCoinError_mono (hb .light) (hb .refresh)
    (Nat.add_le_add hn hcalls)) rCoinError_values.1, fun Real winsOf εAkita akita real => ?_⟩
  obtain ⟨I, hI, runs, simulated⟩ := akita real
  exact simulated.trans (add_le_add_left (ideal I hI runs) _)

end Scheme

/-- The statement of `V1RDirectCloseCoinComposed` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseCoinComposedAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseCoinComposedFor params
      (rIdealLayout 9 nine_children params seed circuits B T lays words)

theorem v1RDirectCloseCoinComposedAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseCoinComposedAt params seed T := fun circuits B lays words _ =>
  rDirectCloseCoinComposed_of 9 nine_children params seed circuits B T _ lays words params _
    (fun kind => rIdealStep_sound 9 nine_children params seed circuits B T lays words
      (rIdeal_refresh params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 9 nine_children params seed circuits B T lays words)

/-- **The game with drawn positions composed with the ideal direct close, in one experiment
over the permutation and the coins, with 9 children.** At the deployed words and tags and the
ideal step circuits of `V1RDirectCloseSound`, for a block whose rows from row 120,278 end
within `2^26`: `RDirectCloseCoinComposedFor` at the ideal layouts. The term `queries / 2^119`
is the game's, with the positions' draw in it; `rCoinError` below `2^−54` is the ideal direct
close's at the experiment's queries; and `εAkita` is the opening's.

Scope. The step circuits are the ideal ones, whose refresh circuit exports a certificate's
statement and checks none. The event names the exported certificates, which the game does not
bind. It does not mention the declared word: the experiment is a run with legal positions of
the game whose first message carries a list of queries, on which each accumulator's root is
fixed (`RootFixed`), and an experiment that sends a root that none of its queries fixes is not
covered. It is not a bound on accepting a false statement. The register is a setup on every
permutation:
the deployed register is on the fixed Poseidon2, where the statement is the open proposition.
The count is for interactive coins: no theorem here is about their Fiat-Shamir compilation. -/
def V1RDirectCloseCoinComposed : Prop :=
  AtDeployed V1RDirectCloseCoinComposedAt

theorem v1RDirectCloseCoinComposed : V1RDirectCloseCoinComposed := fun _ _ =>
  v1RDirectCloseCoinComposedAt _ _ _

/-- The statement of `V1RDirectCloseCoinComposedTen` at a parameter list, a seed and any five
tags. -/
def V1RDirectCloseCoinComposedTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    RDirectCloseCoinComposedFor params
      (rIdealLayout 10 ten_children params seed circuits B T lays words)

theorem v1RDirectCloseCoinComposedTenAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    V1RDirectCloseCoinComposedTenAt params seed T := fun circuits B lays words _ =>
  rDirectCloseCoinComposed_of 10 ten_children params seed circuits B T _ lays words params _
    (fun kind => rIdealStep_sound 10 ten_children params seed circuits B T lays words
      (rIdeal_refresh_ten params seed circuits B T).2 (by norm_num) (by omega) kind)
    (rIdealStep_ranged 10 ten_children params seed circuits B T lays words)

/-- **The same with 10 children**, for a block whose rows from row 120,278 end within
`2^26`. -/
def V1RDirectCloseCoinComposedTen : Prop :=
  AtDeployed V1RDirectCloseCoinComposedTenAt

theorem v1RDirectCloseCoinComposedTen : V1RDirectCloseCoinComposedTen := fun _ _ =>
  v1RDirectCloseCoinComposedTenAt _ _ _

end ProtogaLattice.Tests.TwoSlotRDirectCloseCoin

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rSpotDraw_values
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rCoinError_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rCoinCalls_mono
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rCoinError_values
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rCompiled_spotShare
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rCompiled_coinCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rScheme_spotDraw_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rScheme_coinCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rScheme_coinCloseCalls
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rScheme_coinError_le
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rCoin_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rDirectCloseCoin_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.v1RDirectCloseCoin
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.v1RDirectCloseCoinTen
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.rDirectCloseCoinComposed_of
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.v1RDirectCloseCoinComposedAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.v1RDirectCloseCoinComposed
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.v1RDirectCloseCoinComposedTenAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseCoin.v1RDirectCloseCoinComposedTen
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.spotAcceptsOn_iff_at
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.spotAcceptsAt_coinOpen
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.run_coinDecideM
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.mem_trace_coinDecideM_path
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.queryBound_coinDecideM
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.card_coinBad_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.coinBad_density_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.card_coinEsc_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.card_coinEscapes_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.coinEscBound_le_spot
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.coinEscSum_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.readAcc_append_of_rootFixed
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.readAcc_eq_of_spotAcceptsAt
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.near_of_coinDecideM
#audit_axioms ProtogaLattice.Protocols.IVC.run_coinKindCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_coinKindCheckM_exports
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_coinKindCheckM_acc
#audit_axioms ProtogaLattice.Protocols.IVC.queryBound_coinKindCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.run_coinCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.mem_trace_coinCheckM_kind
#audit_axioms ProtogaLattice.Protocols.IVC.queryBound_coinCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.coin_good_of_not_bad
#audit_axioms ProtogaLattice.Protocols.IVC.coinExtractionOf_valid
#audit_axioms ProtogaLattice.Protocols.IVC.coinClose_knowledgeSound_trace
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.directCloseAccepts_iff_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.CompactView.of_eq_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.pathsOpen_of_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.jointAccepted_of_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.directCloseRelaxed_of_checks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.honestAt_claim
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.honest_checks_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.card_kindBatchExceptionsAt_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.batchExceptionsAt_density
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.argument_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.argument_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.kindSpotExceptions_density
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.spotExceptions_density
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.real_sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.composed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.composed_real
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.honest_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.bad_of_no_accumulator
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Fits.of_sizes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.directCloseCoinIdealAccepts_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coinClose_knowledgeSound_trace
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.spotAnchored_of_wordAnchored
#audit_axioms ProtogaLattice.Compression.Game.walk_ends
#audit_axioms ProtogaLattice.Compression.Game.Interaction.Restores.plays
#audit_axioms ProtogaLattice.Compression.Game.Interaction.Restores.prob_unkept
#audit_axioms ProtogaLattice.Compression.Game.Interaction.Restores.prob_not_le
#audit_axioms ProtogaLattice.Compression.Game.Interaction.Restores.prob_le_add
#audit_axioms ProtogaLattice.Compression.Game.Interaction.share_le_add
#audit_axioms ProtogaLattice.Compression.Game.Interaction.share_le_of_computation
#audit_axioms ProtogaLattice.Compression.Game.RestoreKnowledge.transfer
#audit_axioms ProtogaLattice.Compression.Game.OracleRestoreKnowledge.transfer
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.walk_anchored
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.withLog_fits
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.restores_anchored
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.restores_le_add
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.anchored_extraction_share_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.anchored_extraction_knowledge
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.extraction_at
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.composed_extraction
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coin_composed_knowledge
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coin_composed_knowledge_real
