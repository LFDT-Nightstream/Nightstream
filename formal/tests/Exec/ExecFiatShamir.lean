import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# v1's Fiat–Shamir transcript

DR-007 (`paper/decisions/DR-007-fiat-shamir-transcript.md`) fixes the order of operations and the
proof's bytes, DR-008 (`paper/decisions/DR-008-recursion-transcript.md`) the hash, and DR-027
(`paper/decisions/DR-027-stacked-claims.md`, sections 7 and 9) and DR-030
(`paper/decisions/DR-030-hybrid-encoding.md`) the step's sizes. Each `def … : Prop` states one
claim and the `theorem` after it proves it from the library (`Implementation/Transcript/FiatShamir/`). The step's
verifier, its reasons to reject and its completeness are `tests/Exec/ExecLane.lean`'s.

* `FramesInjective`: two transcripts of well-formed operations with the same bytes are equal.
* `SamplersInSets`: a challenge read from bytes lies in v1's `C = [−2, 2]^N`; the challenge
  read from five field elements is `challengeOfDraw` of them (DR-023), whose law
  `tests/Exec/ExecChallenge.lean` states; and an element of `E` read from two field elements is
  exactly them.
* `V1LaneProofLen`: at v1 the proof of the step on the lane cube (`Implementation.Folding.Lane.Computation.Step`) has 5952
  bytes, the profile's `laneProofBits / 8`. `V1LaneAccDigest`: the accumulator digest absorbs 1978
  elements of `F_q`, the profile's `laneAccElems`.
* `TabulateSound`: the code that compiled provers run in place of `withTab`, `withTab₂`,
  `withTabBy` and `withCubeTab` (`@[csimp]`) computes the same values.
* `SpongeOnPerm`: DR-008's sponge on a permutation `σ` of its states is `Spec.Transcript.Duplex.Model`'s
  computation with every call a forward query of `σ`'s oracle, for the run over a transcript and
  for the hash (DR-013, the permutation step). `V1LaneSpongeCalls`: the step's pattern has 65
  operations, its transcript makes at most 177 calls, and the accumulator digest at most 165.

Not proved: the security of the Fiat–Shamir transform in the random-oracle model. TRUST.md
(section 4) states what it rests on.
-/

namespace ProtogaLattice.Tests.ExecFiatShamir

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK ProtogaLattice.Protocols
  ProtogaLattice.Exec

/-! ## The transcript -/

/-- Two transcripts of well-formed operations with the same bytes are equal. -/
def FramesInjective : Prop :=
  ∀ os₁ os₂ : List Op, (∀ o ∈ os₁, o.WF) → (∀ o ∈ os₂, o.WF) → frames os₁ = frames os₂ → os₁ = os₂

theorem framesInjective : FramesInjective := fun _ _ h₁ h₂ h => frames_injective h₁ h₂ h

/-- A challenge read from bytes lies in `C = [−2, 2]^N`. The challenge read from five field
elements' bytes is `challengeOfDraw` of them: with `n = Σ_k x_k q^k`, coefficient `h` is digit `h`
of `n mod 5^N` in base 5, minus 2. An element of `E` read from two field elements' 16 bytes is the
pair of them. -/
def SamplersInSets : Prop :=
  (∀ (q N : ℕ) [NeZero q] [NeZero N] [Fact (1 < q)], 5 ≤ q → ∀ bs : List UInt8,
    RqC.toRq (sampleChallenge q N bs) ∈ Math.negaChallenges q N 2) ∧
  (∀ (q N : ℕ) [NeZero q], q ≤ 2 ^ 64 → ∀ xs : Fin 5 → Fin q,
    sampleChallenge q N ((List.ofFn xs).flatMap fun x => wordBytes 8 x.val) = challengeOfDraw xs) ∧
  ∀ (q r : ℕ) [NeZero q], q ≤ 2 ^ 64 → ∀ x y : Fin q,
    sampleE q r (wordBytes 8 x.val ++ wordBytes 8 y.val) = ⟨x, y⟩

theorem samplersInSets : SamplersInSets :=
  ⟨fun _ _ _ _ _ hq bs => toRq_sampleChallenge_mem hq bs,
    fun _ _ _ hq xs => sampleChallenge_elems hq xs,
    fun _ _ _ hq x y => sampleE_wordBytes hq x y⟩

/-! ## The proof's and the digest's sizes -/

/-- At v1's sizes the encoded proof of the step on the lane cube (DR-030, `Implementation.Folding.Lane.Computation.Step`) has
5952 bytes, the profile's `laneProofBits / 8` (`V1LaneSizes`): `ℓ₀ + ℓ₁ = 6 + 19` rounds of `8`
elements of `E`, the `6` values of each instance in `E`, one claim of `2` ring elements for each
instance, and `t = 1`. -/
def V1LaneProofLen : Prop :=
  stackProofLen 64 Params.v1.logN Params.v1.logM (mergedKh Params.v1.bNC Params.v1.degCCS)
      (mergedKh Params.v1.bNC Params.v1.degCCS) Params.v1.stackReads Params.v1.stackT = 5952 ∧
    stackProofLen 64 Params.v1.logN Params.v1.logM (mergedKh Params.v1.bNC Params.v1.degCCS)
      (mergedKh Params.v1.bNC Params.v1.degCCS) Params.v1.stackReads Params.v1.stackT =
        Params.v1.laneProofBits / 8

theorem v1LaneProofLen : V1LaneProofLen :=
  ⟨by decide, by decide⟩

/-- The accumulator digest on the lane cube absorbs
`(κ + 2 + t + 2) N + 2(ℓ₀ + ℓ₁) + 2(ℓ₂ + 1) + 2 s N` elements of `F_q`, the accumulator's bytes
`(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)` read as words, which at v1 is 1978, the profile's
`laneAccElems`. -/
def V1LaneAccDigest : Prop :=
  (∀ (q r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) (acc : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N),
    (laneAccBytes acc).length =
      8 * ((κ + 2 + t + 2) * N + 2 * (ℓ₀ + ℓ₁) + 2 * (ℓ₂ + 1) + 2 * (s * N))) ∧
  (Params.v1.κ + 2 + Params.v1.stackT + 2) * 64 + 2 * (Params.v1.logN + Params.v1.logM) +
      2 * (Params.v1.stackLam + 1) + 2 * (Params.v1.ccsMats * 64) =
    Params.v1.laneAccElems ∧
  Params.v1.laneAccElems = 1978 ∧
  laneAccPattern 64 Params.v1.κ Params.v1.logN Params.v1.logM Params.v1.ccsMats
      Params.v1.stackLam Params.v1.stackT =
    [Duplex.absorbPattern "acc/instance" 1978, Duplex.squeezePattern "acc/digest" kindF 4]

theorem v1LaneAccDigest : V1LaneAccDigest := by
  have h : (Params.v1.κ + 2 + Params.v1.stackT + 2) * 64 + 2 * (Params.v1.logN + Params.v1.logM) +
      2 * (Params.v1.stackLam + 1) + 2 * (Params.v1.ccsMats * 64) = 1978 := by
    decide
  refine ⟨fun q r N κ ℓ₀ ℓ₁ s ℓ₂ t acc => ?_, by decide, by decide, by rw [laneAccPattern, h]⟩
  have hK : (encodeFn (encodeFn encodeFq2 N) s acc.K).length = s * (N * 16) :=
    length_encodeFn _ _ (fun f => length_encodeFn _ 16 length_encodeFq2 N f) s acc.K
  simp only [laneAccBytes, List.length_append, RqC.length_encodeVec, RqC.length_encode,
    length_encodeFn _ 16 length_encodeFq2, length_encodeFq2, hK]
  ring

/-! ## Tabulation -/

/-- The replacements that compiled code runs for `withTab`, `withTab₂`, `withTabBy` and
`withCubeTab` hand the continuation the table itself. -/
def TabulateSound : Prop :=
  (∀ (α β : Type) (n : ℕ) (f : Fin n → α) (k : (Fin n → α) → β), withTabImpl f k = k f) ∧
  (∀ (α β : Type) (n n' : ℕ) (f : Fin n → Fin n' → α) (k : (Fin n → Fin n' → α) → β),
    withTab₂Impl f k = k f) ∧
  (∀ (α β γ : Type) (n n' : ℕ) (g : Fin n → β) (e : β → Fin n' → α)
    (k : (Fin n → Fin n' → α) → γ), withTabByImpl g e k = k fun i => e (g i)) ∧
  ∀ (α γ : Type) (n : ℕ) (T : (Fin n → Bool) → α) (k : ((Fin n → Bool) → α) → γ),
    withCubeTabImpl T k = k T

theorem tabulateSound : TabulateSound :=
  ⟨fun _ _ _ f k => by rw [← withTab_eq]; rfl, fun _ _ _ _ f k => by rw [← withTab₂_eq]; rfl,
    fun _ _ _ _ _ g e k => by rw [← withTabBy_eq]; rfl,
    fun _ _ _ T k => by rw [← withCubeTab_eq]; rfl⟩

/-! ## The sponge on a permutation -/

/-- DR-008's sponge on a permutation `σ` of its states is `Spec.Transcript.Duplex.Model`'s computation with every
call a forward query of `σ`, as the permutation oracle that DR-013's permutation step bounds
(`Proofs.Transcript.Duplex.PermOracle`) answers it: the run over any transcript from any tag, and the hash. -/
def SpongeOnPerm : Prop :=
  ∀ (q : ℕ) [NeZero q] (σ : Equiv.Perm (Exec.Duplex.Block q)) (tag : Fin q × Fin q),
    (∀ tr : Transcript, Exec.Duplex.run ⟨σ⟩ tag tr =
      ((RoK.Duplex.run (Exec.Duplex.rootOf tag) (tr.map Exec.Duplex.opOf)).mapQuery Sum.inl).run
        (PermQuery.answer σ)) ∧
    ∀ (xs : List (Fin q)) (n : ℕ), Exec.Duplex.hash ⟨σ⟩ tag xs n =
      ((RoK.Duplex.hash (Exec.Duplex.rootOf tag) xs n).mapQuery Sum.inl).run (PermQuery.answer σ)

theorem spongeOnPerm : SpongeOnPerm :=
  fun _ _ σ tag => ⟨fun tr => by rw [Exec.Duplex.run_eq, OracleComp.run_mapQuery]; rfl,
    fun xs n => by rw [OracleComp.run_mapQuery]; rfl⟩

/-- The pattern of the step on the lane cube (DR-027, section 7, at `kl = kh`) at the profile's
sizes, with a state width of `0`. -/
abbrev v1LanePattern : List Op :=
  stackStepPattern 64 Params.v1.κ Params.v1.logN Params.v1.logM
    (mergedKh Params.v1.bNC Params.v1.degCCS) (mergedKh Params.v1.bNC Params.v1.degCCS)
    Params.v1.stackReads Params.v1.stackLam Params.v1.stackT 0

/-- The permutation calls of the step on the lane cube at v1 (DR-013, the permutation step): its
pattern has 65 operations, and DR-008's sponge calls its permutation at most 177 times on any
transcript of well-formed operations with that pattern at a state width of `0`, and at most 165
times for the accumulator digest of the profile's 1978 elements, from any tag and for any
permutation. -/
def V1LaneSpongeCalls : Prop :=
  v1LanePattern.length = 65 ∧
    RoK.Duplex.calls 12 (v1LanePattern.map Exec.Duplex.patternSize) = 177 ∧
    RoK.Duplex.hashCalls 12 Params.v1.laneAccElems 4 = 165 ∧
    ∀ (q : ℕ) [NeZero q] (tag : Fin q × Fin q),
      (∀ tr : Transcript, (∀ o ∈ tr, o.WF) → tr.map Exec.Duplex.patternOp = v1LanePattern →
        (RoK.Duplex.run (Exec.Duplex.rootOf tag) (tr.map Exec.Duplex.opOf) :
          RoK.BlockComp (Fin q) 12 4 _).QueryBound 177) ∧
      ∀ xs : List (Fin q), xs.length = Params.v1.laneAccElems →
        (RoK.Duplex.hash (Exec.Duplex.rootOf tag) xs 4 : RoK.BlockComp (Fin q) 12 4 _).QueryBound 165

set_option maxRecDepth 100000 in
theorem v1LaneSpongeCalls : V1LaneSpongeCalls := by
  have hstep : RoK.Duplex.calls 12 (v1LanePattern.map Exec.Duplex.patternSize) = 177 := by
    decide
  have hacc : RoK.Duplex.hashCalls 12 Params.v1.laneAccElems 4 = 165 := by decide
  refine ⟨by decide, hstep, hacc, fun q _ tag => ⟨fun tr hwf hpat => ?_, fun xs hxs => ?_⟩⟩
  · have h := RoK.Duplex.queryBound_run (r := 12) (Exec.Duplex.rootOf tag) (tr.map Exec.Duplex.opOf)
    rwa [Exec.Duplex.calls_opOf 12 hwf, hpat, hstep] at h
  · have h := RoK.Duplex.queryBound_hash (r := 12) (Exec.Duplex.rootOf tag) xs 4
    rwa [hxs, hacc] at h

/-! ## Axiom audit: targets and every library theorem of `Implementation/Transcript/FiatShamir/` and `Foundations.Polynomials.Computation.Tabulate` -/

#audit_axioms ProtogaLattice.Tests.ExecFiatShamir.framesInjective
#audit_axioms ProtogaLattice.Tests.ExecFiatShamir.samplersInSets
#audit_axioms ProtogaLattice.Tests.ExecFiatShamir.v1LaneProofLen
#audit_axioms ProtogaLattice.Tests.ExecFiatShamir.v1LaneAccDigest
#audit_axioms ProtogaLattice.Tests.ExecFiatShamir.tabulateSound
#audit_axioms ProtogaLattice.Tests.ExecFiatShamir.spongeOnPerm
#audit_axioms ProtogaLattice.Tests.ExecFiatShamir.v1LaneSpongeCalls
-- Proofs.Transcript.FiatShamir.Spec
#audit_axioms ProtogaLattice.Exec.OpKind.ofCode?_code
#audit_axioms ProtogaLattice.Exec.length_frame
#audit_axioms ProtogaLattice.Exec.unframe_frame
#audit_axioms ProtogaLattice.Exec.frames_cons
#audit_axioms ProtogaLattice.Exec.length_frames_ge
#audit_axioms ProtogaLattice.Exec.unframesFuel_succ
#audit_axioms ProtogaLattice.Exec.unframesFuel_frames
#audit_axioms ProtogaLattice.Exec.unframes_frames
#audit_axioms ProtogaLattice.Exec.frames_injective
#audit_axioms ProtogaLattice.Exec.toRq_sampleChallenge_mem
#audit_axioms ProtogaLattice.Exec.wordValue_wordBytes_val
#audit_axioms ProtogaLattice.Exec.sampleE_wordBytes
#audit_axioms ProtogaLattice.Exec.take_drop_flatMap_wordBytes
#audit_axioms ProtogaLattice.Exec.sampleChallenge_elems
-- Foundations.Polynomials.Computation.Tabulate
#audit_axioms ProtogaLattice.Exec.arrayFn_ofFn
#audit_axioms ProtogaLattice.Exec.withTab_eq
#audit_axioms ProtogaLattice.Exec.vecFn₂_ofFn
#audit_axioms ProtogaLattice.Exec.withTab₂_eq
#audit_axioms ProtogaLattice.Exec.withTabBy_eq
-- Implementation.Transcript.FiatShamir.Rounds
#audit_axioms ProtogaLattice.Exec.length_encodeFq2
#audit_axioms ProtogaLattice.Exec.decodeFq2_eq_some_iff
#audit_axioms ProtogaLattice.Exec.length_encodeRound
#audit_axioms ProtogaLattice.Exec.decodeRound_eq_some_iff
#audit_axioms ProtogaLattice.Exec.take_append_take_append_drop
#audit_axioms ProtogaLattice.Exec.FSHash.sAbsorb_track
#audit_axioms ProtogaLattice.Exec.FSHash.sSqueeze_track
#audit_axioms ProtogaLattice.Exec.FSHash.foldl_sAbsorb_track
#audit_axioms ProtogaLattice.Exec.scRoundsS_track
#audit_axioms ProtogaLattice.Exec.ofFn_compress
#audit_axioms ProtogaLattice.Exec.foldr_add_eq_sum
#audit_axioms ProtogaLattice.Exec.foldr_map_range
#audit_axioms ProtogaLattice.Exec.toPoly_roundPoly_compress
-- Implementation.Transcript.FiatShamir.StepParts
#audit_axioms ProtogaLattice.Exec.decodePair_eq_some_iff
#audit_axioms ProtogaLattice.Exec.scRoundsProve_spec
#audit_axioms ProtogaLattice.Exec.roundBytes_eq
-- Implementation.Transcript.FiatShamir.Duplex and Spec.Transcript.Duplex.Model
#audit_axioms ProtogaLattice.Exec.Duplex.run_eq
#audit_axioms ProtogaLattice.Exec.Duplex.erase_opOf
#audit_axioms ProtogaLattice.Exec.Duplex.calls_opOf
#audit_axioms ProtogaLattice.RoK.DState.pos_fst
#audit_axioms ProtogaLattice.RoK.DState.pos_snd
#audit_axioms ProtogaLattice.RoK.Duplex.callsFrom_erase
#audit_axioms ProtogaLattice.RoK.Duplex.calls_erase
#audit_axioms ProtogaLattice.RoK.Duplex.absorbCalls_one
#audit_axioms ProtogaLattice.RoK.Duplex.absorbCalls_succ
#audit_axioms ProtogaLattice.RoK.Duplex.squeezeCalls_one
#audit_axioms ProtogaLattice.RoK.Duplex.squeezeCalls_succ
#audit_axioms ProtogaLattice.RoK.Duplex.pos_addAt
#audit_axioms ProtogaLattice.RoK.Duplex.pos_readAt
#audit_axioms ProtogaLattice.RoK.Duplex.absorbOne_ensures
#audit_axioms ProtogaLattice.RoK.Duplex.absorbOne_queryBound
#audit_axioms ProtogaLattice.RoK.Duplex.foldlM_absorbOne_ensures
#audit_axioms ProtogaLattice.RoK.Duplex.foldlM_absorbOne_queryBound
#audit_axioms ProtogaLattice.RoK.Duplex.absorb_ensures
#audit_axioms ProtogaLattice.RoK.Duplex.absorb_queryBound
#audit_axioms ProtogaLattice.RoK.Duplex.squeezeOne_ensures
#audit_axioms ProtogaLattice.RoK.Duplex.squeezeOne_queryBound
#audit_axioms ProtogaLattice.RoK.Duplex.squeeze_ensures
#audit_axioms ProtogaLattice.RoK.Duplex.squeeze_queryBound
#audit_axioms ProtogaLattice.RoK.Duplex.step_ensures
#audit_axioms ProtogaLattice.RoK.Duplex.step_queryBound
#audit_axioms ProtogaLattice.RoK.Duplex.foldlM_step_queryBound
#audit_axioms ProtogaLattice.RoK.Duplex.queryBound_run
#audit_axioms ProtogaLattice.RoK.Duplex.queryBound_hash

end ProtogaLattice.Tests.ExecFiatShamir
