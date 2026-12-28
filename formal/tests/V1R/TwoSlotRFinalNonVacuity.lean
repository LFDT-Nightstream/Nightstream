import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalClear
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalMilestone
import tests.V1R.TwoSlotRFinalComposition
import tests.V1R.TwoSlotRDirectCloseCompressedHonest
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the final verifier and its bound are not empty

Decision record: `paper/decisions/DR-050-final-composition.md`.

An earlier form of `v1_final_composition` had a codec of the committed game among its
parameters while the first message of that game held a step count in `ℕ`. No such codec
exists, so the final verifier accepted nothing and the bound held at 0 with no hypothesis.
The clear parts are now bounded in their types. This file is the regression test: each
theorem states the opposite of one of the facts that held of the earlier form.

* `v1_final_codec_exists`: **a codec of the committed game exists** at the v1 sizes, for
  every finite commitments and every codable opening argument.
* `v1_final_verify_accepts_every`, `v1_acceptAll_verify_accepts_every`: **the final verifier
  accepts a proof string** for the statement of a run of every length `1 ≤ n < q`, at the
  reference block, with every complete opening argument, and so with the one that accepts
  everything.
* `v1_rejectAll_bound`: **a bound below 1 with all four statements proved is reached by the
  opening argument that rejects everything**, so such a bound alone is no milestone.
* `v1_final_break_occurs`: **the event of the bound happens** for the opening argument that
  accepts everything.
* `v1_final_parameters_inhabited`: **the parameters of `v1_final_composition` are inhabited
  together with its four statements**, at errors 1, and a machine that the profile admits
  reaches the event with probability 1 there.
* `v1_clear_no_codec`: the committed game whose commitments are the untruncated tables has
  no codec at the v1 sizes. The truncated tables have one
  (`tests.V1R.TwoSlotRFinalWitness`).
* `v1_acceptAll_complete`, `v1_acceptAll_bound`: **the opening argument that accepts
  everything is complete, and the four statements give no bound below 1 for it.**
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalNonVacuity

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen
  ProtogaLattice.Exec.Poseidon2.Pinned ProtogaLattice.Exec.IVC.AdaptiveFoldGame
open ProtogaLattice.Claims ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.RoK.PermQuery
  ProtogaLattice.Tests.TwoSlotRFinalComposition
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest ProtogaLattice.Tests.TwoSlotRNonVacuity

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)

section Codec

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂] [Finite Com₁] [Finite Com₂]
  (commit₁ : ∀ seed, Key → Option (v1Setup base circuits B lays words s seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (v1Setup base circuits B lays words s seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ → (v1Setup base circuits B lays words s seed).FineView →
    Game Bool)
  (key : List UInt8 → Key)

/-- **The committed game at the v1 sizes is codable**, for every block, every shape of the
register, every finite commitments and every codable opening argument. -/
theorem v1_final_codable
    (codable : ∀ seed key c₁ c₂ v, (argue seed key c₁ c₂ v).Codable (ZMod Q))
    (seed : List UInt8) :
    ((finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
      commit₁ commit₂ argue seed).real (key seed)).Codable (ZMod Q) := by
  have : ∀ V α, Finite (((v1Setup base circuits B lays words s seed).codec V α).Msg) :=
    fun _ _ => inferInstanceAs (Finite (Fin 8 → Fq2 Q 2))
  have : Finite (v1Setup base circuits B lays words s seed).Named :=
    inferInstanceAs (Finite (AccNamed 2 s.hosted))
  have : Finite (v1Scheme base circuits B lays words seed).types.State :=
    inferInstanceAs (Finite (Fin 4 → ZMod Q))
  exact (v1Setup base circuits B lays words s seed).fine_real_codable v1Sized (commit₁ seed)
    (commit₂ seed) (argue seed) ⟨2, Fq2.card _ _⟩ (codable seed) (key seed)

/-- **A codec of the committed game exists at the v1 sizes**, in which each draw reads at
least one element. It is the opposite of what held of the earlier form, where the first
message held a step count in `ℕ` and no codec existed. -/
theorem v1_final_codec_exists
    (codable : ∀ seed key c₁ c₂ v, (argue seed key c₁ c₂ v).Codable (ZMod Q))
    (seed : List UInt8) :
    ∃ cod : Codec (ZMod Q) ((finalProtocol (σ := fieldPermutation)
        (v1Setup base circuits B lays words s) v1Sized commit₁ commit₂ argue seed).real
        (key seed)),
      Codec.Positive _ cod :=
  (v1_final_codable base circuits B lays words s commit₁ commit₂ argue key codable
    seed).exists_codec (by rw [ZMod.card]; decide)

end Codec

/-- A shown value within the bound: no depth. -/
def v1Shown : {d : Slots ℕ // v1Sized d} :=
  ⟨⟨0, 0⟩, fun kind => by cases kind <;> exact Nat.zero_le _⟩

/-- The application's state at the v1 sizes has two different values. -/
theorem v1_states (seed : List UInt8) :
    ∃ a b : (v1Scheme base circuits B lays words seed).types.State, a ≠ b :=
  ⟨(fun _ => 0 : Fin 4 → ZMod Q), (fun _ => 1 : Fin 4 → ZMod Q), fun same =>
    absurd (congrFun same 0) (by decide)⟩

section AcceptAll

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (v1Setup base circuits B lays words s seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (v1Setup base circuits B lays words s seed).Main → Com₂)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)
  (cod : ∀ seed, Codec (ZMod Q)
    ((finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
      commit₁ commit₂ (fun seed => (v1Setup base circuits B lays words s seed).acceptAll)
      seed).real (key seed)))

/-- **At the v1 sizes the opening argument that accepts everything is complete.** -/
theorem v1_acceptAll_complete (seed : List UInt8) :
    (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
      commit₁ commit₂ (fun seed => (v1Setup base circuits B lays words s seed).acceptAll)
      seed).protocol.ArgueComplete (key seed) () () :=
  (v1Setup base circuits B lays words s seed).fine_acceptAll_argueComplete v1Sized
    (commit₁ seed) (commit₂ seed) (key seed)

/-- **The event of the bound happens at the v1 sizes**: with the opening argument that
accepts everything, at every seed some output is a proof string that the final verifier
accepts for a statement with no valid run of the application. It is the opposite of what
held of the earlier form, where the event never happened. -/
theorem v1_final_break_occurs (seed : List UInt8) :
    ∃ output, FinalBreak (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
      commit₁ commit₂ (fun seed => (v1Setup base circuits B lays words s seed).acceptAll) key
      tag cod seed output :=
  direct_close_acceptAll_break (σ := fieldPermutation) (v1Setup base circuits B lays words s)
    v1Sized commit₁ commit₂ key tag cod v1Shown seed (v1_states base circuits B lays words seed)

variable {α Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
    ((finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
      commit₁ commit₂ (fun seed => (v1Setup base circuits B lays words s seed).acceptAll)
      seed).real (key seed)) α)
  (rel : ∀ seed, (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s)
    v1Sized commit₁ commit₂ (fun seed => (v1Setup base circuits B lays words s seed).acceptAll)
    seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol (σ := fieldPermutation)
    (v1Setup base circuits B lays words s) v1Sized commit₁ commit₂
    fun seed => (v1Setup base circuits B lays words s seed).acceptAll) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attackC attackT : MachineProfile)

/-- **At the v1 sizes the four statements give no bound below 1 for the opening argument
that accepts everything.** Some profile `attack` is such that, whenever the four statements
of `v1_final_composition` hold at `attack` for this argument, the bound is at least 1. The
argument is complete (`v1_acceptAll_complete`), so completeness of the opening argument is
no part of the soundness that the four statements ask. -/
theorem v1_acceptAll_bound (hR : 120278 + B.rows.length ≤ 2 ^ 26) :
    ∃ attack : MachineProfile, ∀ {n m tree : ℕ} {slack fserr εopen δsetup lifterr : ℝ}
      {ε : ℕ → ℝ},
      V1RDirectCloseCompressedTransfer base circuits B lays words s attackT ε →
      two_checkpoint_opening_assumption
        (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
          commit₁ commit₂ fun seed => (v1Setup base circuits B lays words s seed).acceptAll)
        key (fun _ : Unit => answer fieldPermutation) rel Solves tree εopen δsetup codes δ
        strategy →
      fiat_shamir_fixed
        (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
          commit₁ commit₂ fun seed => (v1Setup base circuits B lays words s seed).acceptAll)
        key tag cod (answer fieldPermutation)
        (FinalBad (σ := fieldPermutation) (v1Setup base circuits B lays words s)) codes attack
        attackC n slack fserr →
      explained_path_lift
        (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
          commit₁ commit₂ fun seed => (v1Setup base circuits B lays words s seed).acceptAll)
        key (fun _ : Unit => answer fieldPermutation) rel strategy
        (fun seed => (v1Setup base circuits B lays words s seed).game)
        (fun seed T => (v1Scheme base circuits B lays words seed).NoValidRun
          T.close.claim.statement)
        codes (v1Codes base circuits B lays words s) attackC attackT n m lifterr →
      1 ≤ finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
        (List.replicate 72 (1 / 2 ^ 119)) n := by
  obtain ⟨attack, Adv, admitted, forged⟩ :=
    direct_close_acceptAll_forged (σ := fieldPermutation) (v1Setup base circuits B lays words s)
      v1Sized commit₁ commit₂ key tag cod v1Shown (v1_states base circuits B lays words)
  refine ⟨attack, fun table opening fs lift => ?_⟩
  have le := v1_final_composition base circuits B lays words s commit₁ commit₂
    (fun seed => (v1Setup base circuits B lays words s seed).acceptAll) key tag cod codes rel
    Solves strategy δ attack attackC attackT hR table opening fs lift Adv admitted
  have one := congrArg (fun x : ℚ => (x : ℝ)) forged
  exact (Rat.cast_one (α := ℝ)).symm.le.trans (one.symm.le.trans le)

end AcceptAll

section RejectAll

/-- The protocol at the v1 setup with commitments of one value and the argument that
rejects everything. -/
noncomputable abbrev v1Reject (seed : List UInt8) :=
  finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
    (Key := Unit) (Com₁ := Unit) (Com₂ := Unit) (fun _ _ _ => ()) (fun _ _ _ => ())
    (rejectAll (σ := fieldPermutation) (Key := Unit) (Com₁ := Unit) (Com₂ := Unit)
      (v1Setup base circuits B lays words s)) seed

/-- **At the v1 setup the bound of `direct_close_final_composition` is `72 · 2^−119` with all
four statements proved**, for every machine, where the opening argument rejects everything
and the codes of the table game read one move. The final verifier accepts nothing there
(`not_milestone_rejectAll`), and the codes are not the canonical `v1Codes` that
`v1_final_composition` fixes. So a bound below 1 is no milestone by itself. -/
theorem v1_rejectAll_bound (tag : List UInt8 → Fin 4 → ZMod Q) (attack : MachineProfile)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ∃ cod : ∀ seed, Codec (ZMod Q) ((v1Reject base circuits B lays words s seed).real ()),
      ((evidenceChance 32 Adv (FinalBreak (σ := fieldPermutation)
        (v1Setup base circuits B lays words s) v1Sized (Key := Unit) (Com₁ := Unit)
        (Com₂ := Unit) (fun _ _ _ => ()) (fun _ _ _ => ())
        (rejectAll (σ := fieldPermutation) (Key := Unit) (Com₁ := Unit) (Com₂ := Unit)
          (v1Setup base circuits B lays words s)) (fun _ => ()) tag cod) : ℚ) : ℝ) ≤
          72 * (1 / 2 ^ 119) ∧ (72 * (1 / 2 ^ 119) : ℝ) < 1 := by
  choose cod _ using fun seed => v1_final_codec_exists base circuits B lays words s
    (Key := Unit) (Com₁ := Unit) (Com₂ := Unit) (fun _ _ _ => ()) (fun _ _ _ => ())
    (rejectAll (σ := fieldPermutation) (Key := Unit) (Com₁ := Unit) (Com₂ := Unit)
      (v1Setup base circuits B lays words s)) (fun _ => ())
    (fun _ _ _ _ _ => trivial) seed
  obtain ⟨codes, attackC, attackT, table, opening, fs, lift, bound⟩ :=
    direct_close_rejectAll_statements_closed (σ := fieldPermutation)
      (v1Setup base circuits B lays words s) v1Sized
      (Key := Unit) (Com₁ := Unit) (Com₂ := Unit) (fun _ _ _ => ()) (fun _ _ _ => ())
      (fun _ => ()) tag cod (Sol := Unit) (fun _ => CommitProtocol.Relaxation.exact _)
      (fun _ _ => False) attack 0
  have le := direct_close_final_composition (σ := fieldPermutation)
    (v1Setup base circuits B lays words s) v1Sized (Key := Unit) (Com₁ := Unit) (Com₂ := Unit)
    (fun _ _ _ => ()) (fun _ _ _ => ())
    (rejectAll (σ := fieldPermutation) (Key := Unit) (Com₁ := Unit) (Com₂ := Unit)
      (v1Setup base circuits B lays words s))
    (fun _ => ()) tag cod codes _ (fun _ => CommitProtocol.Relaxation.exact _)
    (fun _ (_ : Unit) => False) _ (fun _ _ => 0) attack attackC attackT table opening fs lift
    (v1Setup_fits base circuits B lays words s)
    (fun _ _ => ZMod.val_injective Q) (fun _ _ x => by rw [ZMod.card]; exact ZMod.val_lt x)
    (rounds := 33) (wVars := 29) (fun _ _ => le_of_eq rfl) (fun _ => rfl) Adv admitted
  refine ⟨cod, le.trans (le_of_eq ((bound _).trans ?_)), by norm_num⟩
  rw [List.sum_replicate, nsmul_eq_mul]
  norm_num

end RejectAll

section Honest

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (v1Setup base circuits chainApp.block
    (rLays chainApp.block.fields) words s seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (v1Setup base circuits chainApp.block
    (rLays chainApp.block.fields) words s seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ → (v1Setup base circuits chainApp.block
    (rLays chainApp.block.fields) words s seed).FineView → Game Bool)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

/-- **The final verifier accepts a proof string for the statement of a run of every
length**, at the reference block, at every seed, for every shape of the register that hosts
an accumulator, every commitments, tags and codec, and every opening argument that is
complete at the seed. The run has `n` steps on the schedule of the reference application,
for every `1 ≤ n < q`; where the register hosts one accumulator the proof of the table game
is the one of `v1RDirectCloseAccSetupNonVacuous`, which asks `n ≤ 4290` there. So the bounds
`Seen.Sized` and `v1Sized` on the clear parts exclude no honest run. The proof string is the
honest prover's of the compiled committed game. -/
theorem v1_final_verify_accepts_every
    (cod : ∀ seed, Codec (ZMod Q)
      ((finalProtocol (σ := fieldPermutation)
        (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
        commit₁ commit₂ argue seed).real (key seed)))
    (hosted : 1 ≤ s.hosted) (seed : List UInt8)
    (complete : (finalProtocol (σ := fieldPermutation)
      (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
      commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed) () ())
    (n : ℕ) (positive : 0 < n) (short : n < Q) (early : s.hosted = 1 → n ≤ 4290) :
    ∃ (proof : List (ZMod Q))
      (stmt : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).types Unit),
      stmt.steps = n ∧
      directCloseFinalVerify (σ := fieldPermutation)
        (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
        commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
      ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).NoValidRun stmt := by
  obtain ⟨z0, ωs, length, run, accepts⟩ :=
    (v1RDirectCloseAccSetupNonVacuous base seed).2 circuits words n positive short
  obtain ⟨-, p, proof, -, -, -, sure⟩ := accepts
    (fun kind => baseLayout _ (rDeployedLayout 9 nine_children (rWords base seed) seed circuits
      chainApp.block (rCertTags (rWords base seed)) (rLays chainApp.block.fields) words kind))
    s hosted early
  obtain ⟨string, T, verified, claimed, -⟩ := v1_final_complete base circuits chainApp.block
    (rLays chainApp.block.fields) words s commit₁ commit₂ argue key tag cod seed _
    (fun f x point m batch held => by
      obtain ⟨-, -, relaxed, -⟩ := held
      obtain ⟨small, -, -, within, -⟩ := relaxed.1
      exact ⟨small, within⟩)
    sure complete
  have same : T.close.claim.statement = ⟨ωs.length, z0, ωs.foldl (v1Scheme base circuits
      chainApp.block (rLays chainApp.block.fields) words seed).scheme.step z0, none⟩ :=
    congrArg DirectCloseClaim.statement
      (claimed.trans (coinClaim_acc _ _ _ _ _ _ _ _ _ _ proof))
  refine ⟨string, _, ?_, verified, ?_⟩
  · rw [same]
    exact length
  · rw [same, VariantR.noValidRun_iff, not_not]
    exact ⟨ωs, rfl, run, rfl⟩

/-- **With the opening argument that accepts everything the final verifier accepts a proof
string for the statement of a run of every length.** It is the opposite of what held of the
earlier form, where the final verifier accepted nothing. That argument is not sound
(`v1_final_break_occurs`). -/
theorem v1_acceptAll_verify_accepts_every
    (cod : ∀ seed, Codec (ZMod Q)
      ((finalProtocol (σ := fieldPermutation)
        (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
        commit₁ commit₂ (fun seed => (v1Setup base circuits chainApp.block
          (rLays chainApp.block.fields) words s seed).acceptAll) seed).real (key seed)))
    (hosted : 1 ≤ s.hosted) (seed : List UInt8)
    (n : ℕ) (positive : 0 < n) (short : n < Q) (early : s.hosted = 1 → n ≤ 4290) :
    ∃ (proof : List (ZMod Q))
      (stmt : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).types Unit),
      stmt.steps = n ∧
      directCloseFinalVerify (σ := fieldPermutation)
        (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
        commit₁ commit₂ (fun seed => (v1Setup base circuits chainApp.block
          (rLays chainApp.block.fields) words s seed).acceptAll) key tag cod seed stmt proof =
          true ∧
      ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).NoValidRun stmt :=
  v1_final_verify_accepts_every base circuits words s commit₁ commit₂ _ key tag cod hosted seed
    (v1_acceptAll_complete base circuits chainApp.block (rLays chainApp.block.fields) words s
      commit₁ commit₂ key seed) n positive short early

end Honest

section Inhabited

/-- **The witness protocol**: the committed protocol at the reference block with no key,
commitments of one value and the opening argument that accepts everything. Its commitments
bind nothing; it is a witness that the parameters are inhabited and not a candidate for the
final output. -/
noncomputable abbrev v1Witness (seed : List UInt8) :=
  finalProtocol (σ := fieldPermutation)
    (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
    (Key := Unit) (Com₁ := Unit) (Com₂ := Unit) (fun _ _ _ => ()) (fun _ _ _ => ())
    (fun seed => (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s
      seed).acceptAll) seed

/-- **The parameters of `v1_final_composition` are inhabited together with its four
statements.** At the reference block, for every shape of the register that hosts an
accumulator and every tags, with the witness protocol `v1Witness`, there are a codec in
which each draw reads at least one element, codes of the committed game, three profiles and
a machine such that

* the open proposition of the table game holds at the error 1 at the canonical codes;
* the opening assumption holds at a setup's loss 1 of the strategy that returns nothing,
  with the exact relaxed openings;
* the Fiat-Shamir step holds at the factor 1 and the error 1;
* the lift holds at the error 1;
* the profile `attack` admits the machine, which prints a proof string that the final
  verifier accepts for a statement with no valid run with probability 1.

So the parameter list of `v1_final_composition` has an inhabitant, its conclusion there is
about an event of probability 1, and its bound there is at least 1
(`v1_final_composition_trivial`). It is the opposite of what held of the earlier form,
where the parameters were contradictory. The errors are 1: no inhabitant with a bound below
1 is proved. -/
theorem v1_final_parameters_inhabited (hosted : 1 ≤ s.hosted)
    (tag : List UInt8 → Fin 4 → ZMod Q) :
    120278 + chainApp.block.rows.length ≤ 2 ^ 26 ∧
    ∃ (cod : ∀ seed, Codec (ZMod Q) ((v1Witness base circuits words s seed).real ()))
      (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
        (RoK.Block (ZMod Q) 12 4) ((v1Witness base circuits words s seed).real ()) Unit)
      (attack attackC attackT : MachineProfile) (Adv : Run fun _ => 0),
      (∀ seed, Codec.Positive _ (cod seed)) ∧
      V1RDirectCloseCompressedTransfer base circuits chainApp.block
        (rLays chainApp.block.fields) words s attackT (fun _ => 1) ∧
      two_checkpoint_opening_assumption (v1Witness base circuits words s) (fun _ => ())
        (fun _ : Unit => answer fieldPermutation)
        (fun _ => CommitProtocol.Relaxation.exact _) (fun _ (_ : Unit) => False) 0 0 1
        codes (fun _ _ => 0)
        (PathExtractor.silent (v1Witness base circuits words s) (fun _ => ()) Unit Unit) ∧
      fiat_shamir_fixed (v1Witness base circuits words s) (fun _ => ()) tag cod
        (answer fieldPermutation)
        (FinalBad (σ := fieldPermutation)
          (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s))
        codes attack attackC 0 1 1 ∧
      explained_path_lift (v1Witness base circuits words s) (fun _ => ())
        (fun _ : Unit => answer fieldPermutation)
        (fun _ => CommitProtocol.Relaxation.exact _)
        (PathExtractor.silent (v1Witness base circuits words s) (fun _ => ()) Unit Unit)
        (fun seed => (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s
          seed).game)
        (fun seed T => (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields)
          words seed).NoValidRun T.close.claim.statement)
        codes (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s)
        attackC attackT 0 72 1 ∧
      attack.Admits (fun _ => 0) Adv ∧
      evidenceChance 32 Adv (FinalBreak (σ := fieldPermutation)
        (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
        (Key := Unit) (Com₁ := Unit) (Com₂ := Unit) (fun _ _ _ => ()) (fun _ _ _ => ())
        (fun seed => (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s
          seed).acceptAll) (fun _ => ()) tag cod) = 1 := by
  refine ⟨rStepFits_chain.1.1, ?_⟩
  have codable : ∀ seed, ((v1Witness base circuits words s seed).real ()).Codable (ZMod Q) :=
    fun seed => v1_final_codable base circuits chainApp.block (rLays chainApp.block.fields)
      words s (Key := Unit) (Com₁ := Unit) (Com₂ := Unit) (fun _ _ _ => ()) (fun _ _ _ => ())
      (fun seed => (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s
        seed).acceptAll) (fun _ => ()) (fun _ _ _ _ _ => trivial) seed
  choose cod positive using fun seed => (codable seed).exists_codec (F := ZMod Q) (by
    rw [ZMod.card]
    decide)
  have positions := fun seed => (codable seed).countable_pos
  choose view views using fun seed =>
    (Restorer.exists_injective_codes (T := PermQuery (RoK.Block (ZMod Q) 12 4))
      (F := RoK.Block (ZMod Q) 12 4) (α := Unit)
      (g := (v1Witness base circuits words s seed).real ())).1
  choose code moves using fun seed =>
    (Restorer.exists_injective_codes (T := PermQuery (RoK.Block (ZMod Q) 12 4))
      (F := RoK.Block (ZMod Q) 12 4) (α := Unit)
      (g := (v1Witness base circuits words s seed).real ())).2
  obtain ⟨attackC, prints⟩ := Restorer.exists_prints_of_injective
    (g := fun seed => (v1Witness base circuits words s seed).real ()) 0 views moves
    fun seed _ => Restorer.name (Classical.arbitrary _) ()
  obtain ⟨lifted, bounds, -, -, attackT, printsT, -, transfer⟩ :=
    v1RDirectCloseCompressedHonest base circuits words s hosted
  obtain ⟨attack, Adv, admitted, forged⟩ :=
    direct_close_acceptAll_forged (σ := fieldPermutation)
      (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
      (Key := Unit) (Com₁ := Unit) (Com₂ := Unit) (fun _ _ _ => ()) (fun _ _ _ => ())
      (fun _ => ()) tag cod v1Shown
      (v1_states base circuits chainApp.block (rLays chainApp.block.fields) words)
  obtain ⟨-, opening, fs, lift, -⟩ :=
    direct_close_final_composition_trivial (σ := fieldPermutation)
      (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
      (Key := Unit) (Com₁ := Unit) (Com₂ := Unit) (fun _ _ _ => ()) (fun _ _ _ => ())
      (fun seed => (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s
        seed).acceptAll) (fun _ => ()) tag cod
      (fun seed => Restorer.Codes.ofInjective (view seed) (code seed))
      (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s)
      (fun _ => CommitProtocol.Relaxation.exact _) (fun _ (_ : Unit) => False) attack
      attackC attackT (n := 0) (m := 72) (tree := 0)
      (fun seed _ => Restorer.name (Classical.arbitrary _) ()) prints
      (fun _ _ => .name _ _ _) lifted printsT (fun z b => (bounds (List.ofFn z) b).1)
  exact ⟨cod, _, attack, attackC, attackT, Adv, positive, transfer, opening, fs, lift, admitted,
    forged⟩

end Inhabited

/-- **At the v1 sizes the committed game whose commitments are the tables has no codec.** A
first table holds a step count in `ℕ`, so the first commitment has infinitely many values.
So the instance of `Proofs.IVC.Scheme.TwoSlotRFinalClear` has no final verifier at the v1
sizes. That is a fact of this choice of commitment: the truncated tables of
`tests.V1R.TwoSlotRFinalWitness` have finitely many values and a codec. -/
theorem v1_clear_no_codec (seed : List UInt8)
    (cod : Codec (ZMod Q) (((v1Setup base circuits B lays words s seed).fine v1Sized
      (fun _ f => f) (fun _ m => m)
      ((v1Setup base circuits B lays words s seed).clearArgue (Key := Unit))).real ())) :
    False := by
  let first : ℕ → (v1Setup base circuits B lays words s seed).First := fun n =>
    ((n, fun _ => 0, fun _ => 0, fun _ => none, fun _ _ => 0) :
      ℕ × (Fin 4 → ZMod Q) × (Fin 4 → ZMod Q) ×
        (CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21)) ×
        (CircuitKind → (Fin 25 → Bool) → RField))
  have : Infinite (Option {x : (v1Scheme base circuits B lays words seed).Seen // x.Sized} ×
      Option (v1Setup base circuits B lays words s seed).First) :=
    Infinite.of_injective (fun n => (none, some (first n))) fun a b same =>
      congrArg Prod.fst (Option.some.inj (congrArg Prod.snd same))
  exact Game.not_codec_of_infinite (M := Option
    {x : (v1Scheme base circuits B lays words seed).Seen // x.Sized} ×
      Option (v1Setup base circuits B lays words s seed).First) cod

end ProtogaLattice.Tests.TwoSlotRFinalNonVacuity

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_final_verify_accepts_every
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_acceptAll_verify_accepts_every
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_rejectAll_bound

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_states
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_acceptAll_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_final_break_occurs
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_acceptAll_bound
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_final_codable
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_final_codec_exists
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_final_parameters_inhabited
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalNonVacuity.v1_clear_no_codec
