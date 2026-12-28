import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalComposition
import tests.V1R.TwoSlotRDirectCloseCompressedTransfer
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the conditional end-to-end bound for the final verifier

Decision record: `paper/decisions/DR-050-final-composition.md`.

`direct_close_final_composition` at the deployed v1 instance with the constructed setup
`v1Setup`, on Poseidon2, with the table game's bound named by
`V1RDirectCloseCompressedTransfer` at the canonical codes `v1Codes`. The setup's premises are
theorems there: its draws fit `2^−119`, every batch has 33 rounds and the main table has 29
variables, so a path of the ideal game has at most 72 draws.

The key, the commitments of the two tables, the opening argument, the codec and the codes of
the committed game are parameters: none of them is defined in Lean. The final output is not
built, its size is counted and not measured, and there is no Rust implementation of it.

* `v1_final_composition`: **the bound at the v1 sizes**, with every error a symbol.
* `v1_final_composition_trivial`: the four statements hold together at errors 1 where each
  class holds a family, and the bound is then at least 1.
* `v1_final_complete`: **completeness**: where the table game accepts the strategy
  `ensuring` with probability 1 and the opening argument is complete, the final verifier
  accepts some proof string.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalComposition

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

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- **The bound on the shown value of the main table at v1**: each depth is at most the cap
of the two-slot schedule (`Params.TwoSlot.cap`), the bound that the register's setup asks of
an accepted table. -/
def v1Sized (d : Slots ℕ) : Prop :=
  ∀ kind, d.get kind ≤ Params.TwoSlot.cap

instance v1Sized_finite : Finite {d : Slots ℕ // v1Sized d} := by
  refine Finite.of_injective (fun d : {d : Slots ℕ // v1Sized d} =>
    ((⟨d.1.light, Nat.lt_succ_of_le (d.2 .light)⟩, ⟨d.1.refresh, Nat.lt_succ_of_le (d.2 .refresh)⟩) :
      Fin (Params.TwoSlot.cap + 1) × Fin (Params.TwoSlot.cap + 1))) ?_
  rintro ⟨⟨light, refresh⟩, sized⟩ ⟨⟨light', refresh'⟩, sized'⟩ same
  obtain ⟨one, two⟩ := Prod.mk.inj same
  obtain rfl : light = light' := congrArg Fin.val one
  obtain rfl : refresh = refresh' := congrArg Fin.val two
  rfl

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (v1Setup base circuits B lays words s seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (v1Setup base circuits B lays words s seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ → (v1Setup base circuits B lays words s seed).FineView →
    Game Bool)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)
  (cod : ∀ seed, Codec (ZMod Q)
    ((finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
      commit₁ commit₂ argue seed).real (key seed)))
  {α Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
    ((finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
      commit₁ commit₂ argue seed).real (key seed)) α)
  (rel : ∀ seed, (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s)
    v1Sized commit₁ commit₂ argue seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol (σ := fieldPermutation)
    (v1Setup base circuits B lays words s) v1Sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The conditional end-to-end bound at the deployed v1 instance of variant R**, with nine
children, for every base list, every block that fits from row 120,278 and every shape of the
register, on Poseidon2.

It takes four statements, none of them proved: the open proposition of the table game at the
canonical codes (`V1RDirectCloseCompressedTransfer`), the opening assumption with a second
commitment (`two_checkpoint_opening_assumption`), the Fiat-Shamir step at Poseidon2
(`fiat_shamir_fixed`), and the lift from the committed games to the table games
(`explained_path_lift`), which is an unfinished proof.

The conclusion: for every machine that `attack` admits, the probability, over a uniform
32-byte seed and the machine's tape, that it prints a proof string that the final verifier
accepts for a statement with no valid run of the application is at most

`slack · ((n + 1) · (εopen + 72 · 2^−119) + δsetup + δ attackC n + ε m + lifterr) + fserr`.

Every error is a symbol of the statement. No number is claimed for any of them. -/
theorem v1_final_composition (hR : 120278 + B.rows.length ≤ 2 ^ 26) {n m tree : ℕ}
    {slack fserr εopen δsetup lifterr : ℝ} {ε : ℕ → ℝ}
    (table : V1RDirectCloseCompressedTransfer base circuits B lays words s attackT ε)
    (opening : two_checkpoint_opening_assumption
      (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
        commit₁ commit₂ argue) key (fun _ : Unit => answer fieldPermutation) rel Solves tree εopen δsetup
      codes δ strategy)
    (fs : fiat_shamir_fixed
      (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
        commit₁ commit₂ argue) key tag cod (answer fieldPermutation)
      (FinalBad (σ := fieldPermutation) (v1Setup base circuits B lays words s)) codes attack
      attackC n slack fserr)
    (lift : explained_path_lift
      (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
        commit₁ commit₂ argue) key (fun _ : Unit => answer fieldPermutation) rel strategy
      (fun seed => (v1Setup base circuits B lays words s seed).game)
      (fun seed T => (v1Scheme base circuits B lays words seed).NoValidRun
        T.close.claim.statement)
      codes (v1Codes base circuits B lays words s) attackC attackT n m lifterr)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (FinalBreak (σ := fieldPermutation)
        (v1Setup base circuits B lays words s) v1Sized commit₁ commit₂ argue key tag cod) : ℚ) : ℝ) ≤
      finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
        (List.replicate 72 (1 / 2 ^ 119)) n :=
  direct_close_final_composition (σ := fieldPermutation) (v1Setup base circuits B lays words s)
    v1Sized commit₁ commit₂ argue key tag cod codes (v1Codes base circuits B lays words s) rel Solves
    strategy δ attack attackC attackT
    (((v1RDirectCloseCompressedTransferGives base circuits B lays words hR s attackT).2.1 ε).mp
      table).2.2
    opening fs lift (v1Setup_fits base circuits B lays words s)
    (fun _ _ => ZMod.val_injective Q) (fun _ _ x => by rw [ZMod.card]; exact ZMod.val_lt x)
    (rounds := 33) (wVars := 29) (fun _ _ => le_of_eq rfl) (fun _ => rfl) Adv admitted

/-- **The four statements hold together at the v1 sizes at errors 1**, where one machine
within `attackC` prints a family of provers of the committed games and one within `attackT`
a family of provers of the table games at the canonical codes; the bound is then at least 1. -/
theorem v1_final_composition_trivial {n m tree tape tape' : ℕ}
    (prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
      (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
        commit₁ commit₂ argue) key α tape)
    (prints : Restorer.Prints
      (g := fun seed => (finalProtocol (σ := fieldPermutation)
        (v1Setup base circuits B lays words s) v1Sized commit₁ commit₂ argue seed).real (key seed))
      attackC tape codes prover)
    (atMost : ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n)
    (lifted : ∀ seed, (Fin tape' → Bool) →
      Restorer (PermQuery (RoK.Block (ZMod Q) 12 4)) (RoK.Block (ZMod Q) 12 4)
        (v1Setup base circuits B lays words s seed).game Unit)
    (printsT : Restorer.Prints
      (g := fun seed => (v1Setup base circuits B lays words s seed).game) attackT tape'
      (v1Codes base circuits B lays words s) lifted)
    (atMostT : ∀ (z : Fin 32 → UInt8) (b : Fin tape' → Bool),
      (lifted (List.ofFn z) b).AtMost m) :
    DirectCloseCompressedSound (σ := fieldPermutation) (v1Setup base circuits B lays words s)
        (v1Codes base circuits B lays words s) attackT (fun _ => 1) ∧
      two_checkpoint_opening_assumption
        (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
          commit₁ commit₂ argue) key (fun _ : Unit => answer fieldPermutation) rel Solves tree 0 1 codes
        (fun _ _ => 0)
        (PathExtractor.silent (finalProtocol (σ := fieldPermutation)
          (v1Setup base circuits B lays words s) v1Sized commit₁ commit₂ argue) key α Sol) ∧
      fiat_shamir_fixed
        (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
          commit₁ commit₂ argue) key tag cod (answer fieldPermutation)
        (FinalBad (σ := fieldPermutation) (v1Setup base circuits B lays words s)) codes attack
        attackC n 1 1 ∧
      explained_path_lift
        (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
          commit₁ commit₂ argue) key (fun _ : Unit => answer fieldPermutation) rel
        (PathExtractor.silent (finalProtocol (σ := fieldPermutation)
          (v1Setup base circuits B lays words s) v1Sized commit₁ commit₂ argue) key α Sol)
        (fun seed => (v1Setup base circuits B lays words s seed).game)
        (fun seed T => (v1Scheme base circuits B lays words seed).NoValidRun
          T.close.claim.statement)
        codes (v1Codes base circuits B lays words s) attackC attackT n m 1 ∧
      ∀ (es : List ℝ), (∀ e ∈ es, 0 ≤ e) → 1 ≤ finalBound 1 1 0 1 0 1 1 es n :=
  direct_close_final_composition_trivial (σ := fieldPermutation)
    (v1Setup base circuits B lays words s) v1Sized commit₁ commit₂ argue key tag cod codes
    (v1Codes base circuits B lays words s) rel Solves attack attackC attackT prover prints atMost
    lifted printsT atMostT

/-- **Completeness of the final verifier at the v1 sizes.** At a seed, if the deployed table
game accepts the strategy `ensuring` with probability 1 on a transcript in `Good`, which is
the form of `rAccSetup_complete` (`tests.V1R.TwoSlotRDirectCloseAccHonest`), every transcript
in `Good` has a step count below `q` and depths at most the cap, and the opening argument is
complete, then the final verifier accepts some proof string for the statement of
a transcript in `Good`. -/
theorem v1_final_complete (seed : List UInt8)
    (Good : (v1Scheme base circuits B lays words seed).CoinTranscript (v1Deciders base seed)
      (Fq2 Q 2) → Prop)
    (within : ∀ f x point m batch,
      Good ⟨(v1Setup base circuits B lays words s seed).transcript f point m batch, x,
        (v1Setup base circuits B lays words s seed).word f⟩ →
        ((v1Setup base circuits B lays words s seed).opening f).seen.Sized ∧
          v1Sized ((v1Setup base circuits B lays words s seed).shown f m))
    (honest : prob (ensuring fun res => ∃ T, res = some T ∧ Good T)
      (v1Setup base circuits B lays words s seed).game
      (fun res => ∃ T, res = some T ∧ Good T) = 1)
    (complete : (finalProtocol (σ := fieldPermutation) (v1Setup base circuits B lays words s)
      v1Sized commit₁ commit₂ argue seed).protocol.ArgueComplete (key seed) () ()) :
    ∃ proof T, directCloseFinalVerify (σ := fieldPermutation)
      (v1Setup base circuits B lays words s) v1Sized commit₁ commit₂ argue key tag cod seed
      T.close.claim.statement proof = true ∧ Good T :=
  direct_close_final_complete (σ := fieldPermutation) (v1Setup base circuits B lays words s)
    v1Sized commit₁ commit₂ argue key tag cod seed Good within (CanEnsure.of_prob_one _ honest) complete

end ProtogaLattice.Tests.TwoSlotRFinalComposition

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalComposition.v1_final_composition
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalComposition.v1_final_composition_trivial
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalComposition.v1_final_complete
