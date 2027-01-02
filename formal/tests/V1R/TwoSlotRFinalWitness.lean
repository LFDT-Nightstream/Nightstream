import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalWitness
import tests.V1R.TwoSlotRFinalNonVacuity
import tests.V1R.TwoSlotRDirectCloseTableCut
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the final composition for truncated tables as commitments

Decision record: `paper/decisions/DR-050-final-composition.md`.

At the v1 sizes a first table holds a step count in `ℕ` and a main table is a function on
`ℕ`, so the tables are no commitments of a codable game (`v1_clear_no_codec`). The final
verifier accepts a step count only below `q`, depths only within `v1Sized`, and the argument
reads the first `2^29` cells of the main table. The truncated tables are the first tables
with a step count below `q` and the main tables with depths within `v1Sized` on `2^29`
cells. They are finitely many.

With the truncated tables as commitments and the clear check as the opening argument:

* `v1Truncation`: **the truncated tables at the v1 sizes.**
* `v1_truncated_codec_exists`: **a codec of the committed game exists.**
* `v1_truncated_complete`: **the opening argument is complete.**
* `v1_truncated_verify_accepts`: **the final verifier accepts a proof string** for the
  statement of a run of every length `1 ≤ n < q`, at the reference block.
* `v1_truncated_opening`, `v1_truncated_lift`: **the opening assumption at the errors 0 and
  the lift at the error 0 are theorems.**
* `v1_truncated_final_composition`: **the bound from the open proposition of the table game
  and the Fiat-Shamir step.**
* `v1Codes_faithful`: **the canonical codes of the table game read every prover within the
  bounds of the final verifier.**
* `v1_truncated_milestone`: **the milestone from those two**, a machine that prints an
  accepted honest proof and an honest family in the class of each game.
* `v1_truncated_honest_printer_exists`: some profile admits a machine that prints an
  accepted honest proof, a table of one proof string for each seed.

The instance is not succinct and is no candidate for the final output. The codes of the
committed games are those of the table games read through the map of the trees, so the
Fiat-Shamir step is taken at those codes. Its whole soundness error is the bound on the
table game, so it has no security content beyond that bound and the Fiat-Shamir step. The
proof string that the final verifier accepts comes from an existence statement and is not
written out.
-/

namespace ProtogaLattice.Tests.TwoSlotRFinalWitness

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
  ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Claims ProtogaLattice.Tests.TwoSlotRDirectCloseCanonicalCodes
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompressedTransfer
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.RoK.PermQuery
  ProtogaLattice.Tests.TwoSlotRFinalComposition
  ProtogaLattice.Tests.TwoSlotRFinalNonVacuity
  ProtogaLattice.Tests.TwoSlotRDirectCloseTableCut

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

/-- A first table at the v1 sizes. -/
abbrev V1First : Type :=
  ℕ × (Fin 4 → ZMod Q) × (Fin 4 → ZMod Q) ×
    (CircuitKind → Option (AccEntry 2 4 (6 + 20) 25 21)) ×
    (CircuitKind → (Fin 25 → Bool) → RField)

/-- **A truncated first table**: a first table with a step count below `q`. -/
abbrev V1Cut₁ : Type :=
  {f : V1First // f.1 < Q}

/-- **A truncated main table**: depths within `v1Sized` and the first `2^29` cells. -/
abbrev V1Cut₂ : Type :=
  {m : Slots ℕ × (Fin (2 ^ 29) → ZMod Q) // v1Sized m.1}

instance claim_finite {K : Type} [Finite K] (m κ ν : ℕ) : Finite (Claim K m κ ν) :=
  Finite.of_injective (fun c : Claim K m κ ν => (c.α, c.μ, c.τ, c.x, c.η)) fun a b same => by
    cases a
    cases b
    simp only [Prod.mk.injEq] at same
    obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := same
    rfl

instance accInstance_finite {Root K : Type} [Finite Root] [Finite K] (m κ ν : ℕ) :
    Finite (AccInstance Root K m κ ν) :=
  Finite.of_injective (fun a : AccInstance Root K m κ ν => (a.root, a.claim)) fun a b same => by
    cases a
    cases b
    simp only [Prod.mk.injEq] at same
    obtain ⟨rfl, rfl⟩ := same
    rfl

instance v1Cut₁_finite : Finite V1Cut₁ := by
  have : Finite RField := inferInstanceAs (Finite (Fq4 Q 2))
  have : Finite CircuitKind :=
    Finite.of_injective (fun kind : CircuitKind => decide (kind = .light)) fun a b same => by
      cases a <;> cases b <;> first | rfl | exact absurd same (by decide)
  refine Finite.of_injective (fun t : V1Cut₁ => ((⟨t.1.1, t.2⟩ : Fin Q), t.1.2)) ?_
  rintro ⟨⟨steps, rest⟩, small⟩ ⟨⟨steps', rest'⟩, small'⟩ same
  obtain ⟨one, two⟩ := Prod.mk.inj same
  obtain rfl : steps = steps' := congrArg Fin.val one
  obtain rfl : rest = rest' := two
  rfl

instance v1Cut₂_finite : Finite V1Cut₂ := by
  refine Finite.of_injective (fun u : V1Cut₂ =>
    ((⟨u.1.1, u.2⟩ : {d : Slots ℕ // v1Sized d}), u.1.2)) ?_
  rintro ⟨⟨depths, cells⟩, sized⟩ ⟨⟨depths', cells'⟩, sized'⟩ same
  obtain ⟨one, two⟩ := Prod.mk.inj same
  obtain rfl : depths = depths' := congrArg Subtype.val one
  obtain rfl : cells = cells' := two
  rfl

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ)) (s : AccShape)

theorem cut_table (m : Slots ℕ × (ℕ → ZMod Q)) :
    ((m.1, fun x => if h : x < 2 ^ 29 then (fun i : Fin (2 ^ 29) => m.2 i.1) ⟨x, h⟩ else 0) :
      Slots ℕ × (ℕ → ZMod Q)) = (m.1, cutTable 29 m.2) :=
  Prod.ext rfl (funext fun x => by
    show (if h : x < 2 ^ 29 then m.2 x else 0) = cutTable 29 m.2 x
    unfold cutTable
    split <;> rfl)

open Classical in
/-- The cut of a main table: its depths, when they are within `v1Sized`, and its first
`2^29` cells. -/
noncomputable def v1Cut₂ (m : Slots ℕ × (ℕ → ZMod Q)) : Option V1Cut₂ :=
  if h : v1Sized m.1 then some ⟨(m.1, fun i => m.2 i.1), h⟩ else none

theorem v1Cut₂_eq_some {m : Slots ℕ × (ℕ → ZMod Q)} {u : V1Cut₂} (same : v1Cut₂ m = some u) :
    u.1 = (m.1, fun i => m.2 i.1) := by
  unfold v1Cut₂ at same
  split at same
  · exact (congrArg Subtype.val (Option.some.inj same)).symm
  · cases same

/-- **The truncated tables at the v1 sizes.** The table of a truncated first table is
itself, and that of a truncated main table has zero from cell `2^29` on. A first table has a
cut when its step count is below `q`, and a main table when its depths are within `v1Sized`.
The argument opens the same first `2^29` cells of a main table and of its cut
(`v1Setup_reads`). -/
noncomputable def v1Truncation (seed : List UInt8) :
    (v1Setup base circuits B lays words s seed).Truncation v1Sized V1Cut₁ V1Cut₂ where
  lift₁ t := t.1
  lift₂ u := (u.1.1, fun x => if h : x < 2 ^ 29 then u.1.2 ⟨x, h⟩ else 0)
  cut₁ f := sizedPart (fun f : V1First => f.1 < Q) f
  cut₂ m := v1Cut₂ m
  cut_lift₁ t := sizedPart_pos (P := fun f : V1First => f.1 < Q) (a := t.1) t.2
  cut_lift₂ u := by
    refine (dite_eq_left u.2).trans (congrArg some (Subtype.ext (Prod.ext rfl
      (funext fun i => ?_))))
    exact dite_eq_left i.2
  seen f sized := ⟨⟨f, sized⟩, sizedPart_pos (P := fun f : V1First => f.1 < Q) (a := f) sized,
    rfl⟩
  shown f t m _ sized := ⟨⟨(m.1, fun i => m.2 i.1), sized⟩, dite_eq_left sized, rfl⟩
  table f t m u first second x below := by
    obtain rfl : t.1 = f := sizedPart_eq_some first
    have cut := v1Cut₂_eq_some second
    have lifted : ((u.1.1, fun x => if h : x < 2 ^ 29 then u.1.2 ⟨x, h⟩ else 0) :
        Slots ℕ × (ℕ → ZMod Q)) = (m.1, cutTable 29 m.2) := by
      rw [cut]
      exact cut_table m
    exact (congrArg (fun m' => (v1Setup base circuits B lays words s seed).table t.1 m' x)
      lifted).trans ((v1Setup_reads base circuits B lays words s seed).table t.1 m x below)

variable {Key : Type} (key : List UInt8 → Key) (tag : List UInt8 → Fin 4 → ZMod Q)

/-- **A codec of the committed game exists for the truncated tables at the v1 sizes**, in
which each draw reads at least one element. -/
theorem v1_truncated_codec_exists (seed : List UInt8) :
    ∃ cod : Codec (ZMod Q) (((truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) seed).real (key seed)),
      Codec.Positive _ cod :=
  v1_final_codec_exists base circuits B lays words s
    (fun seed => ((v1Truncation base circuits B lays words s) seed).commit₁) (fun seed => ((v1Truncation base circuits B lays words s) seed).commit₂)
    (fun seed => ((v1Truncation base circuits B lays words s) seed).argue) key (fun _ _ _ _ _ => trivial) seed

/-- **The opening argument of the truncated tables is complete at the v1 sizes.** -/
theorem v1_truncated_complete (seed : List UInt8) :
    ((truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) seed).protocol.ArgueComplete (key seed) () () :=
  truncated_argueComplete (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s) key seed

/-- **The opening assumption at the v1 sizes, proved for the truncated tables**, at the
errors 0, for the strategy that returns the tables of the commitments. -/
theorem v1_truncated_opening {α Sol : Type} (Solves : Key → Sol → Prop) (tree : ℕ)
    (codes : ∀ seed, Restorer.Codes (PermQuery (RoK.Block (ZMod Q) 12 4))
      (RoK.Block (ZMod Q) 12 4) (((truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) seed).real (key seed)) α) :
    two_checkpoint_opening_assumption (truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) key
      (fun _ : Unit => answer fieldPermutation) (fun _ => CommitProtocol.Relaxation.exact _)
      Solves tree 0 0 codes (fun _ _ => 0)
      (PathExtractor.reader (truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) key α Sol (truncatedTables (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s) Key)) :=
  truncated_opening (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s) key Solves tree codes

/-- **The lift at the v1 sizes, proved for the truncated tables**, at the error 0, at the
canonical codes of the table games read through the maps, where the committed class holds a
family. -/
theorem v1_truncated_lift {Sol : Type} (attackC : MachineProfile) (n : ℕ)
    (inhabited : ∃ (tape : ℕ) (prover : CommittedProvers (PermQuery (RoK.Block (ZMod Q) 12 4))
        (RoK.Block (ZMod Q) 12 4) (truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) key Unit tape),
      Restorer.Prints (g := fun seed => ((truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) seed).real (key seed)) attackC tape
        (truncatedCodes (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s) key (v1Codes base circuits B lays words s)) prover ∧
      ∀ (z : Fin 32 → UInt8) (b : Fin tape → Bool), (prover (List.ofFn z) b).AtMost n) :
    explained_path_lift (truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) key (fun _ : Unit => answer fieldPermutation)
      (fun _ => CommitProtocol.Relaxation.exact _)
      (PathExtractor.reader (truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) key Unit Sol (truncatedTables (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s) Key))
      (fun seed => (v1Setup base circuits B lays words s seed).game)
      (fun seed T => (v1Scheme base circuits B lays words seed).NoValidRun
        T.close.claim.statement)
      (truncatedCodes (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s) key (v1Codes base circuits B lays words s))
      (v1Codes base circuits B lays words s) attackC attackC n n 0 :=
  truncated_lift (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s) key (v1Codes base circuits B lays words s) attackC n inhabited

/-- **The bound at the v1 sizes for the truncated tables, from the open proposition of the
table game and the Fiat-Shamir step**, for every base list, every block that fits from row
120,278 and every shape of the register, on Poseidon2. It takes two statements, neither
proved: the open proposition of the table game at the canonical codes
(`V1RDirectCloseCompressedTransfer`) and the Fiat-Shamir step of the committed game at
Poseidon2 (`fiat_shamir_fixed`) at the codes `truncatedCodes`, both at the profile
`attackC`. The conclusion: every machine that `attack` admits prints a proof string that the
final verifier accepts for a statement with no valid run with probability at most

`slack · ((n + 1) · 72 · 2^−119 + ε n) + fserr`. -/
theorem v1_truncated_final_composition (hR : 120278 + B.rows.length ≤ 2 ^ 26) {n : ℕ}
    {slack fserr : ℝ} {ε : ℕ → ℝ} {attack attackC : MachineProfile}
    (cod : ∀ seed, Codec (ZMod Q) (((truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) seed).real (key seed)))
    (table : V1RDirectCloseCompressedTransfer base circuits B lays words s attackC ε)
    (fs : fiat_shamir_fixed (truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s)) key tag cod (answer fieldPermutation)
      (FinalBad (σ := fieldPermutation) (v1Setup base circuits B lays words s))
      (truncatedCodes (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s) key (v1Codes base circuits B lays words s)) attack attackC n slack
      fserr)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (FinalBreak (σ := fieldPermutation)
        (v1Setup base circuits B lays words s) v1Sized
        (fun seed => ((v1Truncation base circuits B lays words s) seed).commit₁) (fun seed => ((v1Truncation base circuits B lays words s) seed).commit₂)
        (fun seed => ((v1Truncation base circuits B lays words s) seed).argue) key tag cod) : ℚ) : ℝ) ≤
      finalBound slack fserr 0 0 0 (ε n) 0 (List.replicate 72 (1 / 2 ^ 119)) n :=
  truncated_final_composition (σ := fieldPermutation) (S := v1Setup base circuits B lays words s) (v1Truncation base circuits B lays words s) key tag (v1Codes base circuits B lays words s) cod
    (((v1RDirectCloseCompressedTransferGives base circuits B lays words hR s attackC).2.1 ε).mp
      table).2.2
    fs (v1Setup_fits base circuits B lays words s)
    (fun _ _ => ZMod.val_injective Q) (fun _ _ x => by rw [ZMod.card]; exact ZMod.val_lt x)
    (rounds := 33) (wVars := 29) (fun _ _ => le_of_eq rfl) (fun _ => rfl) Adv admitted

/-- **The final verifier of the truncated tables accepts a proof string for the statement of
a run of every length** `1 ≤ n < q`, at the reference block, at every seed, for every shape
of the register that hosts an accumulator and every tags and codec. -/
theorem v1_truncated_verify_accepts
    (cod : ∀ seed, Codec (ZMod Q) (((truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s)) seed).real (key seed)))
    (hosted : 1 ≤ s.hosted) (seed : List UInt8)
    (n : ℕ) (positive : 0 < n) (short : n < Q) (early : s.hosted = 1 → n ≤ 4290) :
    ∃ (proof : List (ZMod Q))
      (stmt : Claim (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).types Unit),
      stmt.steps = n ∧
      directCloseFinalVerify (σ := fieldPermutation)
        (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
        (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₁) (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₂)
        (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).argue) key tag cod seed stmt proof = true ∧
      ¬ (v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
        seed).NoValidRun stmt :=
  v1_final_verify_accepts_every base circuits words s
    (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₁) (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₂)
    (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).argue) key tag cod hosted seed
    (truncated_argueComplete (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) key seed) n positive short early

/-- **The canonical codes of the table game are faithful within the bounds of the final
verifier**, at every seed: a step count below `q` and depths within `v1Sized`. The
relabelling cuts each main table at `2^29` cells, which the game does not read
(`v1Setup_reads`). Every move at a position within the bounds is read once its table is cut,
and two lists of events at such positions with one view are equal. So every family of
provers of the table game that stays within the bounds is, with its tables cut, in the
class of some profile, with the experiment of the family
(`Restorer.exists_prints_of_faithful`, `Restorer.erase_relabel`). -/
theorem v1Codes_faithful (seed : List UInt8) :
    (v1Codes base circuits B lays words s seed).Faithful
      (FinalWithin (σ := fieldPermutation) (v1Setup base circuits B lays words s) v1Sized
        seed) := by
  have total := v1MessageCodes_total base circuits B lays words s seed
  have sizedPos : ∀ p, FinalWithin (σ := fieldPermutation)
      (v1Setup base circuits B lays words s) v1Sized seed p →
      BitCodes.SizedPos _ (v1BitCodes base circuits B lays words s seed)
        (Relabel.pos _ (v1Cut base circuits B lays words s seed) p) := fun p within =>
    DirectCloseCoin.sizedPos_relabel total _ (v1Setup_reads base circuits B lays words s seed) p
      (DirectCloseCoin.PosOn.mono
        (fun (f : V1First) (small : f.1 < Q) =>
          (firstCode_sized f).mpr (small.trans_le modulus_le))
        (fun _ (m : Slots ℕ × (ℕ → ZMod Q)) _ (depths : v1Sized m.1) =>
          (mainCode_sized_cut m).mpr
            ⟨(depths .light).trans_lt (by norm_num [Params.TwoSlot.cap]),
              (depths .refresh).trans_lt (by norm_num [Params.TwoSlot.cap])⟩) p within)
  refine ⟨v1Cut base circuits B lays words s seed, fun m on => ?_, fun es es' sized sized' =>
    BitCodes.view_injective _ blockCode es es' (fun e member => ?_) fun e member => ?_⟩
  · refine BitCodes.codes_reads _ _ _ _ ?_
    cases m with
    | query t => exact queryCode_total t
    | restore p => exact sizedPos p on
    | name p a => exact ⟨sizedPos p on, trivial⟩
  all_goals
    have at' := (by assumption : ∀ e ∈ _, Restorer.Event.On _ e) e member
    cases e with
    | answer u => exact blockCode_total u
    | coins p c =>
      obtain ⟨p₀, within, rfl⟩ := at'
      exact ⟨sizedPos p₀ within, (DirectCloseCoin.bitCodes_drawsTotal total).drawn _ _ _ c⟩

/-- **At the v1 sizes some claim has no valid run of the application**, at every seed: the
claim of no step from the state 0 to the state 1. It shows that the conjunct of the
milestone holds, and nothing of the claims that the final verifier reads: no claim of one
step or more is shown to have no valid run. -/
theorem v1_nontrivial (seed : List UInt8) :
    ∃ c : Claim (v1Scheme base circuits B lays words seed).types Unit,
      (v1Scheme base circuits B lays words seed).NoValidRun c := by
  obtain ⟨a, b, differ⟩ := v1_states base circuits B lays words seed
  exact ⟨⟨0, a, b, none⟩, noValidRun_of_zero _ rfl differ⟩

set_option maxRecDepth 8192 in
/-- **The milestone at the v1 sizes for the truncated tables, from the bound on the table
game and the Fiat-Shamir step**, at the reference block, for every shape of the register
that hosts an accumulator. One opening argument is complete, the final verifier accepts a
proof for the statement of a run of one step, the canonical codes of the table game are
faithful (`v1Codes_faithful`), and the opening assumption and the lift are theorems. Beside
the two statements it takes that one machine that `attack` admits prints an accepted honest
proof at every seed (`printer`), that the table class holds an honest family (`honest`),
that the committed class at the codes read through the map holds one (`committed`), and that
the bound at the numbers is at most a target error `target` below 1. Some claim has no valid
run (`v1_nontrivial`).

What is not shown. Some profile has a machine that prints an honest proof
(`v1_truncated_honest_printer_exists`): a table of one proof string for each seed. No
profile of a prover that computes the proof is built, so `printer` is a hypothesis at the
profile `attack` of the statement. No number is named for `slack`, `fserr` or `ε`, so
`below` is not proved for any profile. `committed` is not proved either: every path that
the committed verifier accepts is at a position the codes read through the map keep
(`truncated_accepted_kept`), and no machine is shown to print an accepted family at those
codes. -/
theorem v1_truncated_milestone (hosted : 1 ≤ s.hosted) {n : ℕ} {slack fserr target : ℝ}
    {ε : ℕ → ℝ}
    {attack attackC : MachineProfile}
    (cod : ∀ seed, Codec (ZMod Q) (((truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s)) seed).real (key seed)))
    (printer : ∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
      evidenceChance 32 Adv (FinalHonest (σ := fieldPermutation)
        (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
        (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₁) (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₂)
        (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).argue) key tag cod) = 1)
    (honest : DirectCloseCompressedHonest (σ := fieldPermutation)
      (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s)
      (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s) attackC)
    (committed : DirectCloseCommittedHonest (σ := fieldPermutation)
      (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
      (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₁) (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₂)
      (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).argue) key
      (truncatedCodes (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) key
        (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s))
      attackC n)
    (table : DirectCloseCompressedSound (σ := fieldPermutation)
      (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s)
      (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s) attackC ε)
    (fs : fiat_shamir_fixed (truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s)) key tag cod (answer fieldPermutation)
      (FinalBad (σ := fieldPermutation)
        (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s))
      (truncatedCodes (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) key
        (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s))
      attack attackC n slack fserr)
    (below : finalBound slack fserr 0 0 0 (ε n) 0 (List.replicate 72 (1 / 2 ^ 119)) n ≤ target)
    (small : target < 1) :
    DirectCloseFinalMilestone (σ := fieldPermutation)
      (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
      (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₁) (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₂)
      (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).argue) key tag cod
      (truncatedCodes (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) key
        (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s))
      (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s)
      (fun _ => CommitProtocol.Relaxation.exact _) (fun (_ : Key) (_ : Empty) => False)
      (PathExtractor.reader (truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s)) key Unit Empty (truncatedTables (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) Key))
      (fun _ _ => 0) attack attackC attackC n n 0 72 slack fserr 0 0 0 (1 / 2 ^ 119) ε target :=
  truncated_milestone (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) key tag
    (v1Codes base circuits chainApp.block (rLays chainApp.block.fields) words s) cod
    (fun seed => by
      obtain ⟨proof, stmt, -, verified, valid⟩ := v1_truncated_verify_accepts base circuits
        words s key tag cod hosted seed 1 Nat.one_pos (by norm_num [Params.v1Modulus]) (fun _ => by norm_num)
      exact ⟨proof, stmt, verified, valid⟩)
    printer
    (v1Codes_faithful base circuits chainApp.block (rLays chainApp.block.fields) words s)
    honest committed table fs
    (v1_nontrivial base circuits chainApp.block (rLays chainApp.block.fields) words) below small

/-- **Some profile admits a machine that prints an accepted honest proof of the truncated
tables at every seed**, at the reference block, for every shape of the register that hosts
an accumulator and every tags and codec. The machine is a table of one proof string for
each 32-byte seed, so the profile's control is that of a table of `2^256` strings. The
proof strings come from an existence statement (`v1_truncated_verify_accepts`): no proof
string is written out and no prover that computes one is built as a machine. -/
theorem v1_truncated_honest_printer_exists (hosted : 1 ≤ s.hosted)
    (cod : ∀ seed, Codec (ZMod Q) (((truncatedProtocol (σ := fieldPermutation) (S := v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) (v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s)) seed).real (key seed))) :
    ∃ (attack : MachineProfile) (Adv : Run fun _ => 0), attack.Admits (fun _ => 0) Adv ∧
      evidenceChance 32 Adv (FinalHonest (σ := fieldPermutation)
        (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized
        (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₁) (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).commit₂)
        (fun seed => ((v1Truncation base circuits chainApp.block (rLays chainApp.block.fields) words s) seed).argue) key tag cod) = 1 :=
  direct_close_honest_printer_exists (σ := fieldPermutation)
    (v1Setup base circuits chainApp.block (rLays chainApp.block.fields) words s) v1Sized _ _ _
    key tag cod fun seed => by
      obtain ⟨proof, stmt, -, verified, valid⟩ := v1_truncated_verify_accepts base circuits
        words s key tag cod hosted seed 1 Nat.one_pos (by norm_num [Params.v1Modulus]) (fun _ => by norm_num)
      exact ⟨proof, stmt, verified, valid⟩

end ProtogaLattice.Tests.TwoSlotRFinalWitness

#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.claim_finite
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.accInstance_finite
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1Cut₁_finite
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1Cut₂_finite
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.cut_table
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1Cut₂_eq_some
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1Truncation
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_truncated_codec_exists
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_truncated_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_truncated_opening
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_truncated_lift
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_truncated_final_composition
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_truncated_verify_accepts
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1Codes_faithful
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_nontrivial
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_truncated_milestone
#audit_axioms ProtogaLattice.Tests.TwoSlotRFinalWitness.v1_truncated_honest_printer_exists
