import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedMilestone
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedLevel
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedDegenerate
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput

/-!
# Variant R: the milestone with the honest machines at profiles of their own

Decision record: `paper/decisions/DR-052-two-slot-ivc-sound.md`, choice 7.

`Argued.DirectCloseFinalMilestone` asks an honest machine within the profile `attack` that the
bound is about, and an honest family within each of `attackC` and `attackT`. The proof of
`Argued.DirectCloseFinalMilestone.sound` uses none of the three. Here they sit at profiles of
their own, and `attack` is asked two inequalities and one short honest proof in their place.

* `evidenceChance_ge_of_seed`: a machine that wins at one seed on every tape wins with
  probability at least the share of that seed.
* `Argued.weak_printer_of_floor`: **a profile with the control and the time of one honest
  proof admits a machine that prints an accepted honest proof with positive probability.**
* `Argued.finalHonest_of_accepted`: an accepted proof of a statement with a valid run is a
  machine's output.
* `Argued.HonestSide`, `Argued.HonestSide.mono`: the honest conjuncts, at the profiles
  `honest`, `honestC`, `honestT`, and at every larger number of restorations.
* `Argued.SeparatedMilestone`: **the milestone with the honest side separated.**
* `Argued.SeparatedMilestone.sound`: **its bound**, from the four assumed statements and the
  inequality alone.
* `Argued.SeparatedMilestone.weak_printer`, `Argued.SeparatedMilestone.target_ge_of_forgery`:
  the class `attack` holds a machine that prints an accepted honest proof with positive
  probability, and a break at one seed within its control forces the target to at least
  `256^(-32)`.
* `Argued.SeparatedMilestone.of_milestone`: the milestone gives the separated one at its own
  profiles.
* `Argued.not_separated_of_rejecting`, `Argued.not_separated_of_breaker`: a committed game
  that accepts at no end does not meet it, and neither do parameters that a machine within
  `attack` breaks with probability 1.

What the separated statement does not say: that an honest prover is one of the machines that
`attack` admits with probability 1. `weak_printer` gives a machine that prints one honest
proof at one seed.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Finset ProtogaLattice.Protocols.IVC

/-- **A machine that wins at one seed on every tape wins with probability at least the share
of that seed.** -/
theorem evidenceChance_ge_of_seed {bits : ℕ → ℕ} (n : ℕ) (Adv : Run bits)
    (wins : List UInt8 → List Bool → Prop) (z₀ : Fin n → UInt8)
    (all : ∀ t, wins (List.ofFn z₀) (Adv (seedBits (List.ofFn z₀)) t)) :
    1 / (Fintype.card (Fin n → UInt8) : ℚ) ≤ evidenceChance n Adv wins := by
  classical
  unfold evidenceChance
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  have one : ((univ.filter fun t => wins (List.ofFn z₀) (Adv (seedBits (List.ofFn z₀)) t)).card : ℚ) /
      2 ^ bits (seedBits (List.ofFn z₀)).length = 1 := by
    rw [filter_true_of_mem fun t _ => all t, card_univ, Fintype.card_fun, Fintype.card_bool,
      Fintype.card_fin]
    push_cast
    exact div_self (by positivity)
  rw [← one]
  exact single_le_sum (f := fun z : Fin n → UInt8 =>
    ((univ.filter fun t => wins (List.ofFn z) (Adv (seedBits (List.ofFn z)) t)).card : ℚ) /
      2 ^ bits (seedBits (List.ofFn z)).length) (fun z _ => by positivity) (mem_univ z₀)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}
  {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}
  (A : ∀ seed, (S seed).Argued) (sized : Shown → Prop)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : ∀ seed, Key → Option (S seed).First → Com₁)
  (commit₂ : ∀ seed, Key → Option (S seed).Main → Com₂)
  (argue : ∀ seed, Key → Com₁ → Com₂ → (A seed).FineView → Game Bool)
  (key : List UInt8 → Key) (tag : List UInt8 → Fin cp → ZMod q)
  (cod : ∀ seed, Codec (ZMod q)
    ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)))
  {α α' Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol A sized commit₁ commit₂ argue seed).real (key seed)) α)
  (codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (A seed).game α')
  (rel : ∀ seed, (finalProtocol A sized commit₁ commit₂ argue seed).protocol.Relaxation)
  (Solves : Key → Sol → Prop)
  (strategy : PathExtractor (finalProtocol A sized commit₁ commit₂ argue) key α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attack attackC attackT : MachineProfile)

/-- **The honest side of the milestone, at profiles of its own.**

* `complete`: the opening argument is complete along the honest commitments, at every seed.
* `accepted`: at every seed the final verifier accepts some proof string for a statement
  with a valid run of the application.
* `printer`: one machine that `honest` admits prints such a proof at every 32-byte seed.
* `faithful`: the codes of the table game read every prover within the bounds of the final
  verifier.
* `table`: one machine within `honestT` prints, at the codes of the table game, a family
  that the table game accepts with probability 1 on a claim with a valid run.
* `committed`: one machine within `honestC` prints, at the codes of the committed game, a
  family with at most `n` restorations that the committed verifier accepts with probability
  1 with a view whose statement has a valid run.

No profile here is the profile of the bound. -/
structure HonestSide (honest honestC honestT : MachineProfile) (n : ℕ) : Prop where
  complete : ∀ seed, (finalProtocol A sized commit₁ commit₂ argue seed).protocol.ArgueComplete
    (key seed) () ()
  accepted : ∀ seed, ∃ (proof : List (ZMod q)) (stmt : Claim (R seed).types Unit),
    directCloseFinalVerify A sized commit₁ commit₂ argue key tag cod seed stmt proof = true ∧
      ¬ (R seed).NoValidRun stmt
  printer : ∃ (bits : ℕ → ℕ) (Adv : Run bits), honest.Admits bits Adv ∧
    evidenceChance 32 Adv (FinalHonest A sized commit₁ commit₂ argue key tag cod) = 1
  faithful : ∀ seed, (codesT seed).Faithful (FinalWithin A sized seed)
  table : TableGameHonest (fun seed => (A seed).game) codesT honestT σ
  committed : DirectCloseCommittedHonest A sized commit₁ commit₂ argue key codes honestC n

/-- **The milestone with the honest side separated from the class of the bound.**

* `honest`: the honest side at the profiles `honest`, `honestC` and `honestT`
  (`HonestSide`).
* `space`, `time`, `short`: the profile `attack` has the control of one accepted honest
  proof of at most `floor` bits and 14 units, and the time to print it. No machine within
  `attack` is asked.
* `table`, `opening`, `fs`, `lift`: the four statements of
  `Argued.direct_close_final_composition`, at the profiles `attack`, `attackC`, `attackT`.
  None is proved.
* `nontrivial`: at every seed some claim has no valid run of the application.
* `below`, `small`: the bound at the numbers is at most `target`, and `target < 1`.

It is `Argued.DirectCloseFinalMilestone` with its third, fifth and sixth conjuncts moved to
the profiles `honest`, `honestT` and `honestC`. -/
structure SeparatedMilestone (honest honestC honestT : MachineProfile) (floor : ℕ)
    (n m tree stages : ℕ) (slack fserr εopen δsetup lifterr ε₀ : ℝ) (ε : ℕ → ℝ) (target : ℝ) :
    Prop where
  honest : HonestSide A sized commit₁ commit₂ argue key tag cod codes codesT honest honestC
    honestT n
  space : floor + 14 ≤ attack.control
  time : ∀ k, k + 2 ≤ attack.time.eval k
  short : ∃ (z₀ : Fin 32 → UInt8) (out : List Bool), out.length ≤ floor ∧
    FinalHonest A sized commit₁ commit₂ argue key tag cod (List.ofFn z₀) out
  table : TableGameSound (fun seed => (A seed).game) codesT attackT σ ε
  opening : two_checkpoint_opening_assumption (finalProtocol A sized commit₁ commit₂ argue) key
    (fun _ : Unit => answer σ) rel Solves tree εopen δsetup codes δ strategy
  fs : fiat_shamir_fixed (finalProtocol A sized commit₁ commit₂ argue) key tag cod (answer σ)
    (FinalBad A) codes attack attackC n slack fserr
  lift : direct_close_aligned_lift A sized commit₁ commit₂ argue key codes codesT strategy
    attackC attackT n m lifterr
  nontrivial : ∀ seed, ∃ c : Claim (R seed).types Unit, (R seed).NoValidRun c
  below : finalBound slack fserr εopen δsetup (δ attackC n) (ε m) lifterr
    (List.replicate stages ε₀) n ≤ target
  small : target < 1

variable {A sized commit₁ commit₂ argue key tag cod codes codesT rel Solves strategy δ attack
  attackC attackT}

/-- **The honest side at `n` restorations gives the honest side at every larger number.** -/
theorem HonestSide.mono {honest honestC honestT : MachineProfile} {n n' : ℕ}
    (side : HonestSide A sized commit₁ commit₂ argue key tag cod codes codesT honest honestC
      honestT n) (le : n ≤ n') :
    HonestSide A sized commit₁ commit₂ argue key tag cod codes codesT honest honestC honestT n' :=
  ⟨side.complete, side.accepted, side.printer, side.faithful, side.table,
    committedHonest_mono le side.committed⟩

/-- **A profile with the control and the time of one honest proof admits a machine that
prints an accepted honest proof with positive probability.** The premise on `attack` is two
inequalities and no machine is asked. -/
theorem weak_printer_of_floor (z₀ : Fin 32 → UInt8) (out : List Bool)
    (honest : FinalHonest A sized commit₁ commit₂ argue key tag cod (List.ofFn z₀) out)
    (space : out.length + 14 ≤ attack.control) (time : ∀ k, k + 2 ≤ attack.time.eval k) :
    ∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
      0 < evidenceChance 32 Adv (FinalHonest A sized commit₁ commit₂ argue key tag cod) :=
  ⟨fun _ => 0, fun _ _ => out, ConstantOutput.admitted_within out attack space time,
    lt_of_lt_of_le (by positivity) (evidenceChance_ge_of_seed (bits := fun _ => 0) 32 _ _ z₀
      fun _ => honest)⟩

/-- **An accepted proof of a statement with a valid run is the output of some string of
bits**, read as `FinalHonest` reads it. -/
theorem finalHonest_of_accepted (seed : List UInt8) (proof : List (ZMod q))
    (stmt : Claim (R seed).types Unit)
    (verified : directCloseFinalVerify A sized commit₁ commit₂ argue key tag cod seed stmt
      proof = true)
    (valid : ¬ (R seed).NoValidRun stmt) :
    ∃ out, FinalHonest A sized commit₁ commit₂ argue key tag cod seed out := by
  let lifted : List (Fin q) := List.map (fun x : ZMod q => (⟨x.val, ZMod.val_lt x⟩ : Fin q)) proof
  refine ⟨_, lifted, stmt, rfl, ?_, valid⟩
  convert verified using 2
  simp only [lifted, bind_pure_comp, List.map_eq_map, List.map_map]
  exact (List.map_congr_left fun x _ => ZMod.natCast_zmod_val x).trans (List.map_id _)

variable {honest honestC honestT : MachineProfile} {floor n m tree : ℕ}
  {slack fserr εopen δsetup lifterr ε₀ target : ℝ} {ε : ℕ → ℝ}

/-- **What the separated milestone gives.** With the facts of a setup (`fits`, `hval`,
`hlt`), every machine that `attack` admits prints a proof string that the final verifier
accepts for a statement with no valid run with probability at most `target`, which is below
1. The proof reads the fields `table`, `opening`, `fs`, `lift`, `below` and `small`, and no
field of the honest side. -/
theorem SeparatedMilestone.sound {draws : ℕ}
    (milestone : SeparatedMilestone A sized commit₁ commit₂ argue key tag cod codes codesT rel
      Solves strategy δ attack attackC attackT honest honestC honestT floor n m tree
      (draws + 3) slack fserr εopen δsetup lifterr ε₀ ε target)
    (fits : ∀ seed, (A seed).Fits ε₀ draws)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv) :
    ((evidenceChance 32 Adv (FinalBreak A sized commit₁ commit₂ argue key tag cod) : ℚ) : ℝ) ≤
        target ∧ target < 1 :=
  ⟨(direct_close_final_composition A sized commit₁ commit₂ argue key tag cod codes codesT
    rel Solves strategy δ attack attackC attackT milestone.table milestone.opening milestone.fs
    (explained_path_lift_of_direct_close_aligned A sized commit₁ commit₂ argue key codes codesT
      rel strategy attackC attackT milestone.lift) fits hval hlt Adv admitted).trans
    milestone.below, milestone.small⟩

/-- **The class `attack` of a separated milestone holds a machine that prints an accepted
honest proof with positive probability**, so a profile with no control does not meet it. -/
theorem SeparatedMilestone.weak_printer {stages : ℕ}
    (milestone : SeparatedMilestone A sized commit₁ commit₂ argue key tag cod codes codesT rel
      Solves strategy δ attack attackC attackT honest honestC honestT floor n m tree stages
      slack fserr εopen δsetup lifterr ε₀ ε target) :
    ∃ (bits : ℕ → ℕ) (Adv : Run bits), attack.Admits bits Adv ∧
      0 < evidenceChance 32 Adv (FinalHonest A sized commit₁ commit₂ argue key tag cod) := by
  obtain ⟨z₀, out, short, good⟩ := milestone.short
  exact weak_printer_of_floor z₀ out good (by have := milestone.space; omega) milestone.time

/-- **A break at one seed within the control of `attack` forces the target to at least the
share of one seed**, `256^(-32)`. -/
theorem SeparatedMilestone.target_ge_of_forgery {draws : ℕ}
    (milestone : SeparatedMilestone A sized commit₁ commit₂ argue key tag cod codes codesT rel
      Solves strategy δ attack attackC attackT honest honestC honestT floor n m tree
      (draws + 3) slack fserr εopen δsetup lifterr ε₀ ε target)
    (fits : ∀ seed, (A seed).Fits ε₀ draws)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    (z₀ : Fin 32 → UInt8) (out : List Bool)
    (forged : FinalBreak A sized commit₁ commit₂ argue key tag cod (List.ofFn z₀) out)
    (space : out.length + 14 ≤ attack.control) :
    1 / (Fintype.card (Fin 32 → UInt8) : ℝ) ≤ target := by
  have admitted := ConstantOutput.admitted_within out attack space milestone.time
  have upper := (milestone.sound fits hval hlt _ admitted).1
  have lower := evidenceChance_ge_of_seed (bits := fun _ => 0) 32 (fun _ _ => out)
    (FinalBreak A sized commit₁ commit₂ argue key tag cod) z₀ fun _ => forged
  have cast := (Rat.cast_le (K := ℝ)).mpr lower
  push_cast at cast
  exact cast.trans upper

/-- **The milestone gives the separated milestone at its own profiles**, given the two
inequalities on `attack` and one short honest proof. -/
theorem SeparatedMilestone.of_milestone {stages : ℕ}
    (milestone : DirectCloseFinalMilestone A sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen
      δsetup lifterr ε₀ ε target)
    (space : floor + 14 ≤ attack.control) (time : ∀ k, k + 2 ≤ attack.time.eval k)
    (short : ∃ (z₀ : Fin 32 → UInt8) (out : List Bool), out.length ≤ floor ∧
      FinalHonest A sized commit₁ commit₂ argue key tag cod (List.ofFn z₀) out) :
    SeparatedMilestone A sized commit₁ commit₂ argue key tag cod codes codesT rel Solves
      strategy δ attack attackC attackT attack attackC attackT floor n m tree stages slack
      fserr εopen δsetup lifterr ε₀ ε target := by
  obtain ⟨complete, accepted, printer, faithful, honestT', honestC', table, opening, fs, lift,
    nontrivial, below, small⟩ := milestone
  exact ⟨⟨complete, accepted, printer, faithful, honestT', honestC'⟩, space, time, short, table,
    opening, fs, lift, nontrivial, below, small⟩

/-- **A committed game that accepts at no end does not meet the separated milestone**, at
any profiles and numbers: its final verifier accepts no proof string. -/
theorem not_separated_of_rejecting {stages : ℕ}
    (rejects : Rejecting (finalProtocol A sized commit₁ commit₂ argue) key) :
    ¬ SeparatedMilestone A sized commit₁ commit₂ argue key tag cod codes codesT rel Solves
      strategy δ attack attackC attackT honest honestC honestT floor n m tree stages slack
      fserr εopen δsetup lifterr ε₀ ε target := fun milestone => by
  obtain ⟨proof, stmt, verified, -⟩ := milestone.honest.accepted []
  obtain ⟨v, result, -⟩ := (finalVerify_eq_true_iff _ _ _ _ _ _ _ _ _).mp verified
  exact rejects.finalResult tag cod (answer σ) [] proof v result

/-- **A machine within `attack` that breaks the final verifier with probability 1 refutes
the separated milestone.** -/
theorem not_separated_of_breaker {draws : ℕ}
    (fits : ∀ seed, (A seed).Fits ε₀ draws)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv)
    (breaks : evidenceChance 32 Adv (FinalBreak A sized commit₁ commit₂ argue key tag cod) = 1) :
    ¬ SeparatedMilestone A sized commit₁ commit₂ argue key tag cod codes codesT rel Solves
      strategy δ attack attackC attackT honest honestC honestT floor n m tree (draws + 3) slack
      fserr εopen δsetup lifterr ε₀ ε target := fun milestone => by
  have bound := milestone.sound fits hval hlt Adv admitted
  have one := congrArg (fun x : ℚ => (x : ℝ)) breaks
  exact not_lt.mpr ((Rat.cast_one (α := ℝ)).symm.le.trans (one.symm.le.trans bound.1)) bound.2

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued
