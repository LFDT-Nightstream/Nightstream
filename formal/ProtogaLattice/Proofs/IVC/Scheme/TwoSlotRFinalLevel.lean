import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalHonest
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalConverse

/-!
# Variant R: what the milestone forces on its numbers and on its level

Decision record: `paper/decisions/DR-050-final-composition.md`, section 9.

`DirectCloseFinalMilestone` names a target error `target < 1` and asks that some claim has
no valid run. This file has what those two conjuncts exclude, what the milestone forces on
the numbers it is stated at, and the directions in which it is monotone.

* `DirectCloseCoin.fine_follow_nil`, `not_committedHonest_zero`, `not_milestone_zero`:
  **the milestone does not hold with no restoration.**
* `truncated_milestone_slack`: **the milestone in the shape of the truncated instance
  forces `slack · (n + 1) · stages · ε₀ < 1`.**
* `committedHonest_mono`: the committed class holds an honest family at every larger number
  of restorations.
* `direct_close_table_zero_of_valid`, `not_milestone_of_valid`: **where every claim has a
  valid run the bound on the table game holds at 0 for free, and the milestone does not
  hold.**
* `milestone_target_mono`, `milestone_raise`, `milestone_attack_antitone`, `sound_envelope`:
  the milestone at a larger target, at a larger Fiat-Shamir error, at a profile `attack`
  that admits fewer machines, and the bound on the table game at the lower envelope of `ε`.
* `not_milestone_of_breaker`: **a machine within `attack` that breaks the final verifier
  with probability 1 refutes the milestone.**

What the monotone directions say. The milestone at a target is the milestone at every
larger target below 1, so the security level of a milestone is the target it is stated at
and no more. It asks no lower bound on `attack` beyond the machine that prints an honest
proof.
-/

namespace ProtogaLattice.Compression.Game.Restorer

open ProtogaLattice.Protocols.IVC ProtogaLattice.Compression.Game.Interaction

variable {T F α β : Type} {g : Game β}

theorem all_replay_of_atMost_zero : ∀ (X : Restorer T F g α), X.AtMost 0 →
    ∀ pre acc, All (X.replay pre acc) fun y => y.1 = acc
  | .query t k, atMost, pre, acc => fun u => by
      cases atMost with
      | query h => exact all_replay_of_atMost_zero (k u) (h u) pre acc
  | .restore p next, atMost, _, _ => by cases atMost
  | .name p a, _, _, acc => rfl

end ProtogaLattice.Compression.Game.Restorer

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game.Interaction

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]
  {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E) (sized : Shown → Prop)
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
  (argue : Key → Com₁ → Com₂ → S.FineView → Game Bool) (key : Key)

omit [Nonempty Com₁] in
theorem rest_follow_nil (c₁ : Com₁) : ∀ (x₁ : Option {x : R.Seen // x.Sized})
    (p : Pos ((S.fineRest sized commit₂ argue x₁).real key ((), c₁))) (v : S.FineView),
    follow _ [] p ≠ some (v, true) := by
  rintro (_ | x₁) p v followed
  · have h : follow (Game.pure ((none : S.FineView), false)) [] p = some (v, true) := followed
    simp [follow] at h
  · match p with
    | none => exact absurd followed (by simp [fineRest, CommitProtocol.real, follow])
    | some ⟨x, p'⟩ => exact absurd followed (by simp [fineRest, CommitProtocol.real, follow])

/-- **With no answered restoration no path of the committed game is accepted.** -/
theorem fine_follow_nil (p : Pos ((S.fine sized commit₁ commit₂ argue).real key))
    (v : S.FineView) : follow _ [] p ≠ some (v, true) := by
  intro followed
  match p with
  | none => exact absurd followed (by simp [Committed.real, follow])
  | some ⟨m, p'⟩ =>
    have h := followed
    simp only [Committed.real, follow] at h
    exact S.rest_follow_nil sized commit₂ argue key m.2 m.1 p' v h

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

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
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E} {sized : Shown → Prop}
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  {commit₁ : ∀ seed, Key → Option (S seed).First → Com₁}
  {commit₂ : ∀ seed, Key → Option (S seed).Main → Com₂}
  {argue : ∀ seed, Key → Com₁ → Com₂ → (S seed).FineView → Game Bool}
  {key : List UInt8 → Key} {tag : List UInt8 → Fin cp → ZMod q}
  {cod : ∀ seed, Codec (ZMod q) ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed))}
  {α α' Sol : Type}
  {codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((finalProtocol S sized commit₁ commit₂ argue seed).real (key seed)) α}
  {codesT : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (S seed).game α'}
  {rel : ∀ seed, (finalProtocol S sized commit₁ commit₂ argue seed).protocol.Relaxation}
  {Solves : Key → Sol → Prop}
  {strategy : PathExtractor (finalProtocol S sized commit₁ commit₂ argue) key α Sol}
  {δ : MachineProfile → ℕ → ℝ} {attack attack' attackC attackT : MachineProfile}
  {n m tree stages : ℕ} {slack fserr fserr' εopen δsetup lifterr ε₀ target target' : ℝ}
  {ε : ℕ → ℝ}

/-- **The committed class holds no honest family with no restoration**, for every
commitments, opening argument, codes and profile. -/
theorem not_committedHonest_zero :
    ¬ DirectCloseCommittedHonest S sized commit₁ commit₂ argue key codes attackC 0 := by
  rintro ⟨tape, prover, -, atMost, share⟩
  have zero : acceptedShare (finalProtocol S sized commit₁ commit₂ argue) key
      (fun _ : Unit => answer σ) prover (FinalGood S) = 0 := by
    refine seedMean_eq fun z b => (share_const _ _ fun _ => ?_)
    refine prob_zero_of_all _ _ ((Restorer.all_replay_of_atMost_zero _ (atMost z b) [] []).mono ?_)
    rintro y nil ⟨v, followed, -⟩
    rw [nil] at followed
    exact (S (List.ofFn z)).fine_follow_nil sized _ _ _ _ _ v followed
  rw [zero] at share
  exact zero_ne_one share

/-- **The milestone does not hold with no restoration.** -/
theorem not_milestone_zero :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes codesT rel
      Solves strategy δ attack attackC attackT 0 m tree stages slack fserr εopen δsetup lifterr
      ε₀ ε target :=
  fun milestone => not_committedHonest_zero milestone.2.2.2.2.2.1

/-- **The milestone in the shape of the truncated instance forces
`slack · (n + 1) · stages · ε₀ < 1`**, so the factor of the Fiat-Shamir step is below
`1 / ((n + 1) · stages · ε₀)`. The shape is the one with the opening errors and the lift
error 0, at a kernel term 0. -/
theorem truncated_milestone_slack
    (milestone : DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree stages slack fserr 0 0 0 ε₀ ε
      target)
    (kernel : δ attackC n = 0) :
    slack * (((n + 1 : ℕ) : ℝ) * (stages * ε₀)) < 1 := by
  obtain ⟨-, -, -, -, -, -, table, -, fs, lift, -, below, small⟩ := milestone
  obtain ⟨tape, prover, prints, atMost⟩ := lift.2.1
  obtain ⟨tape', lifted, printsT, atMostT, -⟩ := lift.2.2 tape prover prints atMost
  have nonneg : 0 ≤ ε m :=
    ((seedMean_const tape' 0).ge.trans (seedMean_mono fun _ _ => prob_nonneg _ _ _)).trans
      (table tape' lifted m printsT atMostT)
  have one := fs.1
  have err := fs.2.1
  have below' := below.trans_lt small
  rw [kernel] at below'
  simp only [finalBound, List.sum_replicate, nsmul_eq_mul, zero_add, add_zero] at below'
  nlinarith [mul_nonneg (zero_le_one.trans one) nonneg]

/-- **The committed class holds an honest family at every larger number of restorations.** -/
theorem committedHonest_mono {n' : ℕ} (le : n ≤ n')
    (committed : DirectCloseCommittedHonest S sized commit₁ commit₂ argue key codes attackC n) :
    DirectCloseCommittedHonest S sized commit₁ commit₂ argue key codes attackC n' := by
  obtain ⟨tape, prover, prints, atMost, share⟩ := committed
  exact ⟨tape, prover, prints, fun z b => (atMost z b).mono le, share⟩

/-- **Where every claim has a valid run the bound on the table game holds at 0**, at every
codes and every profile, with no property of the game. -/
theorem direct_close_table_zero_of_valid
    (valid : ∀ seed (c : Claim (R seed).types Unit), ¬ (R seed).NoValidRun c) :
    DirectCloseCompressedSound S codesT attackT (fun _ => 0) := by
  intro tape prover k _ _
  refine (seedMean_eq fun z b => ?_).le
  refine prob_zero_of_all _ _ (All.of_forall ?_ _)
  rintro y ⟨T, -, bad⟩
  exact valid _ _ bad

/-- **A setup with a seed at which every claim has a valid run does not meet the
milestone.** Without the conjunct that some claim has no valid run such a setup met an
earlier form of the milestone at the factor 1 and the errors 0, with nothing assumed of the
table game or of the Fiat-Shamir step. -/
theorem not_milestone_of_valid {seed : List UInt8}
    (valid : ∀ c : Claim (R seed).types Unit, ¬ (R seed).NoValidRun c) :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes codesT rel
      Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen δsetup lifterr
      ε₀ ε target := fun milestone => by
  obtain ⟨c, none⟩ := milestone.2.2.2.2.2.2.2.2.2.2.1 seed
  exact valid c none

/-- **The milestone at a target gives the milestone at every larger target below 1.** -/
theorem milestone_target_mono
    (milestone : DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen
      δsetup lifterr ε₀ ε target)
    (le : target ≤ target') (small : target' < 1) :
    DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen
      δsetup lifterr ε₀ ε target' := by
  obtain ⟨complete, accepted, printer, faithful, honestT, honestC, table, opening, fs, lift,
    nontrivial, below, -⟩ := milestone
  exact ⟨complete, accepted, printer, faithful, honestT, honestC, table, opening, fs, lift,
    nontrivial, below.trans le, small⟩

/-- **The milestone at `attack` gives the milestone at every profile that admits no more
machines and admits a printer.** -/
theorem milestone_attack_antitone
    (milestone : DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen
      δsetup lifterr ε₀ ε target)
    (fewer : ∀ (bits : ℕ → ℕ) (Adv : Run bits), attack'.Admits bits Adv → attack.Admits bits Adv)
    (printer : ∃ (bits : ℕ → ℕ) (Adv : Run bits), attack'.Admits bits Adv ∧
      evidenceChance 32 Adv (FinalHonest S sized commit₁ commit₂ argue key tag cod) = 1) :
    DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack' attackC attackT n m tree stages slack fserr εopen
      δsetup lifterr ε₀ ε target := by
  obtain ⟨complete, accepted, -, faithful, honestT, honestC, table, opening, fs, lift, rest⟩ :=
    milestone
  exact ⟨complete, accepted, printer, faithful, honestT, honestC, table, opening,
    ⟨fs.1, fs.2.1, fun bits Adv admitted => fs.2.2 bits Adv (fewer bits Adv admitted)⟩, lift,
    rest⟩

/-- **The milestone at a Fiat-Shamir error gives the milestone at every larger error whose
bound is at most the target.** -/
theorem milestone_raise
    (milestone : DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree stages slack fserr εopen
      δsetup lifterr ε₀ ε target)
    (le : fserr ≤ fserr')
    (below' : finalBound slack fserr' εopen δsetup (δ attackC n) (ε m) lifterr
      (List.replicate stages ε₀) n ≤ target) :
    DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree stages slack fserr' εopen
      δsetup lifterr ε₀ ε target := by
  obtain ⟨complete, accepted, printer, faithful, honestT, honestC, table, opening, fs, lift,
    nontrivial, -, small⟩ := milestone
  refine ⟨complete, accepted, printer, faithful, honestT, honestC, table, opening,
    ⟨fs.1, fs.2.1.trans le, fun bits Adv admitted => ?_⟩, lift, nontrivial, below', small⟩
  obtain ⟨tape, prover, prints, atMost, bound⟩ := fs.2.2 bits Adv admitted
  exact ⟨tape, prover, prints, atMost, bound.trans (by linarith)⟩

/-- **The bound on the table game at `ε` is one at the lower envelope of `ε`**: at `k` it
holds with `ε k'` for every `k' ≥ k`. A function `ε` that is not monotone gives nothing
below its lower envelope. -/
theorem sound_envelope (table : DirectCloseCompressedSound S codesT attackT ε) {k k' : ℕ}
    (le : k ≤ k') :
    DirectCloseCompressedSound S codesT attackT (fun j => if j = k then ε k' else ε j) := by
  intro tape prover j prints atMost
  by_cases same : j = k
  · subst same
    exact (table tape prover k' prints fun z b => (atMost z b).mono le).trans_eq
      (ite_eq_left rfl).symm
  · exact (table tape prover j prints atMost).trans_eq (ite_eq_right same).symm

/-- **A machine within `attack` that breaks the final verifier with probability 1 refutes
the milestone.** The converse `direct_close_final_breaker_of_ensure` gives such a machine
within a profile that it does not name, so it refutes the milestone only at profiles that
admit that machine. -/
theorem not_milestone_of_breaker {rounds wVars : ℕ}
    (fits : ∀ seed, (S seed).Fits ε₀)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    (bound : ∀ seed V, ((S seed).batch V).n ≤ rounds) (vars : ∀ seed, (S seed).wVars = wVars)
    {bits : ℕ → ℕ} (Adv : Run bits) (admitted : attack.Admits bits Adv)
    (breaks : evidenceChance 32 Adv (FinalBreak S sized commit₁ commit₂ argue key tag cod) = 1) :
    ¬ DirectCloseFinalMilestone S sized commit₁ commit₂ argue key tag cod codes
      codesT rel Solves strategy δ attack attackC attackT n m tree (rounds + wVars + 10) slack
      fserr εopen δsetup lifterr ε₀ ε target := fun milestone => by
  have both := milestone.sound fits hval hlt bound vars Adv admitted
  rw [breaks] at both
  have h := both.1.trans_lt both.2
  simp at h

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
