import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.JointSound

/-!
# The compiled game followed by a check on the same permutation

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Game.compiled_joint_composed` (`Proofs.Transcript.Duplex.GameCompile.JointSound`) asks for a bound
on the provers with positions for the event `Simulated`, in which the prover claims the pairs at
the states with a chain from the sponge's tag. Here the event is the result of a check that runs
after the verifier and queries the permutation forward, such as the verification of a hash tree's
paths. If each of the check's queries is at a state with a chain from a root other than the
sponge's tag, the pairs it reads are pairs of the prover's permutation, and the bound asked of the
provers with positions is for the check run on their own permutation.

* `Interaction.prob_mono_answered`, `Interaction.share_mono_answered`: an event may be weakened
  on the traces that the oracle answers.
* `OffTag`: **each query of a computation is at a state with a chain, among the computation's
  own calls, from a root other than the tag.** `OffTag.pure`, `OffTag.bind`, `OffTag.run`: a
  result, a sequence, and the sponge's operations from a root other than the tag.
* `CheckedOn`: the event of the result and the revealed pairs: the property `W` of the result, and
  the check's result is its run on a function whose calls are among the pairs.
* `run_eq_of_offTag`: on the pairs of `Simulated`, that run is the run on the prover's
  permutation.
* `compiled_joint_checked`: **the bound.** For an adversary of at most `Q` queries and a check of
  at most `Pq` queries that is `OffTag`, the share of the permutations on which the verifier
  accepts and the result of the proof, the verifier and the check has `W` is at most
  `permSlack · (D · N · ε + δ)` plus the capacity collisions, where `δ` bounds, for every prover
  with positions of at most `N` queries and `D · N` restorations, the probability over its
  permutation and the coins that the game's result on its path is in `P` and is the verdict in
  its output, the output has `W`, and the check on its permutation returns what the output
  holds.

Scope. The check queries forward. The class of adversaries is every computation of at most `Q`
forward and inverse queries that returns a proof. The bound `δ` is a hypothesis on the game: it
is what a theorem for the interactive game with positions gives when its event reads the
permutation through a check.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

namespace Interaction

variable {T U β : Type}

/-- An event may be weakened on the traces whose answers are the oracle's. -/
theorem prob_mono_answered (O : T → U) (I : Interaction T U β)
    {E E' : List (T × U) → β → Prop}
    (imp : ∀ tr a, (∀ e ∈ tr, e.2 = O e.1) → E tr a → E' tr a) : prob O I E ≤ prob O I E' := by
  classical
  induction I generalizing E E' with
  | done a =>
      simp only [prob]
      by_cases h : E [] a
      · rw [ite_eq_left h, ite_eq_left (imp _ _ (fun _ he => absurd he List.not_mem_nil) h)]
      · rw [ite_eq_right h]
        split_ifs <;> norm_num
  | draw C next ih => exact Finset.expect_le_expect fun c _ => ih c imp
  | query t k ih =>
      refine ih _ fun tr a answered => imp _ a fun e he => ?_
      rcases List.mem_cons.mp he with rfl | he
      · rfl
      · exact answered e he

/-- The same over a family of oracles. -/
theorem share_mono_answered {Ω : Type} [Fintype Ω] (ans : Ω → T → U) (I : Interaction T U β)
    {E E' : Ω → List (T × U) → β → Prop}
    (imp : ∀ ω tr a, (∀ e ∈ tr, e.2 = ans ω e.1) → E ω tr a → E' ω tr a) :
    share ans I E ≤ share ans I E' :=
  div_le_div_of_nonneg_right
    (Finset.sum_le_sum fun ω _ => prob_mono_answered (ans ω) I (imp ω)) (Nat.cast_nonneg _)

end Interaction

variable {α γ : Type} {F : Type}

section OffTag

variable [AddCommGroup F] {r c : ℕ} {roots : Finset (Fin c → F)} {tag : Fin c → F}

/-- **Each query of the computation is at a state with a chain from a root other than `tag`**,
among the computation's own calls, on every function. -/
def OffTag {β : Type} (roots : Finset (Fin c → F)) (tag : Fin c → F) (C : BlockComp F r c β) :
    Prop :=
  ∀ O : Block F r c → Block F r c, ∀ p ∈ C.trace O,
    ∃ ch, BTChain roots (C.trace O) p.1 ch ∧ chainRoot p.1 ch ≠ tag

omit [AddCommGroup F] in
theorem OffTag.pure {β : Type} (b : β) : OffTag roots tag (OracleComp.pure b : BlockComp F r c β) :=
  fun _ _ hp => absurd hp List.not_mem_nil

omit [AddCommGroup F] in
theorem OffTag.bind {β δ : Type} {A : BlockComp F r c β} {f : β → BlockComp F r c δ}
    (hA : OffTag roots tag A) (hf : ∀ b, OffTag roots tag (f b)) : OffTag roots tag (A.bind f) := by
  intro O p hp
  rw [OracleComp.trace_bind] at hp ⊢
  rcases List.mem_append.mp hp with hp | hp
  · obtain ⟨ch, chain, root⟩ := hA O p hp
    exact ⟨ch, btChain_mono (fun _ h => List.mem_append_left _ h) chain, root⟩
  · obtain ⟨ch, chain, root⟩ := hf _ O p hp
    exact ⟨ch, btChain_mono (fun _ h => List.mem_append_right _ h) chain, root⟩

/-- **The sponge's operations from a root other than the tag**: each call is at a state with the
chain of the calls before it from the root. -/
theorem OffTag.run {root : Fin c → F} (hroot : root ∈ roots) (hne : root ≠ tag)
    (ops : List (SpongeOp F)) : OffTag roots tag (Duplex.run (r := r) root ops) := by
  intro O p hp
  obtain ⟨tr₁, tr₂, split⟩ := List.append_of_mem hp
  have follows := Duplex.follows_run O root ops
  rw [split] at follows
  have before := Duplex.follows_prefix (q := p.1) (o := p.2) follows
  have among : ∀ e ∈ tr₁, e ∈ (Duplex.run (r := r) root ops).trace O := fun e he => by
    rw [split]
    exact List.mem_append_left _ he
  exact ⟨_, Duplex.btChain_follows before among
      (show BTChain roots ((Duplex.run (r := r) root ops).trace O) (0, root) [] from hroot),
    by rw [Duplex.chainRoot_follows (ch₀ := []) before fun _ hx => hx]; exact hne⟩

end OffTag

section Checked

variable [AddCommGroup F] [Fintype F] [DecidableEq F] {r c : ℕ} {tag : Fin c → F}
  {roots : Finset (Fin c → F)} {β : Type}

/-- **The event of a result and the revealed pairs that a check gives**: the result has `W`, and
its last part is the check's result on a function whose calls are among the pairs. -/
def CheckedOn (chk : β → BlockComp F r c γ) (W : β × γ → Prop) (out : β × γ)
    (h : List (Block F r c × Block F r c)) : Prop :=
  W out ∧ ∃ O : Block F r c → Block F r c,
    (∀ p ∈ (chk out.1).trace O, p ∈ h) ∧ (chk out.1).run O = out.2

omit [AddCommGroup F] [Fintype F] [DecidableEq F] in
/-- **A check off the tag reads the prover's permutation.** Among pairs with unique chains, of
which each is a pair that `σ` answers or is at a state with a chain from the tag, a run of the
check whose calls are among the pairs is its run on `σ`. -/
theorem run_eq_of_offTag {C : BlockComp F r c γ} (off : OffTag roots tag C)
    {h real : List (Block F r c × Block F r c)} {σ : Perm (Block F r c)} (agrees : Agrees σ real)
    (unique : ChainsUnique roots h)
    (sites : ∀ p ∈ h, p ∈ real ∨ ∃ ch, BTChain roots h p.1 ch ∧ chainRoot p.1 ch = tag)
    {O : Block F r c → Block F r c} (among : ∀ p ∈ C.trace O, p ∈ h) : C.run σ = C.run O := by
  refine OracleComp.run_eq_of_trace fun e he => ?_
  obtain ⟨ch, chain, root⟩ := off O e he
  rcases sites e (among e he) with known | ⟨ch', chain', root'⟩
  · exact agrees e known
  · rw [unique e.1 ch ch' (btChain_mono among chain) chain'] at root
    exact absurd root' root

open Classical in
/-- **The compiled verifier and a check on the same permutation.** Let each path of `g` off the
bad sets end in `P`, with bad sets of density at most `ε` and runs of at most `D` draws. Let
`chk` be a check of the proof and the verifier's result, of at most `Pq` forward queries, each
at a state with a chain from a root other than the sponge's tag. Let `δ` bound, for every prover
with positions of `g` that asks at most `N = Q + calls g cod r + Pq` queries of a uniform
permutation and restores at most `D · N` times, the probability that the game's result on its
path is in `P` and is the verdict in its output, the output has `W`, and the check on its
permutation returns what the output holds. Then for every adversary of at most `Q` queries, the
share of the permutations on which the verifier accepts and the proof, the verifier's result and
the check's result have `W` is at most `permSlack · (D · N · ε + δ)` plus the capacity collisions
of `N` queries. -/
theorem compiled_joint_checked (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0) (hr : 0 < r) (htag : tag ∈ roots)
    (P : α → Prop) (avoids : g.Avoids P) {ε δ : ℝ} (density : g.DensityLe ε) (nonneg : 0 ≤ ε)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q Pq : ℕ}
    (hA : A.QueryBound Q) {chk : List F × Option α → BlockComp F r c γ}
    (hchk : ∀ pr, (chk pr).QueryBound Pq) (off : ∀ pr, OffTag roots tag (chk pr))
    (hN : Q + calls g cod r + Pq ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c)
    (W : (List F × Option α) × γ → Prop) (hδ : 0 ≤ δ)
    (each : ∀ X : Restorer (PermQuery (Block F r c)) (Block F r c) g
        (((List F × Option α) × γ) × List (Block F r c × Block F r c)),
      X.AtMost (D * (Q + calls g cod r + Pq)) → X.Asks (Q + calls g cod r + Pq) →
        Interaction.share (fun σ : Perm (Block F r c) => PermQuery.answer σ) (X.erase [])
          (fun σ _ y => (∀ a, y.2 = some a → P a) ∧ (∃ a, y.2 = some a ∧ y.1.1.1.2 = some a) ∧
            W y.1.1 ∧ (chk y.1.1.1).run σ = y.1.1.2) ≤ δ) :
    (#{σ : Perm (Block F r c) |
          ((compiledThen g tag cod A fun pr => (chk pr).mapQuery Sum.inl).run
            (PermQuery.answer σ)).1.2.isSome ∧
          W ((compiledThen g tag cod A fun pr => (chk pr).mapQuery Sum.inl).run
            (PermQuery.answer σ))} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) (Q + calls g cod r + Pq) *
          (((D * (Q + calls g cod r + Pq) : ℕ) : ℝ) * ε + δ) +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
          (Q + calls g cod r + Pq) : ℚ) : ℝ) := by
  refine le_trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card ?_))
      (Nat.cast_nonneg _))
    (compiled_joint_composed g cod positive runs hr htag P avoids density nonneg hA
      (post := fun pr => (chk pr).mapQuery Sum.inl) (fun pr => (hchk pr).mapQuery Sum.inl) hN hC
      (CheckedOn chk W) hδ fun X atMost asks => le_trans ?_ (each X atMost asks))
  · intro σ hσ
    rw [mem_filter] at hσ ⊢
    have first : ((compiledThen g tag cod A fun pr => (chk pr).mapQuery Sum.inl).run
        (PermQuery.answer σ)).1 = (compiledExperiment g tag cod A).run (PermQuery.answer σ) := by
      rw [run_compiledThen]
    refine ⟨hσ.1, hσ.2.1, hσ.2.2, fun x => σ x, fun p hp => ?_, ?_⟩
    · rw [first] at hp
      rw [mem_known]
      refine Or.inr ⟨(Sum.inl p.1, p.2), ?_, rfl⟩
      rw [trace_compiledThen, OracleComp.trace_mapQuery]
      exact List.mem_append_right _ (List.mem_map.mpr ⟨p, hp, rfl⟩)
    · rw [run_compiledThen, OracleComp.run_mapQuery]
      rfl
  · refine Interaction.share_mono_answered _ _ fun σ tr y answered event => ?_
    obtain ⟨inP, verdict, ⟨hW, O, among, result⟩, -, unique, sites⟩ := event
    refine ⟨inP, verdict, hW, ?_⟩
    rw [← result]
    exact run_eq_of_offTag (off _)
      (agrees_known answered fun _ hp => absurd hp List.not_mem_nil) unique sites among

end Checked

end ProtogaLattice.Compression.Game
