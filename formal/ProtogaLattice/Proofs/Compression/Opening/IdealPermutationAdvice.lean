import ProtogaLattice.Proofs.Compression.Opening.IdealPermutationRow

/-!
# The ideal-permutation model: knowledge of the committed tables, and advice

Decision record: `paper/decisions/DR-052-two-slot-ivc-sound.md`, sections 11 and 12.

* `IdealRow.ideal_knowledge`: **knowledge soundness at the tables, beside soundness.** For
  every event of the view, the verifier on bytes accepts with a view in the event at most
  as often as the named rewinding strategy returns tables that explain an accepted path
  with such a view, up to the outer step's factor and error, the inner step's, the opening
  argument's error and its kernel term. The strategy reruns a prover of the committed game
  at most `2 (n + 2) tree` times in expectation.
* `IdealAdversary.fix`, `IdealAdversary.fix_queries`, `IdealRow.chance_le_sum_fix`,
  `IdealRow.Sound.advice`: **`advice` bits of advice cost at most a factor `2^advice`.** The
  adversary's advice is one of `2^advice` strings, and at each string it is an adversary
  with no advice.
* `IdealRow.SoundWithAdvice`, `IdealRow.Sound.mono`: the statement with advice, and that a
  bound passes to every larger number.

What is not here. The run's witnesses are not extracted: the strategy returns the tables of
the two commitments. The factor `2^advice` is the guessing bound and is useless above about
100 bits. The literature's route for advice about a random permutation is ePrint 2018/226
(Coretti, Dodis, Guo), Theorem 1: a bound in the bit-fixing model with `P` fixed points
passes to `S` bits of advice at an added `6 (S + log γ⁻¹) · T / P + γ`, with `T` the
combined queries of the adversary and the game. No bound of this verifier in the
bit-fixing model is proved here, so that theorem is not applied.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open scoped BigOperators
open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame ProtogaLattice.Exec.IVC.Lane

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] {K : Type} [Field K] [DecidableEq K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {E Shown : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra E K]
  {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
  {σ : Perm (Block (ZMod q) rt cp)}

namespace OpeningInstance

variable {Paths : ∀ seed, (∀ kind, Fin (Ds seed kind).queries → Fin ν → Bool) →
    (R seed).CloseTranscript (Ds seed) E → Prop}
  {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E (Paths seed)}
  {A : ∀ seed, (S seed).Argued} {sized : Shown → Prop}

namespace IdealAdversary

variable {P : IdealRow A sized} {advice tape : ℕ}

/-- **The adversary at one advice string**: an adversary with no advice. -/
def fix (Adv : IdealAdversary P advice tape) (a : Fin advice → Bool) :
    IdealAdversary P 0 tape :=
  ⟨fun _ _ => finZeroElim, fun _ => Adv.run a⟩

theorem fix_queries {Adv : IdealAdversary P advice tape} {outer inner : ℕ}
    (queries : Adv.Queries outer inner) (a : Fin advice → Bool) :
    (Adv.fix a).Queries outer inner :=
  fun _ seed coins => queries a seed coins

end IdealAdversary

namespace IdealRow

variable (P : IdealRow A sized)

open Classical in
/-- **An adversary with advice wins at most as often as its fixed versions together.** On
each permutation and inner oracle the advice is one string, and the adversary prints what
its version at that string prints. -/
theorem chance_le_sum_fix (limit : ℕ) {advice tape : ℕ} (Adv : IdealAdversary P advice tape) :
    P.chance limit Adv ≤ ∑ a : Fin advice → Bool, P.chance limit (Adv.fix a) := by
  unfold chance seedMean
  simp only [← Finset.expect_sum_comm]
  refine Finset.expect_le_expect fun z _ => Finset.expect_le_expect fun coins _ =>
    Finset.expect_le_expect fun inner _ => ?_
  rw [← Finset.sum_div, ← Nat.cast_sum]
  refine div_le_div_of_nonneg_right (Nat.cast_le.mpr ?_) (Nat.cast_nonneg _)
  refine (card_le_card fun outer inside => ?_).trans Finset.card_biUnion_le
  exact mem_biUnion.mpr ⟨Adv.hint outer inner, mem_univ _,
    mem_filter.mpr ⟨mem_univ _, (mem_filter.mp inside).2⟩⟩

/-- **Every adversary with `advice` bits of advice whose versions at each advice string are
of the class, with at most `outer` and `inner` queries, wins with probability at most
`bound`.** -/
def SoundWithAdvice (admits : P.Class) (limit advice outer inner : ℕ) (bound : ℝ) : Prop :=
  ∀ (tape : ℕ) (Adv : IdealAdversary P advice tape), (∀ a, admits tape (Adv.fix a)) →
    Adv.Queries outer inner → P.chance limit Adv ≤ bound

variable {P}

/-- **Advice costs at most a factor `2^advice`.** A bound on every adversary of a class with
no advice gives `2^advice` times that bound on every adversary with `advice` bits whose
versions at each advice string are of the class, at the same counts of queries. It is the
guessing bound. -/
theorem Sound.advice {admits : P.Class} {limit outer inner : ℕ} {bound : ℝ}
    (sound : P.Sound admits limit outer inner bound) (advice : ℕ) :
    P.SoundWithAdvice admits limit advice outer inner (2 ^ advice * bound) := by
  intro tape Adv admitted queries
  refine (P.chance_le_sum_fix limit Adv).trans ?_
  refine (Finset.sum_le_sum fun a _ =>
    sound tape (Adv.fix a) (admitted a) (IdealAdversary.fix_queries queries a)).trans
      (le_of_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin,
    nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]

/-- A bound passes to every larger number. -/
theorem Sound.mono {admits : P.Class} {limit outer inner : ℕ} {bound bound' : ℝ}
    (sound : P.Sound admits limit outer inner bound) (le : bound ≤ bound') :
    P.Sound admits limit outer inner bound' :=
  fun tape Adv admitted queries => (sound tape Adv admitted queries).trans le

variable (P) {α Sol : Type}
  (codes : ∀ seed, Restorer.Codes (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    ((P.row.protocol seed).real (fixedKey P.row.key seed)) α)
  (rel : ∀ seed, (P.row.protocol seed).protocol.Relaxation) (Solves : P.row.Key → Sol → Prop)
  (strategy : PathExtractor P.row.protocol (fixedKey P.row.key) α Sol)
  (δ : MachineProfile → ℕ → ℝ) (attackC : MachineProfile)

/-- **Knowledge soundness at the committed tables, in the ideal-permutation model.** For
every event `Bad` of the view and every adversary of the class `admits`, with no advice, at
most `outer` queries of the outer permutation and at most `inner` of the inner oracle, there is a family of
state-restoration provers of the committed games, printed within `attackC`, with at most
`n` restorations, such that

* the named strategy reruns the family at most `2 (n + 2) tree` times in expectation, and
* the probability that the final verifier accepts the adversary's string with a view in
  `Bad` is at most `permSlack(N)` times the following, plus `spongeError(N)`: the inner
  step's factor times the sum of the opening argument's error
  `(n + 1) (εopen + Σ es) + δsetup`, its kernel term `δ attackC n` and the probability that
  the strategy's tables explain an accepted path with a view in `Bad`; plus the inner
  step's error.

So an accepted string comes with tables that the extractor returns, or the adversary is
charged to one of the named terms. Assumed: the inner step for `Bad` and the opening
assumption. The lift and the table game are not used.

Where the extractor rewinds. The strategy is a `Rewinder` of the committed game: it reruns
the prover from positions of its first run. The expected number of reruns is the bound
above, the first conjunct of `checkpoint_extraction_pair`. The simulator of the outer step
does not rewind the adversary: it answers each query once.

What is extracted. The tables of the two commitments along the accepted path
(`Committed.PathExplained`), not the run's witnesses. -/
theorem ideal_knowledge (admits : P.Class) (Bad : ∀ seed, (A seed).FineView → Prop)
    (limit : ℕ)
    {D outer inner n tree draws : ℕ} {slack fserr εopen δsetup ε₀ : ℝ}
    (positive : ∀ z : Fin 32 → UInt8,
      Codec.Positive (P.shape (List.ofFn z)) (P.row.codec (List.ofFn z)))
    (runs : ∀ z : Fin 32 → UInt8, RunsLe D (P.shape (List.ofFn z)) 0) (hr : 0 < rt)
    (few : outer + P.row.calls ≤ Fintype.card (ZMod q) ^ rt)
    (hC : 2 ≤ Fintype.card (ZMod q) ^ cp)
    (step : P.InnerStep codes admits Bad limit D outer inner n attackC slack fserr)
    (opening : two_checkpoint_opening_assumption P.row.protocol (fixedKey P.row.key)
      (fun τ : Perm (Block (ZMod q) rt cp) => answer τ) rel Solves tree εopen δsetup codes δ
      strategy)
    (fits : ∀ seed, (A seed).Fits ε₀ draws)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    {tape : ℕ} (Adv : IdealAdversary P 0 tape) (admitted : admits tape Adv)
    (queries : Adv.Queries outer inner) :
    ∃ (tape' : ℕ) (prover : CommittedProvers (PermQuery (Block (ZMod q) rt cp))
        (Block (ZMod q) rt cp) P.row.protocol (fixedKey P.row.key) α tape'),
      Restorer.Prints (g := fun seed => (P.row.protocol seed).real (fixedKey P.row.key seed))
        attackC tape' codes prover ∧
      (∀ (z : Fin 32 → UInt8) (coins : Fin tape' → Bool),
        (prover (List.ofFn z) coins).AtMost n) ∧
      pathReruns P.row.protocol (fixedKey P.row.key)
        (fun τ : Perm (Block (ZMod q) rt cp) => answer τ) prover strategy ≤
          2 * ((n : ℝ) + 2) * tree ∧
      P.viewChance Bad limit Adv ≤
        permSlack (Fintype.card (Block (ZMod q) rt cp)) (outer + P.row.calls) *
            (slack * ((((n : ℝ) + 1) * (εopen + (List.replicate (draws + 3) ε₀).sum) + δsetup) +
              δ attackC n +
              pathShare P.row.protocol (fixedKey P.row.key)
                (fun τ : Perm (Block (ZMod q) rt cp) => answer τ) prover strategy
                (fun seed z => ∃ y, Committed.PathExplained (rel seed)
                  (fixedKey P.row.key seed) z y ∧ Bad seed y.1)) + fserr) +
          ((Duplex.spongeError 1 0 (Fintype.card (ZMod q) ^ rt) (Fintype.card (ZMod q) ^ cp)
            (outer + P.row.calls) : ℚ) : ℝ) := by
  obtain ⟨hslack, -, inside⟩ := step
  obtain ⟨tape', prover, prints, atMost, hybrid⟩ := inside tape Adv admitted queries
  have pair := opening (List.replicate (draws + 3) ε₀)
    (fun e inside => (List.eq_of_mem_replicate inside).symm ▸ (fits []).shell.nonneg)
    (fun seed => (A seed).fine_inShapeAt _ _ _ _)
    (fun seed x first => (A seed).fine_stageCostLe _ _ _ _ (fits seed) (hval seed) (hlt seed)
      x first)
  have accepted := pair.accepted Bad attackC prover prints atMost
  refine ⟨tape', prover, prints, atMost, (pair tape' n prover atMost).1, ?_⟩
  refine (P.viewChance_le_hybrid Bad limit Adv queries positive runs hr few hC).trans
    (add_le_add (mul_le_mul_of_nonneg_left ?_ (permSlack_nonneg _ _)) le_rfl)
  refine hybrid.trans (add_le_add (mul_le_mul_of_nonneg_left ?_ (zero_le_one.trans hslack))
    le_rfl)
  exact accepted

end IdealRow

end OpeningInstance

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
