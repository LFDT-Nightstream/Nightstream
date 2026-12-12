import ProtogaLattice.Proofs.IVC.Scheme.Lemma17

/-!
# Lemma 17's reverse extraction for two IVC claims on one tape

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2. DR-037's
memory run is two IVC runs with their own keys: the step run and its one-step close. One prover
names both claims on one tape. The reverse extraction runs on the step run's IVC, and then on the
close's IVC from the step chain's last stage, so both extractions sit on the close chain's last
tape. Its failures are those of the two chains, each on its own share of the last tape.

* `Chain.root`, `Chain.claim_root`, `Chain.card_root`: the projection of a chain's last tape onto
  its first stage's tape, which keeps the claim, and keeps the share of every set of tapes, as
  `Chain.card_claim` does for claims.
* `PairAdversary`, `PairAdversary.firstAdversary`, `PairAdversary.after`,
  `PairAdversary.firstTape`: a prover of two claims of two IVC schemes on one tape, its adversary
  against the first, against the second on the last tape of a chain from the first, and the first
  chain's last tape under a tape of the second's.
* `PairGood`, `PairGood.of_valid`: what two extractions give, a property of their histories or a
  collision or break of either; valid extractions give it whenever the histories have it.
* `paired_card_le`: on the second chain's last tape, the tapes whose two claims are accepted and
  checked while the extractions give no `PairGood` outcome take at most the two chains' shares of
  failures.
-/

namespace ProtogaLattice.Protocols.IVC

open Finset

variable {T T' : Types} {P P' : Type}

namespace Chain

variable {S : Scheme T} {R : Relations T}

/-- A tape of the chain's last stage, projected onto its first stage's tape. -/
def root : {st : Stage T P} → {k : ℕ} → (ch : Chain S R st k) → ch.last.Tape → st.Tape
  | _, _, .nil _ => id
  | _, _, .cons _ _ rest => fun d => (rest.root d).1

/-- The last stage holds the first stage's claim at the tape's projection. -/
theorem claim_root {st : Stage T P} {k : ℕ} (ch : Chain S R st k) (d : ch.last.Tape) :
    ch.last.claim d = st.claim (ch.root d) := by
  induction ch with
  | nil st => rfl
  | cons st E rest ih => exact ih d

open Classical in
/-- Each set of the first stage's tapes has the same share of the last stage's tapes that project
onto it: each stage pairs every tape with every coin of its extractor. -/
theorem card_root {st : Stage T P} {k : ℕ} (ch : Chain S R st k) (p : st.Tape → Prop) :
    ((univ.filter fun d => p (ch.root d)).card : ℝ) * Fintype.card st.Tape =
      ((univ.filter p).card : ℝ) * Fintype.card ch.last.Tape := by
  induction ch with
  | nil st => rfl
  | cons st E rest ih =>
    have pos : (0 : ℝ) < Fintype.card E.Coins := by exact_mod_cast Fintype.card_pos
    have prod : (univ.filter fun d : (st.next S R E).Tape => p d.1).card =
        (univ.filter p).card * Fintype.card E.Coins := by
      change (univ.filter fun d : st.Tape × E.Coins => p d.1).card = _
      rw [← univ_product_univ, filter_product_left p, card_product, card_univ]
    have card : Fintype.card (st.next S R E).Tape = Fintype.card st.Tape * Fintype.card E.Coins :=
      Fintype.card_prod _ _
    have step := ih fun d => p d.1
    rw [prod, card] at step
    push_cast at step
    refine mul_right_cancel₀ pos.ne' ?_
    calc ((univ.filter fun d => p ((Chain.cons st E rest).root d)).card : ℝ) *
          Fintype.card st.Tape * Fintype.card E.Coins
        = ((univ.filter fun d => p (rest.root d).1).card : ℝ) *
            (Fintype.card st.Tape * Fintype.card E.Coins) := by
          rw [mul_assoc]
          rfl
      _ = _ := by rw [step, mul_right_comm]; rfl

open Classical in
/-- `card_root` for a set of the first stage's tapes. -/
theorem card_root_mem {st : Stage T P} {k : ℕ} (ch : Chain S R st k) (F : Finset st.Tape) :
    ((univ.filter fun d => ch.root d ∈ F).card : ℝ) * Fintype.card st.Tape =
      (F.card : ℝ) * Fintype.card ch.last.Tape := by
  convert ch.card_root (· ∈ F) using 3 <;> congr 1 <;> ext <;> simp

end Chain

/-- A prover of two claims, one of each IVC scheme's, on one uniform tape of a finite nonempty
type. -/
structure PairAdversary (T T' : Types) (P P' : Type) where
  Tape : Type
  [fintype : Fintype Tape]
  [nonempty : Nonempty Tape]
  first : Tape → Claim T P
  second : Tape → Claim T' P'

attribute [instance] PairAdversary.fintype PairAdversary.nonempty

namespace PairAdversary

variable (A : PairAdversary T T' P P')

/-- The adversary against the first scheme: the tape and the first claim. -/
def firstAdversary : Adversary T P := ⟨A.Tape, A.first⟩

/-- The adversary against the second scheme after a chain from the first adversary's first stage:
the chain's last tape, and the second claim at its projection. -/
def after {S : Scheme T} {R : Relations T} {ext : ℕ → T.Running → P → T.RunningWitness} {k : ℕ}
    (ch : Chain S R (A.firstAdversary.stage S ext) k) : Adversary T' P' :=
  ⟨ch.last.Tape, fun d => A.second (ch.root d)⟩

/-- A tape of the last stage of a chain from `after ch`, projected onto `ch`'s last tape. -/
def firstTape {S : Scheme T} {R : Relations T} {ext : ℕ → T.Running → P → T.RunningWitness}
    {S' : Scheme T'} {R' : Relations T'} {ext' : ℕ → T'.Running → P' → T'.RunningWitness}
    {k k' : ℕ} (ch : Chain S R (A.firstAdversary.stage S ext) k)
    (ch' : Chain S' R' ((A.after ch).stage S' ext') k') (d : ch'.last.Tape) : ch.last.Tape :=
  ch'.root d

end PairAdversary

section Good

variable (S : Scheme T) (R : Relations T) (S' : Scheme T') (R' : Relations T')

/-- What two extractions give: histories with the property `good`, or two inputs of either scheme's
hash with one output, or a break of either's assumption. -/
def PairGood (good : List T.Witness → List T'.Witness → Prop) :
    Extraction T → Extraction T' → Prop
  | .collision x y, _ => x ≠ y ∧ S.hash x = S.hash y
  | .broken b, _ => R.breaks b
  | .history _, .collision x y => x ≠ y ∧ S'.hash x = S'.hash y
  | .history _, .broken b => R'.breaks b
  | .history ws, .history ws' => good ws ws'

variable {S R S' R'}

/-- Two extractions valid for two claims give `PairGood` whenever every pair of histories valid
for them has the property. -/
theorem PairGood.of_valid {Q Q' : Type} {c : Claim T Q} {c' : Claim T' Q'}
    {good : List T.Witness → List T'.Witness → Prop}
    (histories : ∀ ws ws', (Extraction.history ws).Valid S R c →
      (Extraction.history ws').Valid S' R' c' → good ws ws')
    {e : Extraction T} {e' : Extraction T'} (he : e.Valid S R c) (he' : e'.Valid S' R' c') :
    PairGood S R S' R' good e e' := by
  cases e with
  | collision x y => exact he
  | broken b => exact he
  | history ws =>
    cases e' with
    | collision x y => exact he'
    | broken b => exact he'
    | history ws' => exact histories ws ws' he he'

end Good

section Count

variable {S : Scheme T} {R : Relations T} {S' : Scheme T'} {R' : Relations T'}
  {ext : ℕ → T.Running → P → T.RunningWitness} {ext' : ℕ → T'.Running → P' → T'.RunningWitness}

open Classical in
/-- Reverse extraction on two claims of one prover, the second's from the first chain's last
stage. On the second chain's last tape, the tapes whose two claims the acceptances `acc` and `acc'`
accept and that pass `Checks`, while the two finished extractions give no `PairGood` outcome, are
at most the first chain's share `a` of failures and the second's share `b`, whenever valid
histories of checked claims have the property `good`. -/
theorem paired_card_le (A : PairAdversary T T' P P') {k k' : ℕ}
    (ch : Chain S R (A.firstAdversary.stage S ext) k)
    (ch' : Chain S' R' ((A.after ch).stage S' ext') k')
    (acc : Claim T P → Prop) (acc' : Claim T' P' → Prop)
    (Checks : ch'.last.Tape → Claim T P → Claim T' P' → Prop)
    (good : ch'.last.Tape → List T.Witness → List T'.Witness → Prop)
    (histories : ∀ d ws ws',
      Checks d (ch.last.claim (A.firstTape ch ch' d)) (ch'.last.claim d) →
      (Extraction.history ws).Valid S R (ch.last.claim (A.firstTape ch ch' d)) →
      (Extraction.history ws').Valid S' R' (ch'.last.claim d) → good d ws ws')
    {a b : ℝ} (first : ((ch.last.failuresOf S R acc).card : ℝ) ≤ a * Fintype.card ch.last.Tape)
    (second : ((ch'.last.failuresOf S' R' acc').card : ℝ) ≤ b * Fintype.card ch'.last.Tape) :
    ((univ.filter fun d =>
        acc (ch.last.claim (A.firstTape ch ch' d)) ∧ acc' (ch'.last.claim d) ∧
        Checks d (ch.last.claim (A.firstTape ch ch' d)) (ch'.last.claim d) ∧
        ¬ ∃ e e', ch.last.pending (A.firstTape ch ch' d) = .done e ∧
          ch'.last.pending d = .done e' ∧ PairGood S R S' R' (good d) e e').card : ℝ) ≤
      (a + b) * Fintype.card ch'.last.Tape := by
  have firstShare : ((univ.filter fun d => ch'.root d ∈ ch.last.failuresOf S R acc).card : ℝ) ≤
      a * Fintype.card ch'.last.Tape := by
    have pos : (0 : ℝ) < Fintype.card ch.last.Tape := by exact_mod_cast Fintype.card_pos
    have share := ch'.card_root_mem (ch.last.failuresOf S R acc)
    have same : Fintype.card ((A.after ch).stage S' ext').Tape = Fintype.card ch.last.Tape := rfl
    rw [same] at share
    refine le_of_mul_le_mul_right ?_ pos
    calc ((univ.filter fun d => ch'.root d ∈ ch.last.failuresOf S R acc).card : ℝ) *
          Fintype.card ch.last.Tape
        = ((ch.last.failuresOf S R acc).card : ℝ) * Fintype.card ch'.last.Tape := by
          convert share using 4
          · ext
            simp only [mem_filter]
            exact Iff.rfl
          · rfl
      _ ≤ a * Fintype.card ch.last.Tape * Fintype.card ch'.last.Tape :=
          mul_le_mul_of_nonneg_right first (Nat.cast_nonneg _)
      _ = a * Fintype.card ch'.last.Tape * Fintype.card ch.last.Tape := by ring
  calc _ ≤ (((univ.filter fun d => ch'.root d ∈ ch.last.failuresOf S R acc) ∪
          ch'.last.failuresOf S' R' acc').card : ℝ) := by
        refine Nat.cast_le.mpr (card_le_card fun d hd => ?_)
        obtain ⟨-, accepted, accepted', checked, bad⟩ := mem_filter.mp hd
        by_contra outside
        rw [mem_union, not_or] at outside
        obtain ⟨notFirst, notSecond⟩ := outside
        have valid : (ch.last.pending (A.firstTape ch ch' d)).Valid S R
            (ch.last.claim (A.firstTape ch ch' d)) := by
          by_contra h
          exact notFirst (mem_filter.mpr ⟨mem_univ _, mem_filter.mpr ⟨mem_univ _, accepted, h⟩⟩)
        have valid' : (ch'.last.pending d).Valid S' R' (ch'.last.claim d) := by
          by_contra h
          exact notSecond (mem_filter.mpr ⟨mem_univ _, accepted', h⟩)
        cases hp : ch.last.pending (A.firstTape ch ch' d) with
        | fold => rw [hp] at valid; exact valid
        | done e =>
          cases hp' : ch'.last.pending d with
          | fold => rw [hp'] at valid'; exact valid'
          | done e' =>
            rw [hp] at valid
            rw [hp'] at valid'
            exact bad ⟨e, e', hp, hp', PairGood.of_valid (histories d · · checked) valid valid'⟩
    _ ≤ ((univ.filter fun d => ch'.root d ∈ ch.last.failuresOf S R acc).card : ℝ) +
          (ch'.last.failuresOf S' R' acc').card := by exact_mod_cast card_union_le _ _
    _ ≤ a * Fintype.card ch'.last.Tape + b * Fintype.card ch'.last.Tape :=
          add_le_add firstShare second
    _ = (a + b) * Fintype.card ch'.last.Tape := by ring

end Count

end ProtogaLattice.Protocols.IVC
