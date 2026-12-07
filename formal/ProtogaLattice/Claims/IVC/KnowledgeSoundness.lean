import ProtogaLattice.Proofs.IVC.Scheme.Lemma17

/-! # Reverse extraction for the single-function IVC -/

namespace ProtogaLattice.Claims.IVC

open ProtogaLattice.Protocols.IVC

variable {T : Types} {P : Type} (S : Scheme T) (R : Relations T)
  {Admitted : NifsAdversary T → Prop} {StageAdmitted : Stage T P → Prop}
  {Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop} {ε δ : ℝ}

/-- DR-018. For an admitted adversary of depth at most n, at most an nε + δ share of the final
stage’s tapes and coins carry an accepted claim without a valid extraction. Extraction gives
witnesses of a valid run, a state-hash collision, or a break satisfying R.breaks. -/
theorem knowledge_sound {decide : ℕ → T.Running → P → Prop}
    {ext : ℕ → T.Running → P → T.RunningWitness}
    (fold : Assumption1 S R Admitted Efficient ε) (circuit : S.CircuitSound R)
    (closed : Closed S R Admitted StageAdmitted Efficient) (A : Adversary T P) (n : ℕ)
    (decider : DeciderSound S R decide ext A δ) (admitted : StageAdmitted (A.stage S ext))
    (depth : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain S R (A.stage S ext) n, ch.Efficient Efficient ∧
      ((ch.last.failures S R decide).card : ℝ) ≤ (n * ε + δ) * Fintype.card ch.last.Tape :=
  S.knowledgeSound R fold circuit closed A n decider admitted depth

/-- Construction 2's split final check has n extraction stages for claims of at most n + 1
steps. Given a decider extractor for the running and fresh instances with error δ, the failure
share after those stages is at most nε + δ. -/
theorem split_knowledge_sound {decide : ℕ → T.Running → T.Fresh → P → Prop}
    {ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness}
    (fold : Assumption1 S R Admitted Efficient ε) (circuit : S.CircuitSound R)
    (closed : Closed S R Admitted StageAdmitted Efficient) (A : Adversary T P) (n : ℕ)
    (decider : DeciderSoundSplit S R decide ext A δ)
    (admitted : StageAdmitted (A.stageSplit S R ext)) (depth : ∀ t, (A.claim t).steps ≤ n + 1) :
    ∃ ch : Chain S R (A.stageSplit S R ext) n, ch.Efficient Efficient ∧
      ((ch.last.failuresOf S R (S.AcceptsSplit decide)).card : ℝ) ≤
        (n * ε + δ) * Fintype.card ch.last.Tape :=
  S.knowledgeSoundSplit R fold circuit closed A n decider admitted depth

end ProtogaLattice.Claims.IVC
