import ProtogaLattice.Proofs.IVC.Scheme.WitnessKnowledge

/-!
# Clear v1 knowledge at depth-indexed admission bounds

HyperNova Appendix H.3, Lemma 18. Only a stage with positive remaining depth
needs to supply an admitted fold adversary.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteDepthKnowledge

open Circuit Protocols.IVC

attribute [local instance] fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)

variable {Admitted : NifsAdversary (a.lane seed).types → Prop}
  {StageAdmittedAt : ℕ → Stage (a.lane seed).types (a.lane seed).types.RunningWitness → Prop}
  {Efficient : (A : NifsAdversary (a.lane seed).types) → NifsExtractor A → Prop} {ε : ℝ}

theorem clearBoundOfAccepted (fold : Assumption1 (a.scheme seed) (a.relation seed) Admitted Efficient ε)
    (nifs : ∀ k st, StageAdmittedAt (k + 1) st → Admitted st.nifs)
    (next : ∀ k st (E : NifsExtractor st.nifs), StageAdmittedAt (k + 1) st →
      Efficient st.nifs E → StageAdmittedAt k (st.next (a.scheme seed) (a.relation seed) E))
    (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness) (n : ℕ)
    (initial : StageAdmittedAt n (A.stage (a.scheme seed) fun _ _ w => w))
    (depth : ∀ t, clearAccepts a seed (A.claim t) → (A.claim t).steps ≤ n) :
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) n,
      ch.Efficient Efficient ∧
      ((ch.last.failuresOf (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card : ℝ) ≤ n * ε * Fintype.card ch.last.Tape := by
  classical
  have sound : (a.scheme seed).CircuitSound (a.relation seed) :=
    (a.lane seed).circuitSound (v1LaneLayout a.room seed a.block a.spans) v1LaneGamma 1 Params.v1.chainMSIS
      (laneFprime_v1_sound a.room seed a.block a.spans a.fits)
  have decider := deciderSound_clear (a.scheme seed) (a.relation seed)
    (fun _ _ _ h => (a.lane seed).finalCheck_relaxes v1LaneGamma (v1LaneGamma_ge a.room seed a.block a.spans) h) A
  have accepts : clearAccepts a seed = (a.scheme seed).Accepts (a.lane seed).finalCheck :=
    funext fun c => propext ((a.lane seed).verifyAccepts c.steps c.z0 c.zn c.proof)
  rw [accepts]
  have start : (((A.stage (a.scheme seed) fun _ _ w => w).bad (a.scheme seed) (a.relation seed) ((a.scheme seed).Accepts (a.lane seed).finalCheck) n).card : ℝ) ≤
      0 * Fintype.card (A.stage (a.scheme seed) fun _ _ w => w).Tape := by
    refine le_trans (Nat.cast_le.mpr (Finset.card_le_card fun t ht => ?_)) decider
    obtain ⟨_, accepted, bad⟩ := Finset.mem_filter.mp ht
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, accepted, fun w => bad (Pending.good_start w (depth t (accepts ▸ accepted)))⟩
  obtain ⟨ch, efficient, bound⟩ := chain_exists_at fold sound nifs next n (A.stage (a.scheme seed) fun _ _ w => w) 0 initial start
  exact ⟨ch, efficient, by simpa only [zero_add] using bound⟩

theorem clearWitnessBoundOfAccepted (fold : Assumption1 (a.scheme seed) (a.relation seed) Admitted Efficient ε)
    (nifs : ∀ k st, StageAdmittedAt (k + 1) st → Admitted st.nifs)
    (next : ∀ k st (E : NifsExtractor st.nifs), StageAdmittedAt (k + 1) st →
      Efficient st.nifs E → StageAdmittedAt k (st.next (a.scheme seed) (a.relation seed) E))
    (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness) (n : ℕ)
    (initial : StageAdmittedAt n (A.stage (a.scheme seed) fun _ _ w => w))
    (depth : ∀ t, clearAccepts a seed (A.claim t) → (A.claim t).steps ≤ n) :
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) n,
      ch.Efficient Efficient ∧
      ((ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card : ℝ) ≤
        n * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card := by
  obtain ⟨ch, efficient, bound⟩ := clearBoundOfAccepted a seed fold nifs next A n initial depth
  refine ⟨ch, efficient, ?_⟩
  let adv : ℝ := (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card / (Fintype.card ch.last.Tape : ℝ)
  have size : (Fintype.card ch.last.Tape : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have paid : adv * Fintype.card ch.last.Tape = (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card :=
    div_mul_cancel₀ _ size
  have h := witnesses_only (a.scheme seed) (a.relation seed) _ ch.last (err := n * ε) (adv := adv) bound paid.ge
  rwa [add_mul, paid] at h

theorem clearBound (fold : Assumption1 (a.scheme seed) (a.relation seed) Admitted Efficient ε)
    (nifs : ∀ k st, StageAdmittedAt (k + 1) st → Admitted st.nifs)
    (next : ∀ k st (E : NifsExtractor st.nifs), StageAdmittedAt (k + 1) st →
      Efficient st.nifs E → StageAdmittedAt k (st.next (a.scheme seed) (a.relation seed) E))
    (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness) (n : ℕ)
    (initial : StageAdmittedAt n (A.stage (a.scheme seed) fun _ _ w => w))
    (depth : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) n,
      ch.Efficient Efficient ∧
      ((ch.last.failuresOf (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card : ℝ) ≤ n * ε * Fintype.card ch.last.Tape :=
  clearBoundOfAccepted a seed fold nifs next A n initial (fun t _ => depth t)

theorem clearWitnessBound (fold : Assumption1 (a.scheme seed) (a.relation seed) Admitted Efficient ε)
    (nifs : ∀ k st, StageAdmittedAt (k + 1) st → Admitted st.nifs)
    (next : ∀ k st (E : NifsExtractor st.nifs), StageAdmittedAt (k + 1) st →
      Efficient st.nifs E → StageAdmittedAt k (st.next (a.scheme seed) (a.relation seed) E))
    (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness) (n : ℕ)
    (initial : StageAdmittedAt n (A.stage (a.scheme seed) fun _ _ w => w))
    (depth : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) n,
      ch.Efficient Efficient ∧
      ((ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card : ℝ) ≤
        n * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card :=
  clearWitnessBoundOfAccepted a seed fold nifs next A n initial (fun t _ => depth t)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FiniteDepthKnowledge
