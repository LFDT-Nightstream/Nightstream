import ProtogaLattice.Proofs.History.Extraction.FiniteDepthKnowledge
import ProtogaLattice.Proofs.History.Extraction.Physical.RecursiveStage
import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupKernel
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput

/-!
# Reverse extraction with physical stage tapes (HyperNova Lemma 18)

Each fold extractor is chosen for the admitted adversary produced at that stage.
The next stage uses the parent's existing tape encoding and the selected
extractor machine's private bits.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalRecursiveKnowledge

open Protocols.IVC PhysicalRecursiveStage

variable {T : Types} (S : Scheme T) (R : Relations T) (wire : StageWire T)

/-- Fold knowledge at each generated adversary profile and tape codec. The
extractor has its own profile and uses the same encoded prover tape. -/
def FoldKnowledge (ε : ℝ) : Prop :=
  ∀ (st : Stage T T.RunningWitness) (tape : Encoding st.Tape) (p : MachineProfile),
    FoldAt p wire st tape →
      ∃ (ext : MachineProfile) (k : ℕ) (M : Machine ext wire st tape k),
        ((M.extractor.failures S R).card : ℝ) ≤
          ε * Fintype.card (st.nifs.Tape × M.extractor.Coins)

open Classical in
theorem constant_break (b : T.Break) (valid : R.breaks b)
    (st : Stage T T.RunningWitness) (tape : Encoding st.Tape) :
    ∃ M : Machine (ConstantOutput.profile (wire.opening.encode (.inr b)).length) wire st tape 0,
      M.answer = (fun _ _ => .inr b) ∧ M.extractor.failures S R = ∅ := by
  let bytes := wire.opening.encode (.inr b)
  let M : Machine (ConstantOutput.profile bytes.length) wire st tape 0 :=
    { run := fun _ _ => bytes
      admitted := ConstantOutput.admitted bytes
      answer := fun _ _ => .inr b
      computes := fun _ _ => rfl }
  have empty : M.extractor.failures S R = ∅ := by
    apply Finset.filter_false_of_mem
    rintro _ _ ⟨_, _, _, miss⟩
    exact miss valid
  exact ⟨M, rfl, empty⟩

theorem fixed_setup_evidence (a : Application) (seed : List UInt8) (wire : StageWire (a.lane seed).types) :
    FoldKnowledge (a.scheme seed) (a.relation seed) wire 0 := by
  obtain ⟨b, valid⟩ := FixedSetupKernel.exists_break a seed
  intro st tape p _
  obtain ⟨M, _, empty⟩ := constant_break (a.scheme seed) (a.relation seed) wire b valid st tape
  exact ⟨_, 0, M, by simp [empty]⟩

/-- Each stage uses its predecessor's actual tape codec. Every edge retains the
admission certificate of its parent and the machine chosen for that edge. -/
inductive Realized (advance : MachineProfile → MachineProfile → MachineProfile) :
    {st : Stage T T.RunningWitness} → {n : ℕ} → Chain S R st n →
      (p : MachineProfile) → Encoding st.Tape → Prop
  | nil {st p tape} (ready : StageAt p wire st tape) :
      Realized advance (.nil st) p tape
  | cons {st p tape ext k n} (M : Machine ext wire st tape k)
      {rest : Chain S R (st.next S R M.extractor) n} (ready : StageAt p wire st tape)
      (tail : Realized advance rest (advance p ext) (childTape tape k)) :
      Realized advance (.cons st M.extractor rest) p tape

variable {S R wire} {acc : Claim T T.RunningWitness → Prop}
variable {project : MachineProfile → MachineProfile} {advance : MachineProfile → MachineProfile → MachineProfile}
variable {ε : ℝ}

theorem chain (fold : FoldKnowledge S R wire ε) (sound : S.CircuitSound R)
    (closure : Closure S R wire project advance) :
    ∀ (n : ℕ) (st : Stage T T.RunningWitness) (p : MachineProfile) (tape : Encoding st.Tape) (x : ℝ),
      StageAt p wire st tape → ((st.bad S R acc n).card : ℝ) ≤ x * Fintype.card st.Tape →
      ∃ ch : Chain S R st n, Realized S R wire advance ch p tape ∧
        ((ch.last.failuresOf S R acc).card : ℝ) ≤ (x + n*ε) * Fintype.card ch.last.Tape
  | 0, st, p, tape, x, ready, bound => by
    refine ⟨.nil st,.nil ready,?_⟩
    simp only [Chain.last,Nat.cast_zero,zero_mul,add_zero]
    exact (Nat.cast_le.mpr (Finset.card_le_card (Stage.failures_subset_bad S R acc st))).trans bound
  | n+1, st, p, tape, x, ready, bound => by
    obtain ⟨ext,k,M,error⟩ := fold st tape (project p) (closure.nifs st tape p ready)
    let E := M.extractor
    have childBound : (((st.next S R E).bad S R acc n).card : ℝ) ≤
        (x+ε) * Fintype.card (st.next S R E).Tape := by
      change _ ≤ (x+ε) * Fintype.card (st.Tape × E.Coins)
      change ((E.failures S R).card : ℝ) ≤ ε * Fintype.card (st.Tape × E.Coins) at error
      rw [Fintype.card_prod] at error ⊢
      have count : (((st.next S R E).bad S R acc n).card : ℝ) ≤
          ((st.bad S R acc (n+1)).card : ℝ) * Fintype.card E.Coins + (E.failures S R).card := by
        exact_mod_cast Stage.card_bad_next acc sound st E n
      have scaled := mul_le_mul_of_nonneg_right bound (Nat.cast_nonneg (Fintype.card E.Coins))
      push_cast at error ⊢
      linarith
    obtain ⟨tail,realized,final⟩ := chain fold sound closure n (st.next S R E)
      (advance p ext) (childTape tape k) (x+ε) (closure.next st tape p ext k M ready) childBound
    refine ⟨.cons st E tail,.cons M ready realized,?_⟩
    have eqn : x+ε+n*ε = x+((n+1 : ℕ) : ℝ)*ε := by push_cast; ring
    rwa [←eqn]

section Clear

open Circuit
attribute [local instance] fact_nonSquare_v1

variable (a : Application) (seed : List UInt8) (wire : StageWire (a.lane seed).types)

theorem clearHistory (fold : FoldKnowledge (a.scheme seed) (a.relation seed) wire ε)
    (closure : Closure (a.scheme seed) (a.relation seed) wire project advance)
    (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness)
    (p : MachineProfile) (tape : Encoding A.Tape) (n : ℕ)
    (initial : StageAt p wire (A.stage (a.scheme seed) fun _ _ w => w) tape)
    (depth : ∀ t, clearAccepts a seed (A.claim t) → (A.claim t).steps ≤ n) :
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) n,
      Realized (a.scheme seed) (a.relation seed) wire advance ch p tape ∧
      ((ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card : ℝ) ≤
        n * ε * Fintype.card ch.last.Tape +
          (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card := by
  classical
  have sound : (a.scheme seed).CircuitSound (a.relation seed) :=
    (a.lane seed).circuitSound (v1LaneLayout a.room seed a.block a.spans) v1LaneGamma 1 Params.v1.chainMSIS
      (laneFprime_v1_sound a.room seed a.block a.spans a.fits)
  have decider := deciderSound_clear (a.scheme seed) (a.relation seed)
    (fun _ _ _ h => (a.lane seed).finalCheck_relaxes v1LaneGamma (v1LaneGamma_ge a.room seed a.block a.spans) h) A
  have accepts : clearAccepts a seed = (a.scheme seed).Accepts (a.lane seed).finalCheck :=
    funext fun c => propext ((a.lane seed).verifyAccepts c.steps c.z0 c.zn c.proof)
  let st := A.stage (a.scheme seed) fun _ _ w => w
  have start : ((st.bad (a.scheme seed) (a.relation seed) (clearAccepts a seed) n).card : ℝ) ≤
      0 * Fintype.card st.Tape := by
    rw [accepts]
    refine le_trans (Nat.cast_le.mpr (Finset.card_le_card fun t ht => ?_)) decider
    obtain ⟨_,accepted,bad⟩ := Finset.mem_filter.mp ht
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,accepted,
      fun w => bad (Pending.good_start w (depth t (accepts ▸ accepted)))⟩
  obtain ⟨ch,realized,bound⟩ := chain fold sound closure n st p tape 0 initial start
  refine ⟨ch,realized,?_⟩
  let rate : ℝ := (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card /
    (Fintype.card ch.last.Tape : ℝ)
  have nonempty : (Fintype.card ch.last.Tape : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have paid : rate * Fintype.card ch.last.Tape =
      (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card :=
    div_mul_cancel₀ _ nonempty
  have result := witnesses_only (a.scheme seed) (a.relation seed) _ ch.last (err := n*ε) (adv := rate)
    (by simpa only [zero_add] using bound) paid.ge
  rwa [add_mul,paid] at result

end Clear

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalRecursiveKnowledge
