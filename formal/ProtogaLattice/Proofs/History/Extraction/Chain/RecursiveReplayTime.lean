import ProtogaLattice.Proofs.History.Extraction.Chain.DecodedHistoryLoss
import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-! # Transitions of the extractor calls along a reverse fold chain

HyperNova Lemma 18. Each call uses the indexed parent tape and the physical extractor
coins of that edge. Preparing the input tapes and moving the answers are separate costs.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.RecursiveReplayTime

open Protocols.IVC StagePhysicalCoins

variable {T : Types} {S : Scheme T} {R : Relations T}
variable (p : MachineProfile) (base : StageWire T)

inductive Charges : {st : Stage T T.RunningWitness} → {n : ℕ} → (ch : Chain S R st n) →
    (st.Tape → ℕ) → (ch.last.Tape → ℕ) → Prop
  | nil (st : Stage T T.RunningWitness) (spent : st.Tape → ℕ) : Charges (st := st) (.nil st) spent spent
  | cons {st : Stage T T.RunningWitness} {k n : ℕ} {M : Machine p (StageIndexedTape.wire base) st.nifs k}
      (cert : ExpectedTime p.time (fun _ => k) M.run) (control : controlSize cert.machine.tm ≤ p.control)
      {rest : Chain S R (st.next S R M.extractor) n} {spent : st.Tape → ℕ} {total : rest.last.Tape → ℕ}
      (tail : Charges (st := st.next S R M.extractor) rest (fun (t : st.Tape × M.extractor.Coins) => spent t.1 + cert.steps ((StageIndexedTape.codec st.Tape).encode t.1) t.2) total) :
      Charges (st := st) (.cons st M.extractor rest) spent total

theorem accumulate {st : Stage T T.RunningWitness} {n : ℕ} (ch : Chain S R st n)
    (eff : ch.Efficient (Efficient p (StageIndexedTape.wire base))) (width : ℕ)
    (root : Fintype.card st.Tape ≤ 2^width) (spent : st.Tape → ℕ) (prior : ℕ)
    (paid : ∑ t, spent t ≤ prior * Fintype.card st.Tape) :
    ∃ total, Charges p base ch spent total ∧
      ∑ t, total t ≤ (prior + n * p.time.eval (width + n * p.tape.eval 0)) * Fintype.card ch.last.Tape := by
  induction ch generalizing width prior with
  | nil st =>
    refine ⟨spent,.nil ..,?_⟩
    rw [Nat.zero_mul,Nat.add_zero]
    exact paid
  | @cons st E n rest ih =>
    obtain ⟨k,M,rfl⟩ := eff.1
    obtain ⟨cert,control⟩ := M.admitted.2
    let cap := p.time.eval (width + (n+1) * p.tape.eval 0)
    let next (t : st.Tape × M.extractor.Coins) := spent t.1 + cert.steps ((StageIndexedTape.codec st.Tape).encode t.1) t.2
    have each (t : st.Tape) :
        ∑ r, cert.steps ((StageIndexedTape.codec st.Tape).encode t) r ≤ cap * Fintype.card M.extractor.Coins := by
      have h := cert.expected ((StageIndexedTape.codec st.Tape).encode t)
      have len := Nat.clog_le_of_le_pow root (b := 2)
      have le : ((StageIndexedTape.codec st.Tape).encode t).length ≤ width + (n+1)*p.tape.eval 0 :=
        (StageIndexedTape.length_eq _ _).trans_le (len.trans (Nat.le_add_right ..))
      change _ ≤ cap * Fintype.card (Fin k → Bool)
      rw [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin]
      exact h.trans (Nat.mul_le_mul_right _ (BytePipeline.monotone_eval _ le))
    have scaled : ∑ t, next t ≤ (prior+cap) * Fintype.card (st.Tape × M.extractor.Coins) := by
      change (∑ t : st.Tape × M.extractor.Coins, (spent t.1 + cert.steps ((StageIndexedTape.codec st.Tape).encode t.1) t.2)) ≤ _
      rw [Finset.sum_add_distrib,Fintype.sum_prod_type,Fintype.sum_prod_type,Fintype.card_prod]
      simp only [Finset.sum_const,Finset.card_univ,nsmul_eq_mul,Nat.cast_id,← Finset.mul_sum]
      have all := Finset.sum_le_sum (s := Finset.univ) (fun t _ => each t)
      simp only [Finset.sum_const,Finset.card_univ,nsmul_eq_mul,Nat.cast_id] at all
      apply (add_le_add (Nat.mul_le_mul_left (Fintype.card M.extractor.Coins) paid) all).trans_eq
      ring
    have child : Fintype.card (st.next S R M.extractor).Tape ≤ 2^(width+p.tape.eval 0) := by
      change Fintype.card (st.Tape × (Fin k → Bool)) ≤ _
      rw [Fintype.card_prod,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,pow_add]
      exact Nat.mul_le_mul root (Nat.pow_le_pow_right (by decide) (M.admitted.1 0))
    obtain ⟨total,tail,bound⟩ := ih eff.2 _ child next (prior+cap) scaled
    refine ⟨total,.cons cert control tail,?_⟩
    have widthEq : width + p.tape.eval 0 + n * p.tape.eval 0 = width + (n+1)*p.tape.eval 0 := by ring
    rw [widthEq] at bound
    have costEq : prior + cap + n * cap = prior + (n+1) * cap := by ring
    exact (show _ ≤ (prior + (n+1)*cap) * Fintype.card rest.last.Tape by rwa [←costEq])

open DecodedStageClosure AdaptiveScopedClosure in
theorem selected_time (wire : Wire) (depth : ℕ) {bits : ℕ → ℕ} (A : Run bits) (z : OutputSupport.Seed)
    (a : Application) (attack extract : MachineProfile) (sw : Wires) (ε : ℚ)
    (fold : Knowledge wire attack (min depth 64) sw extract ε)
    (ok : attack.Admits bits A) (active : (tapes wire depth A z a).Nonempty) :
    let ch := DecodedHistoryLoss.selected wire depth A z a attack extract sw ε fold ok active
    let rounds := min depth 64
    ∃ total, Charges extract (sw z a) ch (fun _ => 0) total ∧
      ∑ t, total t ≤ rounds * extract.time.eval (attack.tape.eval 256 + rounds * extract.tape.eval 0) *
        Fintype.card ch.last.Tape := by
  let ch := DecodedHistoryLoss.selected wire depth A z a attack extract sw ε fold ok active
  have root := (Fintype.card_le_of_injective
    (Subtype.val : ↥(tapes wire depth A z a) → Tape bits z) Subtype.val_injective).trans
      (actual_tapes attack ok z)
  have eff := DecodedHistoryLoss.selected_physical wire depth A z a attack extract sw ε fold ok active
  simpa only [Nat.zero_add] using accumulate extract (sw z a) ch eff (attack.tape.eval 256) root
    (fun _ => 0) 0 (by simp)

open Classical in
def late {τ : Type} [Fintype τ] (total : τ → ℕ) (limit : ℕ) : Finset τ :=
  Finset.univ.filter fun t => limit < total t

theorem late_count {τ : Type} [Fintype τ] (total : τ → ℕ) (limit : ℕ) :
    (late total limit).card * (limit+1) ≤ ∑ t, total t := by
  classical
  calc
    _ = ∑ _ ∈ late total limit, (limit+1) := by simp
    _ ≤ ∑ t ∈ late total limit, total t := Finset.sum_le_sum fun _ h => (Finset.mem_filter.mp h).2
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun _ _ _ => Nat.zero_le _)

attribute [local instance] Classical.decEq

open DecodedStageClosure AdaptiveScopedClosure in
theorem selected_deadline (wire : Wire) (depth : ℕ) {bits : ℕ → ℕ} (A : Run bits) (z : OutputSupport.Seed)
    (a : Application) (attack extract : MachineProfile) (sw : Wires) (ε : ℚ)
    (fold : Knowledge wire attack (min depth 64) sw extract ε)
    (ok : attack.Admits bits A) (active : (tapes wire depth A z a).Nonempty) (limit : ℕ) :
    let ch := DecodedHistoryLoss.selected wire depth A z a attack extract sw ε fold ok active
    let rounds := min depth 64
    let cost := rounds * extract.time.eval (attack.tape.eval 256 + rounds * extract.tape.eval 0)
    let missing := ch.last.missingWitness (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) (clearAccepts a (List.ofFn z))
    let breaks := ch.last.validBreaks (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
    ∃ total, Charges extract (sw z a) ch (fun _ => 0) total ∧
      ((missing ∪ late total limit).card : ℝ) ≤
        (rounds * (ε : ℝ) + cost / ((limit : ℝ)+1)) * Fintype.card ch.last.Tape + breaks.card := by
  classical
  dsimp only
  let ch := DecodedHistoryLoss.selected wire depth A z a attack extract sw ε fold ok active
  obtain ⟨total,charges,mean⟩ := selected_time wire depth A z a attack extract sw ε fold ok active
  refine ⟨total,charges,?_⟩
  let cost := min depth 64 * extract.time.eval (attack.tape.eval 256 + min depth 64 * extract.tape.eval 0)
  have bound : (late total limit).card * (limit+1) ≤ cost * Fintype.card ch.last.Tape :=
    (late_count total limit).trans mean
  have prob : ((late total limit).card : ℝ) ≤ (cost : ℝ) * Fintype.card ch.last.Tape / (limit+1 : ℝ) := by
    apply (le_div_iff₀ (by positivity)).mpr
    exact_mod_cast bound
  have miss := (StagePhysicalCoins.fiber wire depth A z a attack extract sw (ε : ℝ) fold ok active).choose_spec.2
  change ((ch.last.missingWitness _ _ _).card : ℝ) ≤ _ at miss
  apply ((Nat.cast_le (α := ℝ)).mpr (Finset.card_union_le ..)).trans
  rw [Nat.cast_add]
  apply (add_le_add miss prob).trans_eq
  let count : ℝ := Fintype.card ch.last.Tape
  let br : ℝ := (ch.last.validBreaks (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))).card
  change ((min depth 64 : ℕ) : ℝ) * ε * count + br + (cost : ℝ) * count / (limit+1) =
    (((min depth 64 : ℕ) : ℝ) * ε + (cost : ℝ) / (limit+1)) * count + br
  ring

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.RecursiveReplayTime
