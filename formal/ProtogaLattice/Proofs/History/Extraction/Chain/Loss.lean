import ProtogaLattice.Proofs.History.Extraction.Chain.Soundness

/-! # First failed openings on adaptive history-extraction tapes -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryChainLoss

open Protocols.IVC CompactRecursiveChain HistoryChainSoundness AdaptiveChildStage

attribute [local instance] Circuit.fact_nonSquare_v1

open Classical in
noncomputable def mass {α : Type} [Fintype α] (event : α → Prop) : ℚ :=
  (∑ t, if event t then (1 : ℚ) else 0) / Fintype.card α

theorem mass_mono {α : Type} [Fintype α] {P Q : α → Prop} (h : ∀ t, P t → Q t) :
    mass P ≤ mass Q := by
  classical
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Finset.sum_le_sum
  intro t _
  by_cases p : P t
  · simp [p,h t p]
  · simp [p]
    positivity

theorem mass_partition {α : Type} [Fintype α] (P Q : α → Prop) :
    mass P = mass (fun t => P t ∧ Q t) + mass (fun t => P t ∧ ¬ Q t) := by
  classical
  unfold mass
  rw [← add_div, ← Finset.sum_add_distrib]
  apply congrArg (fun v : ℚ => v / Fintype.card α)
  exact Finset.sum_congr rfl fun t _ => by by_cases p : P t <;> by_cases q : Q t <;> simp [p,q]

theorem mass_parent {α β : Type} [Fintype α] [Fintype β] [Nonempty β] (P : α → Prop) :
    mass (fun t : α × β => P t.1) = mass P := by
  classical
  unfold mass
  simp only [Fintype.sum_prod_type,Fintype.card_prod,Nat.cast_mul]
  have inner (x : α) : (∑ _ : β, if P x then (1 : ℚ) else 0) =
      (Fintype.card β : ℚ) * (if P x then 1 else 0) := by by_cases p : P x <;> simp [p]
  simp_rw [inner]
  rw [← Finset.mul_sum]
  have hβ : (Fintype.card β : ℚ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  field_simp

/-- Each summand uses the parent tapes and fresh coins of its stage. A failed opening is
charged only on tapes where the root was eligible and all previous openings succeeded. -/
noncomputable def firstFailureSum {s : TapeState} {n : ℕ} (ch : Chain s n) (eligible : s.Tape → Prop) : ℚ :=
  match ch with
  | .nil _ => 0
  | .cons k _ _ answer _ _ rest =>
      mass (fun u : s.Tape × (Fin k → Bool) => eligible u.1 ∧ ¬ Opens (s.record u.1) (answer u.1 u.2)) +
      firstFailureSum rest (fun u => eligible u.1 ∧ Opens (s.record u.1) (answer u.1 u.2))

theorem mass_balance {s : TapeState} {n : ℕ} (ch : Chain s n) (eligible : s.Tape → Prop) :
    mass eligible = mass (Successful ch eligible) + firstFailureSum ch eligible := by
  induction ch with
  | nil s => rw [firstFailureSum,add_zero]; rfl
  | @cons s n k ext run answer admitted correct rest ih =>
    let success (t : s.Tape × (Fin k → Bool)) := Opens (s.record t.1) (answer t.1 t.2)
    have split := mass_partition (fun t : s.Tape × (Fin k → Bool) => eligible t.1) success
    rw [mass_parent] at split
    have tail := ih (fun u => eligible u.1 ∧ success u)
    change mass (fun t : s.Tape × (Fin k → Bool) => eligible t.1 ∧ success t) = _ at tail
    rw [tail] at split
    refine split.trans ?_
    change (_ + _) + _ = _ + (_ + _)
    exact (add_right_comm _ _ _).trans (add_assoc _ _ _)

noncomputable def origin {s : TapeState} {n : ℕ} (ch : Chain s n) : ch.finalState.Tape → s.Tape :=
  match ch with
  | .nil _ => id
  | .cons _ _ _ _ _ _ rest => fun t => (origin rest t).1

theorem mass_origin {s : TapeState} {n : ℕ} (ch : Chain s n) (eligible : s.Tape → Prop) :
    mass (fun t => eligible (origin ch t)) = mass eligible := by
  induction ch with
  | nil s => rfl
  | @cons s n k ext run answer admitted correct rest ih =>
    exact (ih (fun u => eligible u.1)).trans (mass_parent eligible)

theorem successful_origin {s : TapeState} {n : ℕ} (ch : Chain s n) (eligible : s.Tape → Prop)
    (t : ch.finalState.Tape) (hit : Successful ch eligible t) : eligible (origin ch t) := by
  induction ch with
  | nil s => exact hit
  | cons k ext run answer admitted correct rest ih =>
    exact (ih _ t hit).1

theorem failure_mass {s : TapeState} {n : ℕ} (ch : Chain s n) (eligible : s.Tape → Prop) :
    mass (fun t => eligible (origin ch t) ∧ ¬ Successful ch eligible t) =
      firstFailureSum ch eligible := by
  have split := mass_partition (fun t => eligible (origin ch t)) (Successful ch eligible)
  have eqn : (fun t => eligible (origin ch t) ∧ Successful ch eligible t) = Successful ch eligible := by
    funext t
    exact propext ⟨And.right, fun hit => ⟨successful_origin ch eligible t hit,hit⟩⟩
  rw [mass_origin,eqn,mass_balance ch eligible] at split
  linarith

def WithinOpeningLoss {s : TapeState} {n : ℕ} (ch : Chain s n) (eligible : s.Tape → Prop) (ε : ℚ) : Prop :=
  match ch with
  | .nil _ => True
  | .cons k _ _ answer _ _ rest =>
      mass (fun u : s.Tape × (Fin k → Bool) => eligible u.1 ∧ ¬ Opens (s.record u.1) (answer u.1 u.2)) ≤ ε ∧
      WithinOpeningLoss rest (fun u => eligible u.1 ∧ Opens (s.record u.1) (answer u.1 u.2)) ε

theorem firstFailureSum_le {s : TapeState} {n : ℕ} (ch : Chain s n) (eligible : s.Tape → Prop)
    (ε : ℚ) (bound : WithinOpeningLoss ch eligible ε) : firstFailureSum ch eligible ≤ n * ε := by
  induction ch with
  | nil s => simp [firstFailureSum]
  | @cons s n k ext run answer admitted correct rest ih =>
    have tail := ih _ bound.2
    rw [firstFailureSum]
    exact (add_le_add bound.1 tail).trans_eq (by push_cast; ring)

theorem successful_mono {s : TapeState} {n : ℕ} (ch : Chain s n) {P Q : s.Tape → Prop}
    (h : ∀ t, P t → Q t) (t : ch.finalState.Tape) (hit : Successful ch P t) : Successful ch Q t := by
  induction ch with
  | nil s => exact h t hit
  | cons k ext run answer admitted correct rest ih =>
    exact ih (fun u hboth => ⟨h u.1 hboth.1,hboth.2⟩) t hit

def statement (r : Record) : InitialHistoryRecord.Input := ⟨r.1,r.2.1⟩

theorem final_statement {s : TapeState} {n : ℕ} (ch : Chain s n) (t : ch.finalState.Tape) :
    statement (ch.finalState.record t) = statement (s.record (origin ch t)) := by
  induction ch with
  | nil s => rfl
  | cons k ext run answer admitted correct rest ih => exact ih t

def ValidTerminal (r : Record) : Prop :=
  ∃ result, r.2.2 = .done result ∧ Reached r.1.app (List.ofFn r.1.seed) r.2.1 (.done result) ∧
    result.Valid r.1.lane.scheme (r.1.app.relation (List.ofFn r.1.seed)) r.2.1

def accepted (n : ℕ) (x : InitialHistoryRecord.Input) : Prop :=
  x.2.steps ≤ n ∧ clearAccepts x.1.app (List.ofFn x.1.seed) x.2

theorem terminal_loss {τ : Type} [Fintype τ] [Nonempty τ] (enc : Encoding τ)
    (claim : τ → InitialHistoryRecord.Input) {n : ℕ} (ch : Chain (InitialHistoryChain.initialState enc claim) n) :
    let eligible := fun u => accepted n (claim u)
    mass (fun t => eligible (origin ch t) ∧ ¬ ValidTerminal (ch.finalState.record t)) ≤
      firstFailureSum ch eligible := by
  intro eligible
  refine le_trans ?_ (failure_mass ch eligible).le
  apply mass_mono
  rintro t ⟨eligibleRoot,absent⟩
  refine ⟨eligibleRoot, fun hit => absent (terminal ch t ?_)⟩
  exact successful_mono ch (P := eligible) (fun u h => HistoryChainSoundness.initial (claim u) h.1 h.2) t hit

def reportBytes (wire : Wire) (r : Record) : List Bool :=
  match r.2.2 with
  | .done result => terminalBytes wire (List.ofFn r.1.seed) r.1.app result
  | .fold .. => []

def decodedStatement (wire : Wire) (x : InitialHistoryRecord.Input) (raw : List Bool) : Prop :=
  ∀ d, (wire.statement (List.ofFn x.1.seed)).decode raw = some d → d = ⟨x.1.app,x.2⟩

theorem missing_report_invalid (wire : Wire) (n : ℕ) (r : Record) (raw : List Bool)
    (decoded : decodedStatement wire (statement r) raw)
    (miss : CompactKeyedHistory.missingReport wire n (List.ofFn r.1.seed) raw (reportBytes wire r)) :
    accepted n (statement r) ∧ ¬ ValidTerminal r := by
  obtain ⟨⟨a,c,read,cap,accept⟩,absent⟩ := miss
  have same := decoded _ read
  cases same
  refine ⟨⟨cap,accept⟩, ?_⟩
  rintro ⟨result,done,reach,valid⟩
  exact absent ⟨_,_,result,read,cap,accept,reach,valid,by simp [reportBytes,done]⟩

theorem wire_loss (wire : Wire) {τ : Type} [Fintype τ] [Nonempty τ] (enc : Encoding τ)
    (claim : τ → InitialHistoryRecord.Input) (raw : τ → List Bool)
    (decoded : ∀ u, decodedStatement wire (claim u) (raw u))
    {n : ℕ} (ch : Chain (InitialHistoryChain.initialState enc claim) n) :
    mass (fun t => let u := origin ch t
      CompactKeyedHistory.missingReport wire n (List.ofFn (claim u).1.seed) (raw u)
        (reportBytes wire (ch.finalState.record t))) ≤
      firstFailureSum ch (fun u => accepted n (claim u)) := by
  refine le_trans (mass_mono ?_) (terminal_loss enc claim ch)
  intro t miss
  let u := origin ch t
  let r := ch.finalState.record t
  have eqn : statement r = claim u := final_statement ch t
  have dec : decodedStatement wire (statement r) (raw u) := eqn.symm ▸ decoded u
  have sameSeed := congrArg (fun x : InitialHistoryRecord.Input => List.ofFn x.1.seed) eqn
  change CompactKeyedHistory.missingReport wire n (List.ofFn (claim u).1.seed) (raw u) (reportBytes wire r) at miss
  rw [← sameSeed] at miss
  have both := missing_report_invalid wire n r (raw u) dec miss
  exact ⟨(congrArg (accepted n) eqn).mp both.1,both.2⟩

open InitialHistoryRecord InitialHistoryChain in
theorem terminal_report_loss {τ : Type} [Fintype τ] [Nonempty τ] (enc : Encoding τ)
    (claim : τ → Input) {n : ℕ} (ch : Chain (initialState enc claim) n) (ε : ℚ) :
    let eligible := fun u => accepted n (claim u)
    (∀ t, statement (ch.finalState.record t) = claim (origin ch t)) ∧
      mass (fun t => eligible (origin ch t) ∧ ¬ ValidTerminal (ch.finalState.record t)) ≤
        firstFailureSum ch eligible ∧
      (WithinOpeningLoss ch eligible ε → firstFailureSum ch eligible ≤ n * ε) :=
  ⟨final_statement ch, terminal_loss enc claim ch, firstFailureSum_le ch _ ε⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryChainLoss
