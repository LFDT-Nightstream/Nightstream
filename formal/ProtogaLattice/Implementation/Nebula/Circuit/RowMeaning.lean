import ProtogaLattice.Implementation.Nebula.Circuit.PaddingZero
import ProtogaLattice.Implementation.Nebula.Circuit.FactorWords

/-!
# What the polynomial rows of a memory step mean

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/RowMeaning.lean`
(Apache-2.0; see `NOTICE`). The statements are SuperNeo's, except as follows. The start,
product and close rows hold for each copy `c` of DR-033's three copies over `F`
(`∀ c : Fin 3`), a product row is one product of two linear forms (`productRow_iff`), a selection
is one row (`selectRow_iff`), and each lemma's conjunction is nested to the right, as
`hold_joinChecks` reads a row list's groups; the proofs follow that order.

Owns the meaning of a step's row groups: on a word vector, the start, product, selection and slot
rows hold exactly when the decoded witness's field equations do (`startRow_iff`, `productRow_iff`,
`selectRow_iff`, `slotRows_iff`), and the application's rows hold exactly when its own rows hold on
its words (`appRows_iff`). It does not own the hash rows or the circuit. -/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

namespace Rows

variable (p : Geometry) (a : AppShape) (v : ℕ → F)

local notation "W" => StepWitness.ofWords p a v

open _root_.ProtogaLattice.Exec.Memory.Sym (word cIn cOut eta isOpen openInverse isWrite isRam
  addrBit vrBit vwBit rtBit diffBit addr vr vw rt diff opLane scanValue scanStamp scanLane tsWord
  cnt cntBefore wt globalIndex startWord gatedWt opsProductAfter)

omit p a in
theorem hold_two (a b : Expr) :
    ConstraintsHold v [a, b] ↔ a.eval v = 0 ∧ b.eval v = 0 := by
  simp [ConstraintsHold]

omit p a in
theorem joinChecks_eq (checks : Checks) : joinChecks checks = checks.flatMap Prod.snd := by
  have from_rows : ∀ rows : List Expr,
      checks.foldl (fun rows check => rows ++ check.2) rows = rows ++ checks.flatMap Prod.snd := by
    induction checks with
    | nil => simp
    | cons check rest ih => intro rows; simp [ih, List.append_assoc]
  rw [joinChecks, from_rows, List.nil_append]

omit p a in
/-- A row list holds exactly when each of its groups holds. -/
theorem hold_joinChecks (checks : Checks) :
    ConstraintsHold v (joinChecks checks) ↔ ∀ check ∈ checks, ConstraintsHold v check.2 := by
  rw [joinChecks_eq, hold_flatMap]

omit p a in
theorem hold_copies {β : Type} (f : Fin 3 → List (String × β)) (P : β → Prop) :
    (∀ check ∈ (List.finRange 3).flatMap f, P check.2) ↔ ∀ c : Fin 3, ∀ check ∈ f c, P check.2 := by
  simp only [List.mem_flatMap, List.mem_finRange, true_and, forall_exists_index]
  exact ⟨fun h c x m => h x c m, fun h x c m => h c x m⟩

/-! ### Fingerprint steps and selections -/

/-- A product row holds exactly when the next product is the product times the copy's
fingerprint. -/
theorem productRow_iff (c : Fin 3) (prod next t g x : Expr) :
    ConstraintsHold v [productRow p c prod next t g x] ↔
      next.eval v = prod.eval v * fingerprintF p ((W).eta c) (t.eval v) (g.eval v) (x.eval v) := by
  rw [hold_single, productRow, eval_sub_eq_zero, Expr.eval_hmul, eval_fingerprintE,
    Sym.eval_eta p a v c]

omit p a in
/-- A selection row holds exactly when `w = s · a + (1 − s) · b`. -/
theorem selectRow_iff (s w x y : Expr) :
    (selectRow s w x y).eval v = 0 ↔ w.eval v = s.eval v * x.eval v + (1 - s.eval v) * y.eval v := by
  simp only [selectRow, Expr.eval_sub, Expr.eval_hmul]
  constructor <;> intro h <;> linear_combination h

/-- The row of copy `c` of start product `s` holds exactly when its word is the product at the
start of the step (`StepWitness.startProduct`). -/
theorem startRow_iff (s : Fin 4) (c : Fin 3) :
    (startWord p s c - ((1 - isOpen) * cIn (6 + 3 * s.val + c.val) + isOpen)).eval v = 0 ↔
      v (Words.start p s c) = (W).startProduct (6 + 3 * s.val + c.val) := by
  have isOpenEval : isOpen.eval v = (W).isOpen := rfl
  have wordEval : (startWord p s c).eval v = v (Words.start p s c) := rfl
  rw [eval_sub_eq_zero]
  simp only [Expr.eval_hmul, Expr.eval_hadd, Expr.eval_sub, Sym.eval_cIn p a v, Expr.eval_one,
    isOpenEval, wordEval, StepWitness.startProduct]
  constructor <;> intro h <;> linear_combination h

/-! ### Bits -/

/-! ### Arm and open -/

/-! ### Operation rows -/

theorem slotRows_iff (j : Fin p.bOps)
    (allBits : ∀ x ∈ ((W).ops j).lane, IsBit x) : ConstraintsHold v (slotRows p j) ↔
    (v (Words.cnt p j) = (cntBefore p j).eval v + (1 - (W).pad j) ∧
      (1 - (W).isWrite j) * ((W).vw j - (W).vr j) = 0 ∧
      (1 - (W).pad j) * ((W).cIn 2 + v (Words.cnt p j) - (W).rt j - 1 - (W).diff j) = 0 ∧
      (W).isWrite j * (1 - (W).isRam j) = 0 ∧
      ((∀ k : Fin p.addrWidth, p.r ≤ k.val → (1 - (W).isRam j) * ((W).ops j).addr k = 0) ∧
        (∀ k : Fin p.addrWidth, p.μ ≤ k.val → (W).isRam j * ((W).ops j).addr k = 0)) ∧
      (∀ x ∈ (((W).ops j).lane).tail, (W).pad j * x = 0) ∧
      v (Words.gatedWt p j) = (1 - (W).pad j) * ((W).cIn 2 + v (Words.cnt p j))) ∧
    ∀ c : Fin 3,
      (opsProductAfter p 0 c (j.val + 1)).eval v = (opsProductAfter p 0 c j.val).eval v *
          fingerprintF p ((W).eta c) ((W).rt j) ((W).globalIndex j) ((W).vr j) ∧
        (opsProductAfter p 1 c (j.val + 1)).eval v = (opsProductAfter p 1 c j.val).eval v *
          fingerprintF p ((W).eta c) (v (Words.gatedWt p j)) ((W).globalIndex j) ((W).vw j) := by
  simp only [slotRows, slotChecks, hold_joinChecks, List.forall_mem_append, hold_copies,
    List.forall_mem_cons, List.not_mem_nil, false_imp_iff, implies_true, and_true]
  rw [hold_single, hold_single, hold_single, hold_single, hold_single]
  refine and_congr (and_congr ?_ (and_congr ?_ (and_congr ?_ (and_congr ?_ (and_congr ?_
    (and_congr ?_ ?_)))))) (forall_congr' fun c => and_congr ?_ ?_)
  · rw [eval_sub_eq_zero]
    simp only [Expr.eval_hadd, Expr.eval_sub, Expr.eval_one]
    rfl
  · simp only [Expr.eval_hmul, Expr.eval_sub, Expr.eval_one, Sym.eval_vw p a v, Sym.eval_vr p a v]
    rfl
  · simp only [Expr.eval_hmul, Expr.eval_sub, Expr.eval_one, Sym.eval_wt p a v,
      Sym.eval_rt p a v, Sym.eval_diff p a v]
    rfl
  · simp only [Expr.eval_hmul, Expr.eval_sub, Expr.eval_one]
    rfl
  · rw [hold_append]
    refine and_congr ?_ ?_
    · rw [hold_map]
      simp only [List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq]
      refine forall_congr' fun k => imp_congr_right fun _ => ?_
      simp only [Expr.eval_hmul, Expr.eval_sub, Expr.eval_one]
      rfl
    · rw [hold_map]
      simp only [List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq]
      refine forall_congr' fun k => imp_congr_right fun _ => ?_
      simp only [Expr.eval_hmul]
      rfl
  · have tailBits : ∀ x ∈ (opLane p j).tail, IsBit (x.eval v) := by
      intro x member
      apply allBits (x.eval v)
      rw [← Sym.eval_opLane p a v j]
      exact List.mem_map.mpr ⟨x, List.mem_of_mem_tail member, rfl⟩
    rw [PaddingZero.paddingRows_hold_iff v _ _ tailBits, hold_map,
      ← Sym.eval_opLane p a v j, ← List.map_tail, List.forall_mem_map]
    rfl
  · rw [stampRow, eval_sub_eq_zero]
    simp only [Expr.eval_hmul, Expr.eval_sub, Expr.eval_one, Sym.eval_wt p a v]
    rfl
  · rw [productRow_iff p a v c]
    simp only [Sym.eval_rt p a v, Sym.eval_globalIndex p a v, Sym.eval_vr p a v]
  · rw [productRow_iff p a v c]
    simp only [Sym.eval_globalIndex p a v, Sym.eval_vw p a v]
    rfl

/-! ### Scan rows -/

/-! ### Boundary and close -/

/-! ### Counters and products -/

/-- The O2 chain holds exactly for the honest counters `cnt_j = Σ_{i ≤ j} (1 − pad_i)`. -/
theorem cnt_chain_iff :
    (∀ j : Fin p.bOps, v (Words.cnt p j) = (cntBefore p j).eval v + (1 - (W).pad j)) ↔
      ∀ j : Fin p.bOps, v (Words.cnt p j) = (W).cntBefore (j.val + 1) := by
  have before : ∀ (j : Fin p.bOps), (∀ i : Fin p.bOps, i.val < j.val →
      v (Words.cnt p i) = (W).cntBefore (i.val + 1)) →
        (cntBefore p j).eval v = (W).cntBefore j.val := by
    intro j earlier
    rw [Sym.eval_cntBefore]
    split
    · next zero => simp [zero, StepWitness.cntBefore]
    · next positive =>
      rw [earlier ⟨j.val - 1, by omega⟩ (show j.val - 1 < j.val by omega)]
      congr 1
      show j.val - 1 + 1 = j.val
      omega
  constructor
  · intro chain
    have upTo : ∀ n (j : Fin p.bOps), j.val = n →
        v (Words.cnt p j) = (W).cntBefore (j.val + 1) := by
      intro n
      induction n using Nat.strong_induction_on with
      | _ n ih =>
        intro j same
        rw [chain j, StepWitness.cntBefore_succ, before j fun i lt => ih i.val (by omega) i rfl]
    exact fun j => upTo j.val j rfl
  · intro honest j
    rw [honest j, StepWitness.cntBefore_succ, before j fun i _ => honest i]

/-- With honest counters, `cnt` before slot `k` is the witness's count. -/
theorem cntBefore_eval
    (honest : ∀ j : Fin p.bOps, v (Words.cnt p j) = (W).cntBefore (j.val + 1)) {k : ℕ}
    (bound : k ≤ p.bOps) : (cntBefore p k).eval v = (W).cntBefore k := by
  rw [Sym.eval_cntBefore]
  split
  · next zero => simp [zero, StepWitness.cntBefore]
  · next positive =>
    rw [honest ⟨k - 1, by omega⟩]
    congr 1
    show k - 1 + 1 = k
    omega

/-- With honest read and write start words, the symbolic operation products are the
witness's. -/
theorem opsProduct_eval_of_starts (starts : ∀ (s : Fin 2) (c : Fin 3),
      v (Words.start p s c) = (W).startProduct (6 + 3 * s.val + c.val))
    (pair : ℕ) (small : pair < 2) (copy : Fin 3) (k : ℕ) :
    (opsProductAfter p pair copy k).eval v = (W).opsProductAfter pair copy k := by
  cases k with
  | zero =>
    rw [Sym.eval_opsProductAfter_zero]
    unfold StepWitness.opsProductAfter
    rw [ite_eq_left rfl]
    exact starts ⟨pair, small⟩ copy
  | succ k => exact Sym.eval_opsProductAfter_succ p a v pair copy k

/-! ### Application rows -/

/-- The application rows hold on a word vector exactly when the application's
rows hold on its words through `Words.appVar`. -/
theorem appRows_iff (app : PortApp p) :
    ConstraintsHold v (appRows p app) ↔
      ConstraintsHold (v ∘ Words.appVar p app.toAppShape) app.rows := by
  simp only [appRows, ConstraintsHold, List.mem_map, forall_exists_index, and_imp,
    forall_apply_eq_imp_iff₂, Expr.eval_subst]
  rfl

end Rows

end ProtogaLattice.Exec.Memory
