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

open _root_.ProtogaLattice.Exec.Memory.Sym (word cIn cOut eta isOpen openInverse isClose
  closeInverse idxEff isWrite isRam addrBit vrBit vwBit rtBit diffBit addr vr vw rt diff opLane
  scanValue scanStamp scanLane tsWord segWord cnt cntBefore wt globalIndex scanIndex startWord
  gatedWt opsProductAfter scanProductAfter)

omit p a in
theorem hold_two (a b : Expr) :
    ConstraintsHold v [a, b] ↔ a.eval v = 0 ∧ b.eval v = 0 := by
  simp [ConstraintsHold]

omit p a in
theorem hold_four (a b c d : Expr) :
    ConstraintsHold v [a, b, c, d] ↔
      a.eval v = 0 ∧ b.eval v = 0 ∧ c.eval v = 0 ∧ d.eval v = 0 := by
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

theorem bitRows_iff : ConstraintsHold v (bitRows p) ↔
    (∀ j, ∀ x ∈ ((W).ops j).lane, IsBit x) ∧ (∀ j k, IsBit (((W).ops j).diff k)) ∧
      (∀ j, ∀ x ∈ ((W).initial j).lane, IsBit x) ∧ (∀ j, ∀ x ∈ ((W).final j).lane, IsBit x) ∧
      (∀ k, IsBit ((W).tsBits k)) ∧ (∀ k, IsBit ((W).segBits k)) ∧
      IsBit (W).isOpen ∧ IsBit (W).isClose := by
  simp only [bitRows, bitChecks, hold_joinChecks, List.forall_mem_cons, List.not_mem_nil,
    false_imp_iff, implies_true, and_true]
  rw [hold_finRange, hold_finRange, hold_finRange, hold_finRange, hold_finRange_map,
    hold_finRange_map, hold_two, bitRow_iff, bitRow_iff]
  refine and_congr ?_ (and_congr ?_ (and_congr ?_ (and_congr ?_ (and_congr
    (forall_congr' fun k => bitRow_iff v _) (and_congr (forall_congr' fun k => bitRow_iff v _)
      Iff.rfl)))))
  · exact forall_congr' fun j => by rw [hold_bits, Sym.eval_opLane p a v]
  · exact forall_congr' fun j => by
      rw [hold_finRange_map]; exact forall_congr' fun k => bitRow_iff v _
  · exact forall_congr' fun j => by rw [hold_bits, Sym.eval_initialLane p a v]
  · exact forall_congr' fun j => by rw [hold_bits, Sym.eval_finalLane p a v]

/-! ### Arm and open -/

theorem armRows_iff : ConstraintsHold v (armRows p) ↔
    (((W).cIn 1 - natWord p.n) * (W).isOpen = 0 ∧
      ((W).cIn 1 - natWord p.n) * (W).openInverse = 1 - (W).isOpen) ∧
    (W).isOpen * (natWord (p.sMax - 1) - (W).cIn 0 - bitsWord (W).segBits) = 0 ∧
    (W).idxEff = (1 - (W).isOpen) * (W).cIn 1 ∧
    (∀ i : Fin 12, (W).seenPrev i =
      (W).isOpen * headerWords p i + (1 - (W).isOpen) * (W).cIn (26 + i)) ∧
    (∀ i : Fin 8, (W).cOut (18 + i) =
      (W).isOpen * (W).proposal i + (1 - (W).isOpen) * (W).cIn (18 + i)) ∧
    (∀ i : Fin 3, (W).cOut (3 + i) =
      (W).isOpen * (W).etaFresh i + (1 - (W).isOpen) * (W).cIn (3 + i)) ∧
    (∀ (s : Fin 4) (c : Fin 3), v (Words.start p s c) =
      (W).startProduct (6 + 3 * s.val + c.val)) := by
  simp only [armRows, armChecks, hold_joinChecks, List.forall_mem_cons, List.not_mem_nil,
    false_imp_iff, implies_true, and_true]
  rw [hold_two, hold_single, hold_single, hold_finRange_map, hold_finRange_map, hold_finRange_map,
    hold_finRange]
  refine and_congr ?_ (and_congr ?_ (and_congr ?_ (and_congr ?_ (and_congr ?_ (and_congr ?_
    (forall_congr' fun s => by
      rw [hold_finRange_map]; exact forall_congr' fun c => startRow_iff p a v s c))))))
  · refine and_congr ?_ ?_
    · simp only [Expr.eval_hmul, Expr.eval_sub, Sym.eval_cIn p a v, constE, Expr.eval_const]
      rfl
    · rw [eval_sub_eq_zero]
      simp only [Expr.eval_hmul, Expr.eval_sub, Sym.eval_cIn p a v, constE, Expr.eval_const,
        Expr.eval_one]
      rfl
  · simp only [Expr.eval_hmul, Expr.eval_sub, Sym.eval_cIn p a v, constE, Expr.eval_const,
      Sym.eval_segWord p a v]
    rfl
  · rw [eval_sub_eq_zero]
    simp only [Expr.eval_hmul, Expr.eval_sub, Sym.eval_cIn p a v, Expr.eval_one]
    rfl
  · refine forall_congr' fun i => ?_
    rw [eval_sub_eq_zero]
    simp only [Expr.eval_hmul, Expr.eval_hadd, Expr.eval_sub, Sym.eval_cIn p a v, constE,
      Expr.eval_const, Expr.eval_one]
    rfl
  · refine forall_congr' fun i => ?_
    rw [selectRow_iff]
    simp only [Sym.eval_cIn p a v, Sym.eval_cOut p a v]
    rfl
  · refine forall_congr' fun i => ?_
    rw [selectRow_iff]
    simp only [Sym.eval_cIn p a v, Sym.eval_cOut p a v]
    rfl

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

theorem scanRows_iff (j : Fin p.bScan) : ConstraintsHold v (scanRows p j) ↔
    ∀ c : Fin 3,
      (scanProductAfter p 0 c (j.val + 1)).eval v = (scanProductAfter p 0 c j.val).eval v *
          fingerprintF p ((W).eta c) (bitsWord ((W).initial j).stamp) ((W).scanIndex j)
            (bitsWord ((W).initial j).value) ∧
        (scanProductAfter p 1 c (j.val + 1)).eval v = (scanProductAfter p 1 c j.val).eval v *
          fingerprintF p ((W).eta c) (bitsWord ((W).final j).stamp) ((W).scanIndex j)
            (bitsWord ((W).final j).value) := by
  simp only [scanRows, scanChecks, hold_joinChecks, hold_copies, List.forall_mem_cons,
    List.not_mem_nil, false_imp_iff, implies_true, and_true]
  refine forall_congr' fun c => and_congr ?_ ?_
  · rw [productRow_iff p a v c]
    simp only [Sym.eval_scanIndex p a v, Sym.eval_initialStamp p a v, Sym.eval_initialValue p a v]
  · rw [productRow_iff p a v c]
    simp only [Sym.eval_scanIndex p a v, Sym.eval_finalStamp p a v, Sym.eval_finalValue p a v]

/-! ### Boundary and close -/

theorem closeRows_iff : ConstraintsHold v (closeRows p) ↔
    (W).cOut 2 = (W).cIn 2 + (cntBefore p p.bOps).eval v ∧ (W).cOut 2 = bitsWord (W).tsBits ∧
    (W).cOut 1 = (W).idxEff + 1 ∧
    (∀ c : Fin 3,
      (W).cOut (6 + c.val) = (opsProductAfter p 0 c p.bOps).eval v ∧
      (W).cOut (9 + c.val) = (opsProductAfter p 1 c p.bOps).eval v ∧
      (W).cOut (12 + c.val) = (scanProductAfter p 0 c p.bScan).eval v ∧
      (W).cOut (15 + c.val) = (scanProductAfter p 1 c p.bScan).eval v) ∧
    (((W).cOut 1 - natWord p.n) * (W).isClose = 0 ∧
      ((W).cOut 1 - natWord p.n) * (W).closeInverse = 1 - (W).isClose) ∧
    (∀ i : Fin 4, (W).isClose * ((W).cOut (26 + i) - (W).cOut (18 + i)) = 0) ∧
    (∀ i : Fin 4, (W).isClose * ((W).cOut (30 + i) - (W).cIn (38 + i)) = 0) ∧
    (∀ i : Fin 4, (W).isClose * ((W).cOut (34 + i) - (W).cOut (22 + i)) = 0) ∧
    (∀ c : Fin 3, (W).isClose * ((W).cOut (12 + c.val) * (W).cOut (9 + c.val) -
      (W).cOut (6 + c.val) * (W).cOut (15 + c.val)) = 0) ∧
    (W).cOut 0 = (W).cIn 0 + (W).isClose ∧
    (∀ i : Fin 4, (W).cOut (38 + i) =
      (W).isClose * (W).cOut (22 + i) + (1 - (W).isClose) * (W).cIn (38 + i)) := by
  simp only [closeRows, closeChecks, hold_joinChecks, List.forall_mem_cons, List.not_mem_nil,
    false_imp_iff, implies_true, and_true]
  rw [hold_single, hold_single, hold_single, hold_finRange, hold_two, hold_finRange_map,
    hold_finRange_map, hold_finRange_map, hold_finRange_map, hold_single, hold_finRange_map]
  simp only [hold_four, selectRow_iff, Expr.eval_hmul, Expr.eval_hadd, sub_eq_zero,
    Expr.eval_sub, Expr.eval_one, Sym.eval_cIn p a v, Sym.eval_cOut p a v,
    Sym.eval_tsWord p a v, constE, Expr.eval_const]
  rfl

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

/-- With honest start words, the symbolic operation products are the witness's. -/
theorem opsProduct_eval (starts : ∀ (s : Fin 4) (c : Fin 3),
      v (Words.start p s c) = (W).startProduct (6 + 3 * s.val + c.val))
    (pair : ℕ) (small : pair < 2) (copy : Fin 3) (k : ℕ) :
    (opsProductAfter p pair copy k).eval v = (W).opsProductAfter pair copy k :=
  opsProduct_eval_of_starts p a v (fun s => starts ⟨s.val, by omega⟩) pair small copy k

/-- With honest start words, the symbolic scan products are the witness's. -/
theorem scanProduct_eval (starts : ∀ (s : Fin 4) (c : Fin 3),
      v (Words.start p s c) = (W).startProduct (6 + 3 * s.val + c.val))
    (pair : ℕ) (small : pair < 2) (copy : Fin 3) (k : ℕ) :
    (scanProductAfter p pair copy k).eval v = (W).scanProductAfter pair copy k := by
  cases k with
  | zero =>
    rw [Sym.eval_scanProductAfter_zero]
    unfold StepWitness.scanProductAfter
    rw [ite_eq_left rfl, show 12 + 3 * pair + copy.val = 6 + 3 * (2 + pair) + copy.val by omega]
    exact starts ⟨2 + pair, by omega⟩ copy
  | succ k => exact Sym.eval_scanProductAfter_succ p a v pair copy k

/-- `AuxHonest` field by field. -/
theorem auxHonest_iff : AuxHonest p a v ↔
    (∀ j : Fin p.bOps, v (Words.cnt p j) = (W).cntBefore (j.val + 1)) ∧
    (∀ (s : Fin 4) (c : Fin 3), v (Words.start p s c) = (W).startProduct (6 + 3 * s.val + c.val)) ∧
    (∀ j : Fin p.bOps, v (Words.gatedWt p j) = (W).gatedWt j) := by
  unfold AuxHonest AuxWords.ofWords StepWitness.auxWords
  simp only [AuxWords.mk.injEq, funext_iff]

/-! ### Application rows -/

/-- The application rows hold on a word vector exactly when the application's
rows hold on its words through `Words.appVar`. -/
theorem appRows_iff (app : PortApp p) :
    ConstraintsHold v (appRows p app) ↔
      ConstraintsHold (v ∘ Words.appVar p app.toAppShape) app.rows := by
  simp only [appRows, ConstraintsHold, List.mem_map, forall_exists_index, and_imp,
    forall_apply_eq_imp_iff₂, Expr.eval_subst]
  rfl

/-- The polynomial rows hold on a word vector exactly when its decoded witness
satisfies the memory rows, its auxiliary words are honest, and the
application's rows hold on its words. -/
theorem polyRows_iff (app : PortApp p) :
    ConstraintsHold v (polyRows p app) ↔ (StepWitness.ofWords p app.toAppShape v).PolyRows ∧
      AuxHonest p app.toAppShape v ∧
        ConstraintsHold (v ∘ Words.appVar p app.toAppShape) app.rows := by
  rw [polyRows, memoryRows, hold_append, hold_append, hold_append, hold_append, hold_append,
    bitRows_iff p app.toAppShape v, armRows_iff p app.toAppShape v, hold_finRange, hold_finRange,
    closeRows_iff p app.toAppShape v, appRows_iff p v app, auxHonest_iff p app.toAppShape v]
  simp only [scanRows_iff p app.toAppShape v]
  constructor
  · rintro ⟨⟨⟨⟨⟨bits, arm⟩, slots⟩, scans⟩, close⟩, application⟩
    obtain ⟨opsBits, diffBits, initialBits, finalBits, tsBits, segBits, openBit, closeBit⟩ := bits
    have slots := fun j => (slotRows_iff p app.toAppShape v j (opsBits j)).mp (slots j)
    obtain ⟨⟨openZero, openTest⟩, segRange, idxEff, seenPrev, proposed, eta, starts⟩ := arm
    obtain ⟨tsOut, tsRange, idxOut, products, ⟨closeZero, closeTest⟩, closeOps, closeInitial,
      closeFinal, closeProducts, segOut, memOut⟩ := close
    have cnt := (cnt_chain_iff p _ v).mp fun j => (slots j).1.1
    have wt : ∀ j : Fin p.bOps, (StepWitness.ofWords p app.toAppShape v).cIn 2 + v (Words.cnt p j) =
        (StepWitness.ofWords p app.toAppShape v).wt j := fun j => by rw [cnt j]; rfl
    have stamp : ∀ j : Fin p.bOps,
        v (Words.gatedWt p j) = (StepWitness.ofWords p app.toAppShape v).gatedWt j := fun j => by
      rw [(slots j).1.2.2.2.2.2.2, wt j]
      rfl
    have ops := opsProduct_eval p _ v starts
    have scan := scanProduct_eval p _ v starts
    refine ⟨{
      opsBits := opsBits, diffBits := diffBits, initialBits := initialBits,
      finalBits := finalBits, tsBits := tsBits, segBits := segBits,
      openBit := openBit, closeBit := closeBit, openZero := openZero, openTest := openTest,
      segRange := segRange, idxEff := idxEff, seenPrev := seenPrev, proposed := proposed,
      eta := eta,
      readKeeps := fun j => (slots j).1.2.1,
      fresh := fun j => by rw [← wt j]; exact (slots j).1.2.2.1,
      noRomWrite := fun j => (slots j).1.2.2.2.1,
      romRange := fun j => (slots j).1.2.2.2.2.1.1,
      ramRange := fun j => (slots j).1.2.2.2.2.1.2,
      padZero := fun j => (slots j).1.2.2.2.2.2.1,
      readProduct := fun j c => by
        rw [← ops 0 (by decide), ← ops 0 (by decide)]
        exact ((slots j).2 c).1,
      writeProduct := fun j c => by
        rw [← ops 1 (by decide), ← ops 1 (by decide), ← stamp j]
        exact ((slots j).2 c).2,
      initialProduct := fun j c => by
        rw [← scan 0 (by decide), ← scan 0 (by decide)]
        exact ((scans j) c).1,
      finalProduct := fun j c => by
        rw [← scan 1 (by decide), ← scan 1 (by decide)]
        exact ((scans j) c).2,
      tsOut := by rw [tsOut, cntBefore_eval p _ v cnt le_rfl],
      tsRange := tsRange, idxOut := idxOut,
      productsOut := fun c => ⟨(products c).1.trans (ops 0 (by decide) _ _),
        (products c).2.1.trans (ops 1 (by decide) _ _),
        (products c).2.2.1.trans (scan 0 (by decide) _ _),
        (products c).2.2.2.trans (scan 1 (by decide) _ _)⟩,
      closeZero := closeZero, closeTest := closeTest, closeOps := closeOps,
      closeInitial := closeInitial, closeFinal := closeFinal, closeProducts := closeProducts,
      segOut := segOut, memOut := memOut }, ⟨cnt, starts, stamp⟩, application⟩
  · rintro ⟨rows, ⟨cnt, starts, stamp⟩, application⟩
    have chain := (cnt_chain_iff p _ v).mpr cnt
    have wt : ∀ j : Fin p.bOps, (StepWitness.ofWords p app.toAppShape v).cIn 2 + v (Words.cnt p j) =
        (StepWitness.ofWords p app.toAppShape v).wt j := fun j => by rw [cnt j]; rfl
    have ops := opsProduct_eval p _ v starts
    have scan := scanProduct_eval p _ v starts
    refine ⟨⟨⟨⟨⟨?_, ?_⟩, fun j => ?_⟩, fun j => ?_⟩, ?_⟩, application⟩
    · exact ⟨rows.opsBits, rows.diffBits, rows.initialBits, rows.finalBits, rows.tsBits,
        rows.segBits, rows.openBit, rows.closeBit⟩
    · exact ⟨⟨rows.openZero, rows.openTest⟩, rows.segRange, rows.idxEff, rows.seenPrev,
        rows.proposed, rows.eta, starts⟩
    · rw [slotRows_iff p app.toAppShape v j (rows.opsBits j)]
      refine ⟨⟨chain j, rows.readKeeps j, by rw [wt j]; exact rows.fresh j, rows.noRomWrite j,
        ⟨rows.romRange j, rows.ramRange j⟩, rows.padZero j, by rw [stamp j, wt j]; rfl⟩,
        fun c => ?_⟩
      rw [ops 0 (by decide), ops 0 (by decide), ops 1 (by decide), ops 1 (by decide), stamp j]
      exact ⟨rows.readProduct j c, rows.writeProduct j c⟩
    · intro c
      rw [scan 0 (by decide), scan 0 (by decide), scan 1 (by decide), scan 1 (by decide)]
      exact ⟨rows.initialProduct j c, rows.finalProduct j c⟩
    · rw [cntBefore_eval p _ v cnt le_rfl]
      refine ⟨rows.tsOut, rows.tsRange, rows.idxOut, fun c => ?_, ⟨rows.closeZero, rows.closeTest⟩,
        rows.closeOps, rows.closeInitial, rows.closeFinal, rows.closeProducts, rows.segOut,
        rows.memOut⟩
      rw [ops 0 (by decide), ops 1 (by decide), scan 0 (by decide), scan 1 (by decide)]
      exact rows.productsOut c

end Rows

end ProtogaLattice.Exec.Memory
