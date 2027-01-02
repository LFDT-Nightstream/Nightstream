import tests.Research.SingleWarp.Checkpoints
import tests.Research.SingleWarp.Adaptive

/-! # Detecting malformed input words in an ideal linear fold -/

namespace ProtogaLattice.Research.SingleWarp.Words
open SingleWarp.Adaptive Finset Classical Function

variable {F : Type} [Field F] {k n d r : ℕ}
variable (c : Interleaver k n) (p : Selection c)

def delta (x : V F n) (i : Fin n) : F :=
  x i - if h : i.val = 0 then 0 else x ⟨i.val - 1, by omega⟩

def diff : V F n →ₗ[F] V F n where
  toFun := delta
  map_add' x y := by
    ext i
    by_cases h : i.val = 0 <;> simp [delta,h]
    ring
  map_smul' b x := by
    ext i
    by_cases h : i.val = 0 <;> simp [delta,h,mul_sub]

def gather {m : ℕ} (f : Fin m → Fin n) : V F n →ₗ[F] V F m where
  toFun x := x ∘ f
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def readWord : V F n →ₗ[F] V F k :=
  (gather p.position).comp (diff.comp ((gather c.shuffle.symm).comp diff))

theorem delta_eq (x : V F n) (i : Fin n) :
    difference (full x) i = some (diff x i) := by
  by_cases h : i.val = 0 <;> simp [difference, SingleWarp.prior, full, diff, delta, h]

theorem read_eq (x : V F n) : readWord c p x = readAt c p (full x) := by
  have step : firstPass c (full x) = full (fun i => diff x (c.shuffle.symm i)) :=
    funext fun _ => delta_eq _ _
  funext i
  rw [readAt, candidate, step, delta_eq]
  rfl

variable (C : V F k →ₗ[F] V F n) (A : V F k →ₗ[F] V F d)

def join {m : ℕ} (L : V F m →ₗ[F] V F n) (R : V F m →ₗ[F] V F d) :
    V F m →ₗ[F] V F (n+d) where
  toFun x := Fin.append (L x) (R x)
  map_add' x y := by
    refine funext (Fin.addCases (fun i => ?_) fun i => ?_) <;> simp
  map_smul' a x := by
    refine funext (Fin.addCases (fun i => ?_) fun i => ?_) <;> simp

def check : V F n →ₗ[F] V F (n+d) :=
  join (LinearMap.id - C.comp (readWord c p)) (A.comp (readWord c p))

def padded (n : ℕ) : V F d →ₗ[F] V F (n+d) := join 0 LinearMap.id

theorem check_eq (x : V F n) (y : V F d) :
    check c p C A x = padded n y ↔
      C (readWord c p x) = x ∧ A (readWord c p x) = y := by
  constructor
  · intro h
    constructor
    · symm
      apply sub_eq_zero.mp
      funext i
      simpa [check,padded,join] using congrFun h (Fin.castAdd d i)
    · funext i
      simpa [check,padded,join] using congrFun h (Fin.natAdd n i)
  · rintro ⟨hc,ha⟩
    simp [check,padded,join,hc,ha]

variable [Fintype F] (words : Tape r F → Fin r → V F n)
  (claims : Tape r F → Fin r → V F d)

def targets (t : Tape r F) (i : Fin r) := padded n (claims t i)

omit [Fintype F] in
theorem padded_total (t : Tape r F) :
    total (steps (targets (n:=n) claims) t) = padded n (total (steps claims t)) := by
  have aux (is : List (Fin r)) :
      total (is.map fun i => (t i, padded n (claims t i))) =
        padded n (total (is.map fun i => (t i,claims t i))) := by
    induction is with
    | nil => simp [total]
    | cons i is ih => simp only [List.map_cons,total,ih,blend,map_add,map_smul]
  simpa only [steps,targets,List.ofFn_eq_map] using aux (List.finRange r)

def residual := defect (check c p C A) words (targets (n:=n) claims)

theorem accepted_words (enc : ∀ w, Encodes c w (C w)) (terminal : Tape r F → V F k)
    (fixed : ∀ t i x,
      residual c p C A words claims (update t i x) i = residual c p C A words claims t i ∧
      Adaptive.prior (residual c p C A words claims) (update t i x) i =
        Adaptive.prior (residual c p C A words claims) t i) :
    #{t | C (terminal t) = total (steps words t) ∧
      A (terminal t) = total (steps claims t) ∧
      ∃ i, let w := readAt c p (full (words t i))
           C w ≠ words t i ∨ A w ≠ claims t i} *
      Fintype.card F ≤ r * Fintype.card (Tape r F) := by
  refine le_trans (Nat.mul_le_mul_right _ (card_le_card ?_))
    (accepted_openings (check c p C A) words (targets (n:=n) claims) (fun t => C (terminal t)) fixed)
  intro t h
  obtain ⟨hT,ht,hc,i,bad⟩ := mem_filter.mp h
  refine mem_filter.mpr ⟨hT,ht,?_,i,?_⟩
  · rw [padded_total,check_eq,read_eq,full_decode c p _ _ (enc _)]
    exact ⟨rfl,hc⟩
  · intro he
    rw [targets,check_eq,read_eq] at he
    exact bad.elim (fun f => f he.1) (fun f => f he.2)

end ProtogaLattice.Research.SingleWarp.Words
