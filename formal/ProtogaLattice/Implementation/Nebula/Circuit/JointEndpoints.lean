import ProtogaLattice.Implementation.Nebula.Circuit.JointBlock

/-! # DR-038. Extending the joint memory witness with digest words -/

namespace ProtogaLattice.Exec.Memory.Joint.Endpoints

open ProtogaLattice.Protocols.Memory Unified Layout

abbrev Root := Fin 4 → F

def hash (domain : ℕ) (words : List F) : Root :=
  fun k => (digest domain words).getD k.val 0

def segment (n start : ℕ) (v : Env) : Fin n → F := fun i => v (start + i.val)

def vars (n start : ℕ) : List Expr := List.ofFn fun i : Fin n => Expr.var (start + i.val)

theorem vars_eval (n start : ℕ) (v : Env) :
    (vars n start).map (Expr.eval v) = List.ofFn (segment n start v) := by
  rw [vars,List.map_ofFn]
  rfl

def prepend {n : ℕ} (xs : Fin n → F) (v : Env) : Env :=
  fun i => if h : i < n then xs ⟨i,h⟩ else v (i - n)

def rest (n : ℕ) (v : Env) : Env := fun i => v (n + i)

theorem prepend_zero {n m : ℕ} (xs : Fin n → F) {v : Env} (zero : ∀ i, m ≤ i → v i = 0) :
    ∀ i, n + m ≤ i → prepend xs v i = 0 := by
  intro i hi
  rw [prepend,dite_eq_right (by omega)]
  exact zero _ (by omega)

theorem rest_prepend {n : ℕ} (xs : Fin n → F) (v : Env) : rest n (prepend xs v) = v := by
  funext i
  rw [rest,prepend,dite_eq_right (by omega),Nat.add_sub_cancel_left]

theorem segment_prepend {n : ℕ} (xs : Fin n → F) (v : Env) :
    segment n 0 (prepend xs v) = xs := by
  funext i
  simp [segment,prepend]

theorem segment_rest (n m k : ℕ) (v : Env) :
    segment k (n + m) v = segment k m (rest n v) := by
  funext i
  exact congrArg v (Nat.add_assoc _ _ _)

theorem rest_add (n m : ℕ) (v : Env) : rest (n+m) v = rest m (rest n v) := by
  funext i
  exact congrArg v (Nat.add_assoc _ _ _)

theorem segment_at {n : ℕ} (xs : Fin n → F) (v : Env) (m : ℕ) (ys : Fin m → F) :
    segment m n (prepend xs (prepend ys v)) = ys := by
  change segment m (n + 0) _ = _
  rw [segment_rest,rest_prepend,segment_prepend]

def shift (n : ℕ) (es : List Expr) := es.map (Expr.subst fun i => .var (n+i))

theorem shift_eval (n : ℕ) (es : List Expr) (v : Env) :
    (shift n es).map (Expr.eval v) = es.map (Expr.eval (rest n v)) := by
  simp only [shift,List.map_map,Function.comp_def,Expr.eval_subst]
  rfl

def check (count : ℕ) (z z' : Root) (v : Env) (h : HashCheck) : Prop :=
  hash h.domain (h.words.map (Expr.eval v)) =
    fun k => MemoryApp.startEnv z z' (List.ofFn fun j : Fin count => v j.val) (h.target k)

theorem checks (b : Bundle) (z z' : Root) (v : Env) :
    b.Holds z z' v ↔ ConstraintsHold v b.equations ∧ ∀ h ∈ b.hashes, check b.count z z' v h := by
  simp only [Bundle.Holds,check,hash,funext_iff]

theorem check_private {start count : ℕ} (lt : start + 4 ≤ count) (z z' : Root) (v : Env) :
    (fun k : Fin 4 => MemoryApp.startEnv z z' (List.ofFn fun j : Fin count => v j.val)
      (9 + (start + k.val))) = segment 4 start v := by
  funext k
  rw [MemoryApp.startEnv_word,List.getD_eq_getElem _ _ (by rw [List.length_ofFn]; omega),
    List.getElem_ofFn]
  rfl

variable {p : Geometry} {prog : Program} {rom : Rom p}

def inputs (prog : Program) (rom : Rom p) (v : Env) :=
  values p prog.toAppShape (expand prog.toAppShape rom v)

theorem equations_iff (n : ℕ) (v : Env) :
    ConstraintsHold v (shift n (compactRows p prog rom)) ↔
      ConstraintsHold (expand prog.toAppShape rom (rest n v)) (equations p prog) := by
  rw [← compactRows_iff,shift,hold_map]
  simp only [Expr.eval_subst,ConstraintsHold]
  rfl

theorem honest {w : Step (Fin prog.width → F)} (bounds : GeometryBounds p)
    (fits : p.FitsWord fieldModulus) (h : Holds (ZMod fieldModulus) p (prog.step p) w)
    (same : Matches rom w.before) :
    ∃ v : Env, (∀ i, compactCount p prog.toAppShape ≤ i → v i = 0) ∧
      ConstraintsHold (expand prog.toAppShape rom v) (equations p prog) ∧
      (inputs prog rom v).point false = (w.input,image p w.before) ∧
      (inputs prog rom v).point true = (w.output,image p w.after) ∧
      (inputs prog rom v).decode.ports = w.ports := by
  obtain ⟨x,e,valid,route,opens⟩ := encode_step bounds fits h
  obtain ⟨v,zero,cleared,values_eq,eq⟩ := equations_complete p bounds valid route
  have fixed : Matches rom x.before := by
    intro i
    have lt : i.val < p.cells := i.isLt.trans_le (Nat.le_add_right _ _)
    exact (congrFun e.initial ⟨i,lt⟩).trans (same i)
  have recover : expand prog.toAppShape rom (project p prog.toAppShape v) = v := by
    apply expand_project _ _ _ cleared <;> rw [values_eq]
    · exact valid.clearRomStamps.bits
    · exact opens
    · exact fixed
  refine ⟨_,project_zero zero,?_⟩
  simp only [inputs,recover,values_eq]
  refine ⟨eq,?_,?_,e.ports⟩
  · exact Prod.ext e.input e.initial
  · exact Prod.ext e.output (x.clear_image.trans e.last)

end ProtogaLattice.Exec.Memory.Joint.Endpoints
