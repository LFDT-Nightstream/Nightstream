import ProtogaLattice.Implementation.Machines.Cost.Lane
import Mathlib.Data.FinEnum

/-!
# Finite byte-register programs for the DR-011 Keccak permutation

A compiled program loads one byte per register, evaluates a list of byte expressions, and
clears its temporary stacks. The input/output stack may carry a suffix after the register file.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.ByteProgram

open Turing Protocols.IVC

inductive Expr (n : ℕ)
  | reg (i : Fin n)
  | const (b : UInt8)
  | unary (f : UInt8 → UInt8) (x : Expr n)
  | binary (f : UInt8 → UInt8 → UInt8) (x y : Expr n)

def eval {n : ℕ} (r : Fin n → UInt8) : Expr n → UInt8
  | .reg i => r i
  | .const b => b
  | .unary f a => f (eval r a)
  | .binary f a b => f (eval r a) (eval r b)

abbrev StackId (n : ℕ) := Fin n ⊕ Bool
abbrev Stacks (n : ℕ) := StackId n → List UInt8
abbrev Code (n : ℕ) := TM2.Stmt (fun _ : StackId n => UInt8) Unit UInt8
abbrev io {n : ℕ} : StackId n := .inr false
abbrev scratch {n : ℕ} : StackId n := .inr true

def expression {n : ℕ} : Expr n → Code n → Code n
  | .reg i, k => .peek (.inl i) (fun _ x => x.getD 0) k
  | .const b, k => .load (fun _ => b) k
  | .unary f a, k => expression a (.load f k)
  | .binary f a b, k => expression a (.push scratch id (expression b
      (.pop scratch (fun right left => f (left.getD 0) right) k)))

def lookup {n : ℕ} (s : Stacks n) (i : Fin n) := (s (.inl i)).head?.getD 0

theorem expression_correct {n : ℕ} (e : Expr n) (k : Code n) (v : UInt8) (s : Stacks n) :
    TM2.stepAux (expression e k) v s = TM2.stepAux k (eval (lookup s) e) s := by
  induction e generalizing v s k with
  | reg | const => rfl
  | unary f e ih => rw [expression, ih]; rfl
  | binary f a b ha hb =>
    rw [expression, ha, TM2.stepAux, hb, TM2.stepAux]
    have lookupEq (xs : List UInt8) : lookup (Function.update s scratch xs) = lookup s := by
      funext i
      simp only [lookup, Function.update_of_ne (by simp [scratch] : Sum.inl i ≠ scratch)]
    simp only [lookupEq, Function.update_self, List.head?_cons, Option.getD_some, List.tail_cons,
      Function.update_idem, Function.update_eq_self, eval, id_eq]

def contents {n : ℕ} (regs : Fin n → List UInt8) (xs tmp : List UInt8) : Stacks n
  | .inl i => regs i
  | .inr false => xs
  | .inr true => tmp

theorem set_io {n : ℕ} (r : Fin n → List UInt8) (x t y : List UInt8) :
    Function.update (contents r x t) io y = contents r y t := by
  funext i
  rcases i with i | b
  · simp [io, contents]
  · cases b <;> rfl

theorem set_reg {n : ℕ} (r : Fin n → List UInt8) (x t y : List UInt8) (i : Fin n) :
    Function.update (contents r x t) (.inl i) y = contents (Function.update r i y) x t := by
  funext j
  rcases j with j | b
  · by_cases h : j = i
    · subst j; simp [contents]
    · simp [contents,h]
  · cases b <;> rfl

def read {n : ℕ} (is : List (Fin n)) (k : Code n) : Code n :=
  is.foldr (fun i rest => .pop io (fun _ b => b.getD 0)
    (.pop (.inl i) (fun v _ => v) (.push (.inl i) id rest))) k

def assigned {n : ℕ} (is : Finset (Fin n)) (r : Fin n → UInt8) (i : Fin n) : List UInt8 :=
  if i ∈ is then [r i] else []

theorem read_correct {n : ℕ} (is : List (Fin n)) (k : Code n) (v : UInt8) (r : Fin n → UInt8)
    (loaded : Finset (Fin n)) (tail : List UInt8) :
    TM2.stepAux (read is k) v (contents (assigned loaded r) (is.map r ++ tail) []) =
      TM2.stepAux k ((is.map r).getLastD v) (contents (assigned (is.toFinset ∪ loaded) r) tail []) := by
  induction is generalizing v loaded with
  | nil => simp [read]
  | cons i is ih =>
    have regEq : Function.update (assigned loaded r) i [r i] = assigned (insert i loaded) r := by
      funext j
      by_cases h : j=i <;> simp [h, assigned, Function.update]
    have emptyTail : (assigned loaded r i).tail = [] := by by_cases h : i ∈ loaded <;> simp [assigned,h]
    simp only [read, List.foldr_cons, List.map_cons, List.cons_append, TM2.stepAux,
      List.head?_cons,
      Option.getD_some, List.tail_cons, set_io, set_reg, contents, Function.update_self,
      Function.update_idem, id_eq, emptyTail, regEq]
    change TM2.stepAux (read is k) (r i) (contents (assigned (insert i loaded) r) (is.map r ++ tail) []) = _
    rw [ih, List.toFinset_cons, Finset.union_insert, Finset.insert_union, List.getLastD_cons]

def clear {n : ℕ} (is : List (Fin n)) (k : Code n) : Code n :=
  is.foldr (fun i rest => .pop (.inl i) (fun v _ => v) rest) k

theorem clear_correct {n : ℕ} (is : List (Fin n)) (k : Code n) (v : UInt8) (r : Fin n → UInt8)
    (loaded : Finset (Fin n)) (xs : List UInt8) :
    TM2.stepAux (clear is k) v (contents (assigned loaded r) xs []) =
      TM2.stepAux k v (contents (assigned (loaded \ is.toFinset) r) xs []) := by
  induction is generalizing loaded with
  | nil => simp [clear]
  | cons i is ih =>
    have regEq : Function.update (assigned loaded r) i ((assigned loaded r i).tail) = assigned (loaded.erase i) r := by
      funext j
      by_cases e : j = i
      · subst j; by_cases h : i ∈ loaded <;> simp [h, assigned]
      · simp [e, assigned, Function.update_of_ne]
    change TM2.stepAux (clear is k) v (Function.update (contents (assigned loaded r) xs []) (.inl i) _) = _
    rw [set_reg, show ((contents (assigned loaded r) xs []) (.inl i)).tail = (assigned loaded r i).tail from rfl,
      regEq, ih]
    congr 3
    ext j; simp; grind

def write {n : ℕ} (es : List (Expr n)) (k : Code n) : Code n :=
  es.foldl (fun next e => expression e (.push io id next)) k

theorem write_correct {n : ℕ} (es : List (Expr n)) (k : Code n) (r : Fin n → UInt8)
    (v : UInt8) (xs : List UInt8) :
    TM2.stepAux (write es k) v (contents (assigned Finset.univ r) xs []) =
      TM2.stepAux k ((es.map (eval r)).headD v) (contents (assigned Finset.univ r) (es.map (eval r) ++ xs) []) := by
  have reads (out : List UInt8) : lookup (contents (assigned Finset.univ r) out []) = r := by
    funext i; simp [lookup,contents,assigned]
  induction es generalizing v xs k with
  | nil => simp [write]
  | cons e es ih =>
    rw [write, List.foldl_cons, ← write, ih, expression_correct, reads, TM2.stepAux, set_io]
    simp [contents, List.cons_append]

def machine {n : ℕ} (es : List (Expr n)) : FinTM2 where
  K := StackId n
  k₀ := io
  k₁ := io
  Γ _ := UInt8
  Λ := Unit
  main := ()
  σ := UInt8
  initialState := 0
  m _ := read (List.finRange n) (write es (clear (List.finRange n) (.load (fun _ => 0) .halt)))

def nodes {n : ℕ} : Expr n → ℕ
  | .const _ | .reg _ => 1
  | .unary _ x => 1 + nodes x
  | .binary _ x y => 2 + nodes x + nodes y

theorem expression_size {n : ℕ} (es : List (Expr n)) (e : Expr n) (k : Code n) :
    statementSize (machine es) (expression e k) = nodes e + statementSize (machine es) k := by
  induction e generalizing k with
  | reg | const => rfl
  | unary _ _ ih => rw [expression, ih]; simp only [nodes,statementSize]; omega
  | binary f a b ih jh =>
    rw [expression,ih]
    change nodes a + (1 + statementSize (machine es) (expression b _)) = _
    rw [jh]
    change nodes a + (1 + (nodes b + (1 + statementSize (machine es) k))) = _
    simp only [nodes]; omega

theorem control_size {n : ℕ} (es : List (Expr n)) :
    controlSize (machine es) =
      257 + (n + 2) * 257 + 4 * n + 2 + (es.map (fun e => nodes e + 1)).sum := by
  let sz := statementSize (machine es)
  have input (is : List (Fin n)) (k : Code n) : sz (read is k) = 3*is.length + sz k := by
    induction is generalizing k with
    | nil => simp [read]
    | cons i is ih =>
      change 1 + (1 + (1 + sz (read is k))) = _
      rw [ih,List.length_cons]; omega
  have clean (is : List (Fin n)) (k : Code n) : sz (clear is k) = is.length + sz k := by
    induction is generalizing k with
    | nil => simp [clear]
    | cons i is ih =>
      change 1 + sz (clear is k) = _
      rw [ih,List.length_cons]; omega
  have output (exprs : List (Expr n)) (k : Code n) :
      sz (write exprs k) = (exprs.map (fun e => nodes e + 1)).sum + sz k := by
    induction exprs generalizing k with
    | nil => simp [write]
    | cons e exprs ih =>
      rw [write,List.foldl_cons,← write,ih]
      change _ + statementSize (machine es) (expression e _) = _
      rw [expression_size,List.map_cons,List.sum_cons]
      change _ + (nodes e + (1 + sz k)) = _
      omega
  change Nat.card UInt8 + Nat.card Unit + Nat.card (StackId n) + (∑ _ : StackId n, Nat.card UInt8) +
    (∑ l : Unit, sz ((machine es).m l)) = _
  simp only [machine,Finset.sum_const,Finset.card_univ,StackId,
    Nat.card_eq_fintype_card,Fintype.card_sum,Fintype.card_fin,Fintype.card_bool,Fintype.card_unit,
    input,output,clean,List.length_finRange]
  have card : Fintype.card UInt8 = 256 := by simpa using (Fintype.card_congr (Equiv.ofBijective UInt8.toFin ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩))
  rw [card,one_nsmul]
  change 256 + 1 + (n + 2) + (n + 2) • 256 +
    (3 * n + (_ + (n + 2))) = _
  simp only [nsmul_eq_mul,Nat.cast_id]
  omega

theorem steps {n : ℕ} (es : List (Expr n)) (r : Fin n → UInt8) (tail : List UInt8) :
    (machine es).step (initList (machine es) (List.ofFn r ++ tail)) =
      some (haltList (machine es) (es.map (eval r) ++ tail)) := by
  let is := List.finRange n
  have full : is.toFinset = Finset.univ := by ext i; simp [is]
  have init : (initList (machine es) (List.ofFn r ++ tail)).stk =
      contents (assigned ∅ r) (is.map r ++ tail) [] := by
    funext i
    rcases i with j | b
    · simp [initList,machine,io,contents,assigned]
    · cases b <;> simp [initList,machine,io,contents,is,List.ofFn_eq_map]; rfl
  let code := read is (write es (clear is (.load (fun _ => 0) .halt)))
  change some (TM2.stepAux code 0 _) = _
  apply Eq.trans (congrArg (fun st : Stacks n => some (TM2.stepAux code 0 st)) init)
  dsimp only [code]
  rw [read_correct, full, Finset.union_empty, write_correct, clear_correct, full, Finset.sdiff_self]
  apply congrArg some
  apply congrArg (TM2.Cfg.mk none 0)
  funext i
  rcases i with j | b
  · simp [machine,contents,assigned,io]
  · cases b <;> rfl

theorem byte_time {n : ℕ} (es : List (Expr n)) :
    computesWithin (controlSize (machine es))
      (fun p : (Fin n → UInt8) × List UInt8 => List.ofFn p.1 ++ p.2)
      (fun p => es.map (eval p.1) ++ p.2) (fun _ => 1) := by
  refine ⟨⟨machine es,Equiv.refl _,Equiv.refl _⟩,fun _ => (inferInstance : Finite UInt8),le_rfl,fun ⟨r,t⟩ =>
    ⟨{steps := 1, evals_in_steps := ?_, steps_le_m := le_rfl}⟩⟩
  change (machine es).step (initList (machine es) ((List.ofFn r ++ t).map (id : UInt8 → UInt8))) =
    some (haltList (machine es) ((es.map (eval r) ++ t).map (id : UInt8 → UInt8)))
  erw [List.map_id,List.map_id]
  exact steps es r t

end ProtogaLattice.Exec.IVC.LaneCost.ByteProgram
