import ProtogaLattice.Implementation.IVC.Compiler.RegisterProgram
import ProtogaLattice.Implementation.IVC.Compiler.Field.Circuit

/-!
# Executing a bitblasted circuit on a byte-stack machine

The program allocates one register per graph node and evaluates nodes in dependency order.
Input and output bits use ASCII zero and one. Bytes after the inputs are preserved.
-/

namespace ProtogaLattice.Exec.IVC.CompilerAig

open Turing Std.Sat LaneCost.ByteProgram CompilerRegisters

variable {α : Type} [DecidableEq α] [Hashable α] {n : ℕ} (G : AIG α) (pin : α → Option (Fin n))

def ascii (b : Bool) : UInt8 := if b then 49 else 48

def truth (x : UInt8) : Bool := x == 49

@[simp] theorem truth_ascii (b : Bool) : truth (ascii b) = b := by cases b <;> decide

def atoms (p : α → Option (Fin n)) (r : Fin n → Bool) (a : α) := (p a).elim false r

def nodeVal (r : Fin n → Bool) (j : Fin G.decls.size) : Bool :=
  AIG.denote (atoms pin r) ⟨G,⟨j.val,false,j.isLt⟩⟩

def registers (r : Fin n → Bool) (k : ℕ) : Fin (G.decls.size+n) → UInt8 :=
  Fin.addCases (fun j => if j.val < k then ascii (nodeVal G pin r j) else 0) (fun i => ascii (r i))

theorem register_node (r : Fin n → Bool) (k : ℕ) (j : Fin G.decls.size) :
    registers G pin r k (j.castAdd n) = if j.val < k then ascii (nodeVal G pin r j) else 0 :=
  Fin.addCases_left ..

theorem register_pin (r : Fin n → Bool) (k : ℕ) (i : Fin n) :
    registers G pin r k (Fin.natAdd G.decls.size i) = ascii (r i) :=
  Fin.addCases_right ..

def nodeExpr (i : Fin G.decls.size) : Expr (G.decls.size+n) :=
  match h : G.decls[i.val] with
  | .false => .const (ascii false)
  | .atom a => match pin a with
    | none => .const (ascii false)
    | some p => .reg (Fin.natAdd G.decls.size p)
  | .gate l r =>
    have order := G.hdag i.isLt h
    let lhs : Fin G.decls.size := ⟨l.gate,by omega⟩
    let rhs : Fin G.decls.size := ⟨r.gate,by omega⟩
    .binary (fun x y => ascii ((truth x ^^ l.invert) && (truth y ^^ r.invert)))
      (.reg (lhs.castAdd n)) (.reg (rhs.castAdd n))

theorem ref_val (r : Fin n → Bool) (x : AIG.Ref G) :
    AIG.denote (atoms pin r) ⟨G,x⟩ = (nodeVal G pin r ⟨x.gate,x.hgate⟩ ^^ x.invert) := by
  unfold nodeVal AIG.denote
  simp

theorem correct_node (r : Fin n → Bool) (i : Fin G.decls.size) :
    eval (registers G pin r i.val) (nodeExpr G pin i) = ascii (nodeVal G pin r i) := by
  unfold nodeExpr
  split
  next h => simp only [eval,nodeVal,AIG.denote_idx_false h ]
  next a h =>
    rw [show nodeVal G pin r i = atoms pin r a from by simp [nodeVal,AIG.denote_idx_atom h]]
    cases eq : pin a with
    | none => simp [eq,eval,atoms]
    | some idx => simp only [eq,eval,register_pin,atoms,Option.elim_some]
  next l s h =>
    have order := G.hdag i.isLt h
    have spec := AIG.denote_idx_gate (assign := atoms pin r) (invert := false) h
    simp only [Bool.xor_false] at spec
    rw [ref_val G pin r ⟨l.gate,l.invert,_⟩,ref_val G pin r ⟨s.gate,s.invert,_⟩] at spec
    change nodeVal G pin r i = _ at spec
    rw [spec]
    simp only [eval,register_node,order.1,order.2,ite_true,truth_ascii]

def instructions : (k : ℕ) → k ≤ G.decls.size → List (Instruction (G.decls.size+n))
  | 0,_ => []
  | j+1,h => instructions j (by omega) ++ [(Fin.castAdd n ⟨j,by omega⟩,nodeExpr G pin ⟨j,by omega⟩)]

theorem run_nodes (r : Fin n → Bool) (k : ℕ) (h : k ≤ G.decls.size) :
    (instructions G pin k h).foldl assign (registers G pin r 0) = registers G pin r k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    let t : Fin G.decls.size := ⟨k,by omega⟩
    change ((instructions G pin k (by omega)) ++ [(t.castAdd n,nodeExpr G pin t)]).foldl assign _ = _
    rw [List.foldl_append,ih]
    change Function.update (registers G pin r t.val) (t.castAdd n) (eval (registers G pin r t.val) (nodeExpr G pin t)) =
      registers G pin r (k+1)
    rw [correct_node]
    funext j
    refine Fin.addCases (fun i => ?_) (fun i => ?_) j
    · by_cases eq : i=t
      · rw [eq,Function.update_self,register_node,ite_eq_left (show t.val<k+1 by dsimp [t]; omega)]
      · have ne : i.castAdd n ≠ t.castAdd n := by intro w; exact eq (Fin.ext (congrArg (Fin.val : Fin (G.decls.size+n) → ℕ) w))
        have nv : i.val ≠ k := fun h => eq (Fin.ext h)
        have iff : i.val<k+1 ↔ i.val<t.val := by dsimp [t]; omega
        rw [Function.update_of_ne ne,register_node,register_node]
        simp only [iff]
    · have ne : Fin.natAdd G.decls.size i ≠ t.castAdd n := by
        intro w; have := congrArg Fin.val w; simp [t] at this; omega
      rw [Function.update_of_ne ne,register_pin,register_pin]

def refExpr (x : AIG.Ref G) : Expr (G.decls.size+n) :=
  .unary (fun b => ascii (truth b ^^ x.invert)) (.reg (Fin.castAdd n ⟨x.gate,x.hgate⟩))

theorem correct_ref (r : Fin n → Bool) (x : AIG.Ref G) :
    eval (registers G pin r G.decls.size) (refExpr (n := n) G x) = ascii (AIG.denote (atoms pin r) ⟨G,x⟩) := by
  rw [ref_val]
  simp only [refExpr,eval,register_node,x.hgate,ite_true,truth_ascii]

def machine (refs : List (AIG.Ref G)) : FinTM2 := CompilerRegisters.machine G.decls.size
  (instructions G pin G.decls.size le_rfl) (refs.map (refExpr (n := n) G))

theorem steps (refs : List (AIG.Ref G)) (r : Fin n → Bool) (tail : List UInt8) :
    (machine G pin refs).step (initList (machine G pin refs) (List.ofFn (fun i => ascii (r i)) ++ tail)) =
      some (haltList (machine G pin refs) (refs.map (fun x => ascii (AIG.denote (atoms pin r) ⟨G,x⟩)) ++ tail)) := by
  have pad : List.ofFn (registers G pin r 0) = List.replicate G.decls.size 0 ++ List.ofFn (fun i => ascii (r i)) := by
    rw [List.ofFn_add]
    change List.ofFn (fun i : Fin G.decls.size => registers G pin r 0 (i.castAdd n)) ++
      List.ofFn (fun i : Fin n => registers G pin r 0 (Fin.natAdd G.decls.size i)) = _
    simp only [register_node,Nat.not_lt_zero,ite_false,register_pin,List.ofFn_const]
  have run := CompilerRegisters.steps G.decls.size (instructions G pin G.decls.size le_rfl)
    (refs.map (refExpr (n := n) G)) (registers G pin r 0) _ tail pad
  rw [run_nodes] at run
  simpa only [machine,List.map_map,Function.comp_def,correct_ref] using run

end ProtogaLattice.Exec.IVC.CompilerAig
