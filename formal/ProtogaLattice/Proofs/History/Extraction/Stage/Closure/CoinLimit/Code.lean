import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinLimit.Bound
import Mathlib.Tactic.DeriveFintype

/-! # Finite descriptions of bounded-control TM2 programs

DR-018 A4, HyperNova Lemma 18. For a bound on finite control, canonical names encode every state, stack, alphabet symbol and label. Instruction tokens include the tables of their function arguments.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureLimit.Code

open Protocols.IVC Turing

abbrev U (C : ℕ) := Fin (C+1)
abbrev Stmt (C : ℕ) := TM2.Stmt (fun _ : U C => U C) (U C) (U C)

structure Names (tm : FinTM2) (C : ℕ) where
  stack : tm.K ↪ U C
  state : tm.σ ↪ U C
  label : tm.Λ ↪ U C
  symbol : ∀ k, tm.Γ k ↪ U C

noncomputable def emb (α : Type) [Finite α] (C : ℕ) (h : Nat.card α ≤ C) : α ↪ U C := by
  letI := Fintype.ofFinite α
  exact (Fintype.equivFin α).toEmbedding.trans (Fin.castLEEmb (by simpa [Nat.card_eq_fintype_card] using h.trans (Nat.le_succ C)))

noncomputable def names (tm : FinTM2) (C : ℕ) (alphabet : ∀ k, Finite (tm.Γ k))
    (h : controlSize tm ≤ C) : Names tm C := by
  letI := tm.kFin
  letI := tm.σFin
  letI := tm.ΛFin
  unfold controlSize at h
  refine ⟨emb _ C (by omega),emb _ C (by omega),emb _ C (by omega),fun k => ?_⟩
  letI := alphabet k
  have hk := Finset.single_le_sum (f := fun j => Nat.card (tm.Γ j)) (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)
  exact emb _ C (by omega)

open Classical in
noncomputable def decode {A B : Type} (e : A ↪ B) (u : B) : Option A :=
  if h : ∃ a, e a = u then some h.choose else none

@[simp] theorem decode_apply {A B : Type} (e : A ↪ B) (a : A) : decode e (e a) = some a := by
  unfold decode
  split
  next h => exact congrArg some (e.injective h.choose_spec)
  next h => exact (h ⟨a,rfl⟩).elim

noncomputable def lift₁ {A B : Type} {C : ℕ} (e : A ↪ U C) (d : B ↪ U C) (f : A → B)
    (u : U C) : U C := ((decode e u).map fun a => d (f a)).getD 0

noncomputable def lift₂ {A B : Type} {C : ℕ} (e : A ↪ U C) (d : B ↪ U C)
    (f : A → Option B → A) (u : U C) (v : Option (U C)) : U C :=
  ((decode e u).map fun a => e (f a (v.bind (decode d)))).getD 0

noncomputable def liftTest {A : Type} {C : ℕ} (e : A ↪ U C) (f : A → Bool) (u : U C) : Bool :=
  ((decode e u).map f).getD false

@[simp] theorem lift₁_apply {A B : Type} {C : ℕ} (e : A ↪ U C) (d : B ↪ U C)
    (f : A → B) (a : A) : lift₁ e d f (e a) = d (f a) := by simp [lift₁]

@[simp] theorem lift₂_apply {A B : Type} {C : ℕ} (e : A ↪ U C) (d : B ↪ U C)
    (f : A → Option B → A) (a : A) (b : Option B) :
    lift₂ e d f (e a) (b.map d) = e (f a b) := by cases b <;> simp [lift₂]

@[simp] theorem liftTest_apply {A : Type} {C : ℕ} (e : A ↪ U C) (f : A → Bool) (a : A) :
    liftTest e f (e a) = f a := by simp [liftTest]

noncomputable def rename {tm : FinTM2} {C : ℕ} (n : Names tm C) : tm.Stmt → Stmt C
  | .push k f t => .push (n.stack k) (lift₁ n.state (n.symbol k) f) (rename n t)
  | .peek k f t => .peek (n.stack k) (lift₂ n.state (n.symbol k) f) (rename n t)
  | .pop k f t => .pop (n.stack k) (lift₂ n.state (n.symbol k) f) (rename n t)
  | .load f t => .load (lift₁ n.state n.state f) (rename n t)
  | .branch f t u => .branch (liftTest n.state f) (rename n t) (rename n u)
  | .goto f => .goto (lift₁ n.state n.label f)
  | .halt => .halt

inductive Token (C : ℕ)
  | push (k : U C) (f : U C → U C)
  | peek (k : U C) (f : U C → Option (U C) → U C)
  | pop (k : U C) (f : U C → Option (U C) → U C)
  | load (f : U C → U C)
  | branch (f : U C → Bool)
  | goto (f : U C → U C)
  | halt
  deriving Fintype, Inhabited

def tokens {C : ℕ} : Stmt C → List (Token C)
  | .push k f t => .push k f :: tokens t
  | .peek k f t => .peek k f :: tokens t
  | .pop k f t => .pop k f :: tokens t
  | .load f t => .load f :: tokens t
  | .branch f t u => .branch f :: (tokens t ++ tokens u)
  | .goto f => [.goto f]
  | .halt => [.halt]

theorem length_tokens {tm : FinTM2} {C : ℕ} (n : Names tm C) (s : tm.Stmt) :
    (tokens (rename n s)).length = statementSize tm s := by
  induction s <;> simp_all [tokens,rename,statementSize] <;> omega

def parse {C : ℕ} : ℕ → List (Token C) → Option (Stmt C × List (Token C))
  | 0, _ | _+1, [] => none
  | d+1, h :: r => do
    match h with
    | .push k f => let (t,u) ← parse d r; pure (.push k f t,u)
    | .peek k f => let (t,u) ← parse d r; pure (.peek k f t,u)
    | .pop k f => let (t,u) ← parse d r; pure (.pop k f t,u)
    | .load f => let (t,u) ← parse d r; pure (.load f t,u)
    | .branch f => let (t,u) ← parse d r; let (v,w) ← parse d u; pure (.branch f t v,w)
    | .goto f => pure (.goto f,r)
    | .halt => pure (.halt,r)

theorem parse_tokens {C : ℕ} (s : Stmt C) (r : List (Token C)) (d : ℕ)
    (h : (tokens s).length ≤ d) : parse d (tokens s ++ r) = some (s,r) := by
  induction s generalizing r d with
  | push k f t ih | peek k f t ih | pop k f t ih | load f t ih =>
    cases d <;> simp_all [tokens,parse]
  | branch f t u ht hu =>
    cases d with
    | zero => simp [tokens] at h
    | succ d =>
      simp only [tokens,List.length_cons,List.length_append] at h
      simp [tokens,parse,List.append_assoc,ht _ d (by omega),hu _ d (by omega)]
  | goto | halt => cases d <;> simp_all [tokens,parse]

structure Program (C : ℕ) where
  code : U C → Fin C → Token C
  inputStack : U C
  outputStack : U C
  main : U C
  initial : U C
  input : Option Bool → U C
  output : Bool → U C


abbrev ProgramFields (C : ℕ) := (U C → Fin C → Token C) × U C × U C × U C × U C ×
  (Option Bool → U C) × (Bool → U C)

def Program.fields {C : ℕ} : Program C ≃ ProgramFields C where
  toFun p := ⟨p.code,p.inputStack,p.outputStack,p.main,p.initial,p.input,p.output⟩
  invFun p := ⟨p.1,p.2.1,p.2.2.1,p.2.2.2.1,p.2.2.2.2.1,p.2.2.2.2.2.1,p.2.2.2.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

noncomputable instance (C : ℕ) : Fintype (Program C) :=
  Fintype.ofEquiv (ProgramFields C) Program.fields.symm

def Program.stmt {C : ℕ} (P : Program C) (l : U C) : Stmt C :=
  ((parse C (List.ofFn (P.code l))).map Prod.fst).getD .halt

noncomputable def compile {C : ℕ} (M : TM2ComputableAux (Option Bool) Bool) (n : Names M.tm C) :
    Program C where
  code l i :=
    let ts := ((decode n.label l).map fun l' => tokens (rename n (M.tm.m l'))).getD []
    ts[i.val]?.getD .halt
  inputStack := n.stack M.tm.k₀
  outputStack := n.stack M.tm.k₁
  main := n.label M.tm.main
  initial := n.state M.tm.initialState
  input b := n.symbol _ (M.inputAlphabet.symm b)
  output b := n.symbol _ (M.outputAlphabet.symm b)

theorem compiled_stmt {C : ℕ} (M : TM2ComputableAux (Option Bool) Bool) (n : Names M.tm C)
    (bounded : controlSize M.tm ≤ C) (l : M.tm.Λ) :
    (compile M n).stmt (n.label l) = rename n (M.tm.m l) := by
  let := M.tm.ΛFin
  have h := Finset.single_le_sum (f := fun j => statementSize M.tm (M.tm.m j))
    (fun _ _ => Nat.zero_le _) (Finset.mem_univ l)
  unfold controlSize at bounded
  let s := rename n (M.tm.m l)
  have len : (tokens s).length ≤ C := (length_tokens n _).trans_le (by omega)
  let ts := List.ofFn ((compile M n).code (n.label l))
  have pre : (tokens s ++ ts.drop (tokens s).length) = ts := by
    rw [← List.take_append_drop (tokens s).length ts] at ⊢
    apply congrArg₂ List.append
    · apply List.ext_getElem
      · simp [ts,Nat.min_eq_left len]
      · intro i hi hj
        simp [ts,compile,s,List.getElem?_eq_getElem (by omega : i < (tokens (rename n (M.tm.m l))).length)]
    · simp
  change ((parse C ts).map Prod.fst).getD _ = _
  rw [← pre,parse_tokens s _ C len]
  rfl

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureLimit.Code
