import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.WidthLoader

/-! # Computing reply width on a tape with explicit blanks -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthSymbols

open Turing Protocols.IVC TypedSubroutine KeyOracleWidthLoader Params.ModuleSISWire
open BytePipeline.BlockMap (Runs)

abbrev Symbol : Stack → Type | .input => Option Bool | _ => Bool
private def pack (k : Stack) : Bool → Symbol k := by cases k <;> first | exact some | exact id
private def unpack (k : Stack) : Symbol k → Option Bool := by cases k <;> first | exact id | exact some
private theorem unpack_pack (k : Stack) (b : Bool) : unpack k (pack k b) = some b := by cases k <;> rfl

private def cells (st : Stack → List Bool) (k : Stack) := (st k).map (pack k)

private theorem upd (st : Stack → List Bool) (k : Stack) (xs : List Bool) :
    Function.update (cells st) k (xs.map (pack k)) = cells (Function.update st k xs) := by
  funext j
  by_cases h : j=k
  · subst j; simp [cells]
  · simp [cells,Function.update_of_ne h]

private def recode {L V : Type} : TM2.Stmt (fun _ : Stack => Bool) L V → TM2.Stmt Symbol L V
  | .push k f q => .push k (pack k ∘ f) (recode q)
  | .peek k f q => .peek k (fun v x => f v (x.bind (unpack k))) (recode q)
  | .pop k f q => .pop k (fun v x => f v (x.bind (unpack k))) (recode q)
  | .load f q => .load f (recode q)
  | .branch f p q => .branch f (recode p) (recode q)
  | .goto f => .goto f
  | .halt => .halt

private def mapped {L V : Type} (x : TM2.Cfg (fun _ : Stack => Bool) L V) : TM2.Cfg Symbol L V :=
  ⟨x.l,x.var,cells x.stk⟩

private theorem read (st : Stack → List Bool) (k : Stack) : (cells st k).head?.bind (unpack k) = (st k).head? := by
  unfold cells
  cases st k <;> simp [unpack_pack]

private theorem step {L V : Type} (q : TM2.Stmt (fun _ : Stack => Bool) L V) (v : V) (st : Stack → List Bool) :
    TM2.stepAux (recode q) v (cells st) = mapped (TM2.stepAux q v st) := by
  induction q generalizing v st with
  | push k f q ih =>
    have pushed : pack k (f v) :: cells st k = ((f v)::st k).map (pack k) := rfl
    simp only [TM2.stepAux,recode,Function.comp_apply,pushed,upd,ih]
  | peek k f q ih => simp only [recode,TM2.stepAux,read,ih]
  | pop k f q ih =>
    have tail : (cells st k).tail = ((st k).tail).map (pack k) := by unfold cells; cases st k <;> rfl
    simp only [recode,TM2.stepAux,read,tail,upd,ih]
  | load f q ih => simp only [recode,TM2.stepAux,ih]
  | branch f p q hp hq => cases h : f v <;> simp [recode,TM2.stepAux,h,hp,hq]
  | goto f => rfl
  | halt => rfl

abbrev physical (e : ℕ) : FinTM2 where
  K := Stack
  k₀ := .input
  k₁ := .width
  Γ := Symbol
  Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
  Λ := (machine e).Λ
  main := (machine e).main
  σ := Option Bool
  initialState := none
  m l := recode ((machine e).m l)

theorem control (e : ℕ) : controlSize (physical e) = e+484 := by
  have same {L V : Type} (s : TM2.Stmt (fun _ : Stack => Bool) L V) : nodes (recode s) = nodes s := by
    induction s <;> simp_all [recode,nodes]
  have codeSize (l) : statementSize (physical e) ((physical e).m l) = statementSize (machine e) ((machine e).m l) :=
    (nodes_eq ..).trans ((same _).trans (nodes_eq ..).symm)
  have univ : (Finset.univ : Finset Stack) = {.input,.saved,.base,.width,.product,.exponent} := rfl
  have h := KeyOracleWidthLoader.control e
  unfold controlSize at h ⊢
  simp only [codeSize] at *
  change _ + _ + _ + (∑ k : Stack, Nat.card (Symbol k)) + _ = _
  have sym : (∑ k : Stack, Nat.card (Symbol k)) = 13 := by rw [univ]; simp [Symbol,Nat.card_eq_fintype_card]
  rw [sym]
  change _ + _ + _ + (∑ _ : Stack, Nat.card Bool) + _ = _ at h
  have old : (∑ _ : Stack, Nat.card Bool) = 12 := by rw [univ]; simp [Nat.card_eq_fintype_card]
  rw [old] at h
  omega

def ready (e : ℕ) (input : List Bool) (b : ℕ) : (physical e).Cfg := mapped (KeyOracleWidthLoader.ready e input b)

theorem load (e u : ℕ) (payload : List Bool) :
    let input := reductionInput u payload
    Runs (physical e) (initList (physical e) (input.map some)) (ready e input (widthBase u payload))
      (time e u payload) := by
  let orig := machine e
  have one (cfg : Option orig.Cfg) : (flip bind (TM2.step (physical e).m)) (cfg.map mapped) =
      ((flip bind (TM2.step orig.m)) cfg).map mapped := by
    rcases cfg with _|⟨_|l,v,st⟩
    · rfl
    · rfl
    · exact congrArg some (step (orig.m l) v st)
  have many (t : ℕ) (cfg : Option orig.Cfg) :
      (flip bind (TM2.step (physical e).m))^[t] (cfg.map mapped) = ((flip bind (TM2.step orig.m))^[t] cfg).map mapped := by
    induction t generalizing cfg with
    | zero => rfl
    | succ t ih => rw [Function.iterate_succ_apply,one]
                   exact ih (flip bind (TM2.step orig.m) cfg)
  let input := reductionInput u payload
  have init : mapped (initList orig input) = initList (physical e) (input.map some) := by
    unfold mapped initList
    congr 1
    funext j; cases j <;> rfl
  have ran := KeyOracleWidthLoader.load e u payload
  change (flip bind (TM2.step orig.m))^[_] _ = _ at ran
  change (flip bind (TM2.step (physical e).m))^[_] (some _) = _
  rw [← init]
  exact (many (time e u payload) (some (initList orig input))).trans (congrArg (Option.map mapped) ran)

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWidthSymbols
