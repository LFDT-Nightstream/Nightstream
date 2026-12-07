import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.OuterOutput
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.InputLoader

/-! # Executing the adaptive reduction from a single framed tape -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLoadedRun

open Turing Protocols.IVC TypedSubroutine Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_join runs_step)
variable {k : ℕ} {Q : Type} [Fintype Q] (bits : ℕ) (rule : TapeRule (k+3) Q) (start resume : Q)
  (P : TM2ComputableAux (Option Bool) Bool)
private abbrev M := KeyOracleOuterOutput.outputMachine (bits := bits) rule start resume P

private def layout (input outer pool : List Bool) (w : ℕ) :
    ∀ j, List ((M bits rule start resume P).Γ j)
  | .inl (.inl (.inl (i,true))) => (initialPairs k input outer i).2
  | .inl (.inl (.inr .pool)) => pool.map some
  | .inl (.inr (.inr .width)) => List.replicate w false
  | _ => []

theorem installed (fuel w : ℕ) (input raw : List Bool) :
    let coins := splitMachineCoins fuel bits raw
    KeyOracleOuterOutput.initialized (bits := bits) rule start resume P w fuel input raw =
      (⟨some (M bits rule start resume P).main,(M bits rule start resume P).initialState,
        layout bits rule start resume P input coins.1 coins.2 w⟩ : (M bits rule start resume P).Cfg) := by
  intro coins
  change (⟨_,_,_⟩ : (M bits rule start resume P).Cfg) = _

  congr 1
  funext j
  rcases j with ((⟨i,side⟩|d)|(z|r))|s
  · cases side <;> rfl
  · cases d <;> rfl
  · let S := KeyOracleUniformCall.matrixMachine P
    let A := KeyOraclePaperCall.machine P
    change (KeyOracleInvocation.solverStart S id (KeyOracleUniformCall.start A w []).stk []).stk (.inl z) = []
    change Function.update (KeyOracleUniformCall.start A w []).stk (KeyOracleUniformCall.machine A).k₀ [] (.inl z) = []
    rw [KeyOracleUniformCall.start_input]
    change (initList A.tm []).stk z = []
    by_cases h : z = A.tm.k₀
    · subst z; simp [initList]
    · simp [initList,h]
  · cases r <;> rfl
  · cases s <;> rfl

private abbrev I := KeyOracleInputLoader.Port
private abbrev IC := KeyOracleInputLoader.Symbol
private abbrev A (e : ℕ) := KeyOracleInputLoader.machine bits e
private abbrev K := (M bits rule start resume P).K ⊕ I
private abbrev Γ : K bits rule start resume P → Type
  | .inl k => (M bits rule start resume P).Γ k | .inr j => IC j
private abbrev L (e : ℕ) := ((A bits e).Λ ⊕ (M bits rule start resume P).Λ) ⊕ Bool
private abbrev V := Option Bool ⊕ (M bits rule start resume P).σ

private def route : I → K bits rule start resume P
  | .inl .input => .inl (.inl (.inl (.inl (0,true))))
  | .inr .outer => .inl (.inl (.inl (.inl (1,true))))
  | .inr .solver => .inl (.inl (.inl (.inr .pool)))
  | .inl .width => .inl (.inl (.inr (.inr .width)))
  | j => .inr j

private theorem inj : Function.Injective (route bits rule start resume P) := by
  rintro (a|a) (b|b) eq <;> cases a <;> cases b <;> first | rfl | cases eq

private theorem symbols : IC = Γ bits rule start resume P ∘ route bits rule start resume P := by
  funext j; cases j with | inl j => cases j <;> rfl | inr j => cases j <;> rfl

variable (e : ℕ)
private def prepare : Call I (Γ bits rule start resume P) (A bits e).Λ (Option Bool)
    (L bits rule start resume P e) (V bits rule start resume P) where
  stack := route bits rule start resume P
  label := .inl ∘ .inl
  resume := .inr false
  state := .inl
  localState := Sum.elim id fun _ => none
  local_state _ := rfl

private def execute : Call (M bits rule start resume P).K (Γ bits rule start resume P) (M bits rule start resume P).Λ
    (M bits rule start resume P).σ (L bits rule start resume P e) (V bits rule start resume P) where
  stack := .inl
  label := .inl ∘ .inr
  resume := .inr true
  state := .inr
  localState := Sum.elim (fun _ => (M bits rule start resume P).initialState) id
  local_state _ := rfl

private def code : L bits rule start resume P e → TM2.Stmt (Γ bits rule start resume P)
    (L bits rule start resume P e) (V bits rule start resume P)
  | .inl (.inl l) => (prepare bits rule start resume P e).code
      (cast (congrArg (fun a => TM2.Stmt a _ _) (symbols bits rule start resume P)) ((A bits e).m l))
  | .inl (.inr l) => (execute bits rule start resume P e).code ((M bits rule start resume P).m l)
  | .inr false => .load (fun _ => .inr (M bits rule start resume P).initialState)
      (.goto fun _ => .inl (.inr (M bits rule start resume P).main))
  | .inr true => .halt

abbrev machine : FinTM2 := by
  let m := M bits rule start resume P
  letI := m.kDecidableEq
  letI := m.kFin
  letI := m.ΛFin
  letI := m.σFin
  exact {
    K := K bits rule start resume P, k₀ := .inr (.inr .raw), k₁ := .inl m.k₁, Γ := Γ bits rule start resume P
    Γk₀Fin := inferInstanceAs (Fintype (Option Bool)), Λ := L bits rule start resume P e
    main := .inl (.inl (A bits e).main), σ := V bits rule start resume P, initialState := .inl none
    m := code bits rule start resume P e }

theorem control : controlSize (machine bits rule start resume P e) =
    controlSize (M bits rule start resume P) + controlSize (A bits e) + 5 := by
  let a := A bits e
  let m := M bits rule start resume P
  let tm := machine bits rule start resume P e
  let _ := m.ΛFin
  let _ := m.σFin
  let _ := m.kFin
  let size (l : L bits rule start resume P e) := statementSize tm (tm.m l)
  have pre (l : a.Λ) : size (.inl (.inl l)) = statementSize a (a.m l) :=
    (nodes_eq ..).trans (((prepare bits rule start resume P e).nodes_code _).trans
      ((nodes_cast (symbols bits rule start resume P) _).trans (nodes_eq ..).symm))
  have body (l : m.Λ) : size (.inl (.inr l)) = statementSize m (m.m l) :=
    (nodes_eq ..).trans (((execute bits rule start resume P e).nodes_code _).trans (nodes_eq ..).symm)
  have extra : (∑ l : Bool, size (.inr l)) = 3 := by rw [Fintype.sum_bool]; rfl
  unfold controlSize
  change Nat.card (Option Bool ⊕ m.σ) + Nat.card ((a.Λ ⊕ m.Λ) ⊕ Bool) + Nat.card (m.K ⊕ I) +
    (∑ k : K bits rule start resume P, Nat.card (Γ bits rule start resume P k)) + (∑ l, size l) = _
  rw [Fintype.sum_sum_type size,Fintype.sum_sum_type (fun l => size (.inl l)),extra,
    Fintype.sum_sum_type (fun j => Nat.card (Γ bits rule start resume P j))]
  simp only [pre,body]
  rw [Nat.card_sum (α := Option Bool) (β := m.σ),Nat.card_sum (α := a.Λ ⊕ m.Λ) (β := Bool),
    Nat.card_sum (α := a.Λ) (β := m.Λ),Nat.card_sum (α := m.K) (β := I)]
  have two : Nat.card Bool = 2 := by simp [Nat.card_eq_fintype_card]
  rw [two]
  change Nat.card a.σ + Nat.card m.σ + (Nat.card a.Λ + Nat.card m.Λ + 2) + (Nat.card m.K + Nat.card a.K) +
    ((∑ j : m.K, Nat.card (m.Γ j)) + ∑ j : a.K, Nat.card (a.Γ j)) +
    (((∑ l : a.Λ, statementSize a (a.m l)) + ∑ l : m.Λ, statementSize m (m.m l))+3) =
    (Nat.card m.σ + Nat.card m.Λ + Nat.card m.K + (∑ j : m.K, Nat.card (m.Γ j)) + ∑ l : m.Λ, statementSize m (m.m l)) +
    (Nat.card a.σ + Nat.card a.Λ + Nat.card a.K + (∑ j : a.K, Nat.card (a.Γ j)) + ∑ l : a.Λ, statementSize a (a.m l)) + 5
  omega

local instance : DecidableEq (M bits rule start resume P).K := (M bits rule start resume P).kDecidableEq

private abbrev prep := prepare bits rule start resume P e
private abbrev exec := execute bits rule start resume P e

private def outerFrame : (exec bits rule start resume P e).Memory where
  extend st | .inl j => st j | .inr _ => []
  stack_eq _ _ := rfl
  update_eq st j w := by
    funext k
    rcases k with k|k
    · by_cases h : k=j
      · subst k; simp [Function.update,exec,execute]; rfl
      · simp [Function.update,exec,execute,h]; rfl
    · rfl

private noncomputable def prepFrame : (prep bits rule start resume P e).Memory :=
  (prep bits rule start resume P e).emptyMemory (inj bits rule start resume P)

private def preparedMemory (input outer pool : List Bool) (w : ℕ) :=
  (outerFrame bits rule start resume P e).extend (layout bits rule start resume P input outer pool w)

private theorem zeroOutside (input outer pool : List Bool) (w : ℕ) (j : K bits rule start resume P)
    (outside : ¬ ∃ i, route bits rule start resume P i = j) :
    preparedMemory bits rule start resume P e input outer pool w j = [] := by
  rcases j with (((⟨i,side⟩|d)|(z|r))|s)|scratch
  · cases side
    · rfl
    · revert outside
      refine Fin.cases ?_ (fun i => ?_) i
      · exact fun h => False.elim (h ⟨.inl .input,rfl⟩)
      · refine Fin.cases ?_ (fun i _ => ?_) i
        · exact fun h => False.elim (h ⟨.inr .outer,rfl⟩)
        · rfl
  · cases d <;> first | rfl | exact False.elim (outside ⟨.inr .solver,rfl⟩)
  · rfl
  · cases r <;> first | rfl | exact False.elim (outside ⟨.inl .width,rfl⟩)
  · rfl
  · rfl

private theorem prepEq (x : (A bits e).Cfg) (pc : L bits rule start resume P e)
    (label : x.l.elim (prep bits rule start resume P e).resume (prep bits rule start resume P e).label = pc)
    (st : ∀ j, List (Γ bits rule start resume P j))
    (onPort : ∀ i, st (route bits rule start resume P i) =
      cast (congrArg List (congrFun (symbols bits rule start resume P) i)) (x.stk i))
    (offPort : ∀ j, (¬ ∃ i, route bits rule start resume P i = j) → st j = []) :
    (prep bits rule start resume P e).config (prepFrame bits rule start resume P e)
      ((prep bits rule start resume P e).reindex (symbols bits rule start resume P) x) =
      ⟨some pc,.inl x.var,st⟩ := by
  let c := prep bits rule start resume P e
  let f := prepFrame bits rule start resume P e
  have memory : (c.config f (c.reindex (symbols bits rule start resume P) x)).stk = st := by
    funext j
    by_cases exists_ : ∃ i, route bits rule start resume P i = j
    · obtain ⟨i,rfl⟩ := exists_
      exact (c.config_on (symbols bits rule start resume P) f x i).trans (onPort i).symm
    · exact (c.emptyMemory_outside (inj bits rule start resume P) _ j exists_).trans (offPort j exists_).symm
  rcases x with ⟨l,v,stk⟩
  erw [c.reindex_cfg (symbols bits rule start resume P) l v stk] at memory ⊢
  unfold Call.config
  congr 1
  · exact congrArg some label

theorem run (fuel u : ℕ) (payload raw out : List Bool) (size : raw.length = fuel*bits+fuel) (t : ℕ)
    (body : let w := 64*(widthBase u payload)^e
      let input := reductionInput u payload
      ∃ last : (M bits rule start resume P).Cfg, last.l = none ∧ last.stk (M bits rule start resume P).k₁ = out ∧
        Runs (M bits rule start resume P) (KeyOracleOuterOutput.initialized (bits := bits) rule start resume P w fuel input raw) last t) :
    let input := reductionInput u payload
    let b := widthBase u payload
    let tm := machine bits rule start resume P e
    ∃ last : tm.Cfg, last.l = none ∧ last.stk tm.k₁ = out ∧
      Runs tm (initList tm (machineInput input raw)) last
        (2*input.length+2*fuel+4+KeyOracleWidthLoader.time e u payload+b+1+t+2) := by
  intro input b tm
  let w := 64*b^e
  let coins := splitMachineCoins fuel bits raw
  let a := A bits e
  let m := M bits rule start resume P
  let c := prep bits rule start resume P e
  let d := exec bits rule start resume P e
  let f := prepFrame bits rule start resume P e
  let g := outerFrame bits rule start resume P e
  let pre (x : a.Cfg) := c.config f (c.reindex (symbols bits rule start resume P) x)
  let ready := KeyOracleInputLoader.ready bits e input coins.1 coins.2 w
  let st := preparedMemory bits rule start resume P e input coins.1 coins.2 w
  have load := c.run_reindexed (symbols bits rule start resume P) f a.m tm.m (fun _ => rfl) _
    (KeyOracleInputLoader.load bits e fuel u payload raw size)
  have beginEq : pre (initList a (machineInput input raw)) = initList tm (machineInput input raw) := by
    apply prepEq bits rule start resume P e _ _ rfl
    · rintro (i|i) <;> cases i <;> rfl
    · intro j outside
      have ne : j ≠ tm.k₀ := by rintro rfl; exact outside ⟨.inr .raw,rfl⟩
      simp [ne]
  have loaded : pre ready = ⟨some (.inr false),.inl none,st⟩ := by
    apply prepEq bits rule start resume P e _ _ rfl
    · rintro (i|i) <;> cases i <;> rfl
    · exact zeroOutside bits rule start resume P e input coins.1 coins.2 w
  let first := KeyOracleOuterOutput.initialized (bits := bits) rule start resume P w fuel input raw
  have launch : Runs tm (pre ready) (d.config g first) 1 := by
    apply runs_step
    rw [loaded]
    dsimp only [first]
    rw [installed]
    rfl
  obtain ⟨last,stopped,answer,ran⟩ := body
  have go := d.run g m.m tm.m (fun _ => rfl) t ran
  let stop : tm.Cfg := ⟨none,.inr last.var,g.extend last.stk⟩
  have halt : Runs tm (d.config g last) stop 1 := by
    apply runs_step
    unfold Call.config
    rw [stopped]
    rfl
  change Runs tm (pre (initList a (machineInput input raw))) (pre ready) _ at load
  rw [beginEq] at load
  refine ⟨stop,rfl,answer,?_⟩
  convert runs_join (runs_join (runs_join load launch) go) halt using 1
  dsimp only [input,b]
  omega

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleLoadedRun
