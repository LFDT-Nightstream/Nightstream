import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.QueryDispatch
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.UniformCall

/-! # Running a Paper 2 matrix solver from an outer query tape and fresh coins -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInvocation

open Turing Protocols.IVC TypedSubroutine Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_join runs_step)

variable (M : FinTM2) (bits : ℕ)

private abbrev D := KeyOracleQueryDispatch.machine bits
private abbrev K := KeyOracleQueryDispatch.Stack ⊕ M.K
private abbrev Γ : K M → Type | .inl _ => Option Bool | .inr k => M.Γ k
private abbrev L := (D bits).Λ ⊕ (M.Λ ⊕ Fin 3)
private abbrev V := Option (Option Bool) ⊕ M.σ
private def phase (i : Fin 3) : L M bits := .inr (.inr i)
private def mark : V M → Option (Option Bool) := Sum.elim id fun _ => none

private def dispatch : Call KeyOracleQueryDispatch.Stack (Γ M) (D bits).Λ (Option Bool) (L M bits) (V M) where
  stack := .inl
  label := .inl
  resume := phase M bits 0
  state v := .inl (some v)
  localState v := (mark M v).join
  local_state _ := rfl

private def solve : Call M.K (Γ M) M.Λ M.σ (L M bits) (V M) where
  stack := .inr
  label := .inr ∘ .inl
  resume := phase M bits 2
  state := .inr
  localState := Sum.elim (fun _ => M.initialState) id
  local_state _ := rfl

private abbrev Code := TM2.Stmt (Γ M) (L M bits) (V M)
private def transfer (src : KeyOracleQueryDispatch.Stack) (dst : K M) (put : Option Bool → Γ M dst)
    (loop : Fin 3) (done : Code M bits) : Code M bits :=
  .pop (.inl src) (fun _ x => .inl x) (.branch (fun v => (mark M v).isSome)
    (.push dst (fun v => put ((mark M v).getD none)) (.goto fun _ => phase M bits loop)) done)

variable (encode : Option Bool → M.Γ M.k₀)

private def code : L M bits → Code M bits
  | .inl l => (dispatch M bits).code ((D bits).m l)
  | .inr (.inl l) => (solve M bits).code (M.m l)
  | .inr (.inr i) => ![
      transfer M bits .solver (.inl .scratch) id 0 (.goto fun _ => phase M bits 1),
      transfer M bits .scratch (.inr M.k₀) encode 1
        (.load (fun _ => .inr M.initialState) (.goto fun _ => .inr (.inl M.main))),
      .halt] i

abbrev machine : FinTM2 := by
  letI := M.kFin
  letI := M.ΛFin
  letI := M.σFin
  exact {
    K := K M
    k₀ := .inl .right
    k₁ := .inr M.k₁
    Γ := Γ M
    Γk₀Fin := inferInstance
    Λ := L M bits
    main := .inl (D bits).main
    σ := V M
    initialState := .inl (some none)
    m := code M bits encode }

theorem control : controlSize (machine M bits encode) = controlSize M + 4*bits + 59 := by
  let _ := M.kFin
  let _ := M.ΛFin
  let _ := M.σFin
  let tm := machine M bits encode
  let size (l : L M bits) := statementSize tm (code M bits encode l)
  have a (l : (D bits).Λ) : size (.inl l) = statementSize (D bits) ((D bits).m l) :=
    (nodes_eq _ _).trans (((dispatch M bits).nodes_code _).trans (nodes_eq _ _).symm)
  have b (l : M.Λ) : size (.inr (.inl l)) = statementSize M (M.m l) :=
    (nodes_eq _ _).trans (((solve M bits).nodes_code _).trans (nodes_eq _ _).symm)
  have bridges : (∑ i : Fin 3, size (.inr (.inr i))) = 12 := by
    simp only [Fin.sum_univ_succ,Fin.sum_univ_zero]; rfl
  have total : (∑ l, size l) = (∑ l, statementSize (D bits) ((D bits).m l)) +
      ((∑ l, statementSize M (M.m l)) + 12) := by
    rw [Fintype.sum_sum_type,Fintype.sum_sum_type (fun l => size (.inr l))]
    simp only [a,b,bridges]
  have d := KeyOracleQueryDispatch.control bits
  unfold controlSize at d ⊢
  change Nat.card (V M) + Nat.card (L M bits) + Nat.card (K M) + (∑ k : K M, Nat.card (Γ M k)) + (∑ l, size l) = _
  rw [total,Fintype.sum_sum_type (fun k : K M => Nat.card (Γ M k))]
  change Nat.card (Option (Option Bool) ⊕ M.σ) + Nat.card ((D bits).Λ ⊕ (M.Λ ⊕ Fin 3)) +
    Nat.card ((D bits).K ⊕ M.K) + ((∑ k : (D bits).K, Nat.card ((D bits).Γ k)) + ∑ k : M.K, Nat.card (M.Γ k)) +
    ((∑ l, statementSize (D bits) ((D bits).m l)) + ((∑ l, statementSize M (M.m l))+12)) = _
  rw [Nat.card_sum (α := Option (Option Bool)) (β := M.σ),
    Nat.card_sum (α := (D bits).Λ) (β := M.Λ ⊕ Fin 3), Nat.card_sum (α := M.Λ) (β := Fin 3),
    Nat.card_sum (α := (D bits).K) (β := M.K), Nat.card_fin]
  have dr : Nat.card (D bits).σ = 3 := by change Nat.card (Option Bool) = 3; rw [Nat.card_eq_fintype_card]; decide
  rw [dr] at d
  change 3 + Nat.card (D bits).Λ + Nat.card (D bits).K + (∑ k : (D bits).K, Nat.card ((D bits).Γ k)) +
    (∑ l, statementSize (D bits) ((D bits).m l)) = _ at d
  have reg : Nat.card (Option (Option Bool)) = 4 := by rw [Nat.card_eq_fintype_card]; decide
  rw [reg]
  omega

private def store (d : KeyOracleQueryDispatch.Stack → List (Option Bool)) (s : ∀ k, List (M.Γ k)) : ∀ k, List (Γ M k)
  | .inl k => d k | .inr k => s k

private def dMem (s : ∀ k, List (M.Γ k)) : (dispatch M bits).Memory where
  extend d := store M d s
  stack_eq _ _ := rfl
  update_eq d k w := by
    funext j; rcases j with j|j
    · cases j <;> cases k <;> rfl
    · rfl

private def sMem (d : KeyOracleQueryDispatch.Stack → List (Option Bool)) : (solve M bits).Memory where
  extend s := store M d s
  stack_eq _ _ := rfl
  update_eq s k w := by
    funext j; rcases j with j|j
    · rfl
    · by_cases h : j=k
      · subst j; simp [Function.update,solve,store]; rfl
      · simp [Function.update,solve,store,h]; rfl

def solverStart (saved : ∀ k, List (M.Γ k)) (input : List (Option Bool)) : M.Cfg :=
  ⟨some M.main,M.initialState,Function.update saved M.k₀ (input.map encode)⟩

private def buffers (right : List (Option Bool)) (pool : List Bool) (rev xs : List (Option Bool)) :
    KeyOracleQueryDispatch.Stack → List (Option Bool)
  | .right => right | .pool => pool.map some | .scratch => rev | .solver => xs

private def bridge (i : Fin 3) (saved : ∀ k, List (M.Γ k)) (right : List (Option Bool)) (pool : List Bool)
    (xs rev input : List (Option Bool)) (v : V M) : (machine M bits encode).Cfg :=
  ⟨some (phase M bits i),v,store M (buffers right pool rev xs) (solverStart M encode saved input).stk⟩

private theorem reverseInput (saved : ∀ k, List (M.Γ k)) (right : List (Option Bool)) (pool : List Bool)
    (xs rev : List (Option Bool)) (v : V M) :
    Runs (machine M bits encode) (bridge M bits encode 0 saved right pool xs rev [] v)
      (bridge M bits encode 1 saved right pool [] (xs.reverse ++ rev) [] (.inl none)) (xs.length+1) := by
  induction xs generalizing rev v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code M bits encode (phase M bits 0)) _ _) = _
    simp [code,phase,transfer,mark,bridge,buffers,store,TM2.stepAux]
    congr 2; funext k; rcases k with k|k <;> first | rfl | cases k <;> rfl
  | cons x xs ih =>
    have step : Runs (machine M bits encode) (bridge M bits encode 0 saved right pool (x::xs) rev [] v)
        (bridge M bits encode 0 saved right pool xs (x::rev) [] (.inl (some x))) 1 := by
      apply runs_step
      change some (TM2.stepAux (code M bits encode (phase M bits 0)) _ _) = _
      simp [code,phase,transfer,mark,bridge,buffers,store,TM2.stepAux]
      congr 2; funext k; rcases k with k|k <;> first | rfl | cases k <;> rfl
    simpa [List.append_assoc,Nat.add_comm 1] using runs_join step (ih (x::rev) (.inl (some x)))

private theorem writeInput (saved : ∀ k, List (M.Γ k)) (right : List (Option Bool)) (pool : List Bool)
    (rev input : List (Option Bool)) (v : V M) :
    Runs (machine M bits encode) (bridge M bits encode 1 saved right pool [] rev input v)
      ((solve M bits).config (sMem M bits (buffers right pool [] [])) (solverStart M encode saved (rev.reverse ++ input)))
      (rev.length+1) := by
  induction rev generalizing input v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code M bits encode (phase M bits 1)) _ _) = _
    simp [code,phase,transfer,mark,buffers,store,TM2.stepAux,solve,sMem,Call.config]
    congr 2; funext k; rcases k with k|k <;> first | rfl | cases k <;> rfl
  | cons x xs ih =>
    have step : Runs (machine M bits encode) (bridge M bits encode 1 saved right pool [] (x::xs) input v)
        (bridge M bits encode 1 saved right pool [] xs (x::input) (.inl (some x))) 1 := by
      apply runs_step
      change some (TM2.stepAux (code M bits encode (phase M bits 1)) _ _) = _
      simp [code,phase,transfer,mark,bridge,buffers,store,TM2.stepAux]
      congr 2
      funext k
      rcases k with k|k
      · cases k <;> rfl
      · by_cases h : k = M.k₀
        · subst k; simp [Function.update,store,solverStart]
        · simp [Function.update,store,solverStart,h]
    simpa [List.append_assoc,Nat.add_comm 1] using runs_join step (ih (x::input) (.inl (some x)))

def start (saved : ∀ k, List (M.Γ k)) (right : List (Option Bool)) (pool : List Bool) : (machine M bits encode).Cfg :=
  (dispatch M bits).config (dMem M bits (solverStart M encode saved []).stk) (KeyOracleQueryDispatch.start bits right pool)

def ready (suffix : List (Option Bool)) (tail : List Bool) (finished : M.Cfg) : (machine M bits encode).Cfg :=
  ⟨none,.inr finished.var,store M (buffers suffix tail [] []) finished.stk⟩

def overhead (bits size : ℕ) := 4*bits+4*size+10

theorem invoke (saved : ∀ k, List (M.Γ k)) (right : List (Option Bool)) (pool : List Bool)
    (enough : bits ≤ pool.length) (finished : M.Cfg) (halted : finished.l = none) (steps : ℕ)
    (ran : Runs M (solverStart M encode saved
      (machineInput (queryStackPrefix right) (List.ofFn (solverCoinBlock bits pool)))) finished steps) :
    Runs (machine M bits encode) (start M bits encode saved right pool)
      (ready M bits encode (right.dropWhile Option.isSome).tail (pool.drop bits) finished)
      (overhead bits (queryStackPrefix right).length + steps) := by
  let input := machineInput (queryStackPrefix right) (List.ofFn (solverCoinBlock bits pool))
  let suffix := (right.dropWhile Option.isSome).tail
  let tail := pool.drop bits
  have d := (dispatch M bits).run (dMem M bits (solverStart M encode saved []).stk)
    (D bits).m (code M bits encode) (fun _ => rfl) _ (KeyOracleQueryDispatch.prepare bits right pool enough)
  have link : (dispatch M bits).config (dMem M bits (solverStart M encode saved []).stk)
      (KeyOracleQueryDispatch.ready bits suffix tail input) =
      bridge M bits encode 0 saved suffix tail input [] [] (.inl (some none)) := by
    unfold Call.config bridge
    congr 1
    funext k; rcases k with k|k
    · cases k <;> rfl
    · rfl
  change Runs (machine M bits encode) (start M bits encode saved right pool) _ _ at d
  rw [link] at d
  have rev := reverseInput M bits encode saved suffix tail input [] (.inl (some none))
  have send := writeInput M bits encode saved suffix tail input.reverse [] (.inl none)
  simp only [List.append_nil,List.reverse_reverse,List.length_reverse] at rev send
  have body := (solve M bits).run (sMem M bits (buffers suffix tail [] [])) M.m (code M bits encode)
    (fun _ => rfl) steps ran
  change Runs (machine M bits encode) _ _ _ at body
  have stop : Runs (machine M bits encode) ((solve M bits).config (sMem M bits (buffers suffix tail [] [])) finished)
      (ready M bits encode suffix tail finished) 1 := by
    apply runs_step
    rcases finished with ⟨l,v,mem⟩
    change l = none at halted
    subst l
    rfl
  have all := runs_join (runs_join (runs_join (runs_join d rev) send) body) stop
  have size : input.length = (queryStackPrefix right).length+1+bits := by
    simp [input,machineInput,Nat.add_assoc,Nat.add_comm]
  convert all using 1
  unfold overhead queryTransferSteps
  omega

section Matrix

open AdaptiveFoldGame

variable (P : TM2ComputableAux (Option Bool) Bool)

abbrev matrixMachine (bits : ℕ) := machine (KeyOracleUniformCall.matrixMachine P) bits id

private abbrev savedWidth (w : ℕ) :=
  (KeyOracleUniformCall.start (KeyOraclePaperCall.machine P) w []).stk

def matrixStart (bits w : ℕ) (right : List (Option Bool)) (pool : List Bool) : (matrixMachine P bits).Cfg :=
  start (KeyOracleUniformCall.matrixMachine P) bits id (savedWidth P w) right pool

def matrixReady (bits w : ℕ) (right : List (Option Bool)) (tail xs : List Bool) : (matrixMachine P bits).Cfg :=
  ready (KeyOracleUniformCall.matrixMachine P) bits id (right.dropWhile Option.isSome).tail tail
    (KeyOracleUniformCall.matrixReady P w xs)

theorem matrix_ready_memory (bits w : ℕ) (right : List (Option Bool)) (tail xs : List Bool) :
    (matrixReady P bits w right tail xs).stk =
      Function.update (matrixStart P bits w (right.dropWhile Option.isSome).tail tail).stk
        (matrixMachine P bits).k₁ (replyString w xs) := by
  funext k
  rcases k with k|k
  · cases k <;> rfl
  · change (KeyOracleUniformCall.ready (KeyOraclePaperCall.machine P) w (replyString w xs)).stk k = _
    rw [KeyOracleUniformCall.ready_memory]
    by_cases h : k = (KeyOracleUniformCall.matrixMachine P).k₁
    · subst k; simp [Function.update]
    · rw [Function.update_of_ne h, Function.update_of_ne (show Sum.inr k ≠
          (matrixMachine P bits).k₁ by intro eq; exact h (Sum.inr.inj eq))]
      change _ = (solverStart (KeyOracleUniformCall.matrixMachine P) id (savedWidth P w) []).stk k
      simp only [solverStart,List.map_nil]
      by_cases j : k = (KeyOracleUniformCall.matrixMachine P).k₀
      · subst k; rw [Function.update_self]; rfl
      · rw [Function.update_of_ne j]

private theorem entry (w : ℕ) (a : Params.ModuleSISGame.Input) (block : List Bool) :
    solverStart (KeyOracleUniformCall.matrixMachine P) id (savedWidth P w) (machineInput (matrix a) block) =
      KeyOracleUniformCall.matrixStart P w a block := by
  let input := machineInput (matrix a) block
  have same := KeyOracleUniformCall.start_input (KeyOraclePaperCall.machine P) w input
  unfold solverStart
  simp only [List.map_id_fun,id_eq]
  exact congrArg (fun st => (⟨_,_,st⟩ : (KeyOracleUniformCall.matrixMachine P).Cfg)) same

theorem admitted (profile : MachineProfile) (bits : ℕ) (encoded : List Bool → (Fin bits → Bool) → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ P : TM2ComputableAux (Option Bool) Bool,
      (∀ k, Finite ((matrixMachine P bits).Γ k)) ∧ controlSize (matrixMachine P bits) ≤ profile.control+4*bits+3450 ∧
      ∀ a : Params.ModuleSISGame.Input, ∃ work : (Fin bits → Bool) → ℕ,
        (∀ (w : ℕ) (right : List (Option Bool)) (pool : List Bool), queryStackPrefix right = matrix a →
          bits ≤ pool.length → let r := solverCoinBlock bits pool
          ∃ n ≤ work r, Runs (matrixMachine P bits) (matrixStart P bits w right pool)
            (matrixReady P bits w right (pool.drop bits) (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)) n) ∧
        ∑ r, work r ≤ (KeyOracleUniformCall.meanBound profile bits + overhead bits (matrix a).length)*2^bits := by
  obtain ⟨P,finite,cost,calls⟩ := KeyOracleUniformCall.admitted profile bits encoded admits
  refine ⟨P, ?_, ?_, ?_⟩
  · rintro (k|k)
    · exact inferInstanceAs (Finite (Option Bool))
    · exact finite k
  · rw [matrixMachine,control]
    omega
  intro a
  obtain ⟨work,run,mean⟩ := calls a
  refine ⟨fun r => overhead bits (matrix a).length + work r, ?_, ?_⟩
  · intro w right pool valid enough r
    obtain ⟨n,bound,body⟩ := run w r
    have framed := entry P w a (List.ofFn r)
    rw [← framed] at body
    have inputEq : machineInput (queryStackPrefix right) (List.ofFn r) = machineInput (matrix a) (List.ofFn r) := by rw [valid]
    rw [← inputEq] at body
    have go := invoke (KeyOracleUniformCall.matrixMachine P) bits id (savedWidth P w) right pool enough _
      (by rfl) n body
    exact ⟨overhead bits (matrix a).length+n, Nat.add_le_add_left bound _, by simpa only [matrixStart,matrixReady,matrixMachine,valid] using go⟩
  · simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fun,
      Fintype.card_bool, Fintype.card_fin, nsmul_eq_mul, add_mul]
    change 2^bits * overhead bits (matrix a).length + ∑ r, work r ≤ _
    rw [Nat.mul_comm (2^bits)]
    omega

end Matrix

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleInvocation
