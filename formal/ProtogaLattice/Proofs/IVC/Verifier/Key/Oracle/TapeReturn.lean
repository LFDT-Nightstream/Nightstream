import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Invocation
import ProtogaLattice.Spec.Security.ModuleSIS.Tapes

/-! # Returning a physical solver answer to both halves of the outer query tape -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn

open Turing Protocols.IVC TypedSubroutine Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_join runs_step)

variable (M : FinTM2)

private abbrev K := M.K ⊕ Unit
private abbrev Γ : K M → Type | .inl k => M.Γ k | .inr _ => Option Bool
private abbrev L := M.Λ ⊕ Fin 3
private abbrev V := M.σ ⊕ Option Bool
private def bit : V M → Option Bool := Sum.elim (fun _ => none) id
private def call : Call M.K (Γ M) M.Λ M.σ (L M) (V M) where
  stack := .inl
  label := .inl
  resume := .inr 0
  state := .inl
  localState := Sum.elim id fun _ => M.initialState
  local_state _ := rfl

variable (pack : Bool → M.Γ M.k₀) (read : M.Γ M.k₁ → Bool)

private def code : L M → TM2.Stmt (Γ M) (L M) (V M)
  | .inl l => (call M).code (M.m l)
  | .inr i => ![
    .pop (.inr ()) (fun _ x => .inr (some x.isSome))
      (.pop (.inl M.k₀) (fun v x => .inr (some ((bit M v).getD false || x.isSome)))
        (.goto fun v => .inr (if (bit M v).getD false then 0 else 1))),
    .pop (.inl M.k₁) (fun _ x => .inr (x.map read)) (.branch (fun v => (bit M v).isSome)
      (.push (.inr ()) (bit M) (.goto fun _ => .inr 1)) (.goto fun _ => .inr 2)),
    .pop (.inr ()) (fun _ x => .inr x.join) (.branch (fun v => (bit M v).isSome)
      (.push (.inl M.k₀) (fun v => pack ((bit M v).getD false)) (.goto fun _ => .inr 2)) .halt)] i

abbrev machine : FinTM2 := by
  letI := M.kFin
  letI := M.ΛFin
  letI := M.σFin
  exact {
    K := K M
    k₀ := .inl M.k₀
    k₁ := .inl M.k₀
    Γ := Γ M
    Γk₀Fin := M.Γk₀Fin
    Λ := L M
    main := .inl M.main
    σ := V M
    initialState := .inl M.initialState
    m := code M pack read }

theorem control : controlSize (machine M pack read) = controlSize M + 23 := by
  let _ := M.kFin
  let _ := M.ΛFin
  let _ := M.σFin
  let tm := machine M pack read
  let size (l : L M) := statementSize tm (code M pack read l)
  have left (l : M.Λ) : size (.inl l) = statementSize M (M.m l) :=
    (nodes_eq _ _).trans (((call M).nodes_code _).trans (nodes_eq _ _).symm)
  have extra : (∑ i : Fin 3, size (.inr i)) = 13 := by
    simp only [Fin.sum_univ_succ,Fin.sum_univ_zero]; rfl
  unfold controlSize
  change Nat.card (V M) + Nat.card (L M) + Nat.card (K M) +
    (∑ k : K M, Nat.card (Γ M k)) + (∑ l, size l) = _
  rw [Fintype.sum_sum_type (fun k : K M => Nat.card (Γ M k)),Fintype.sum_sum_type size,extra]
  simp only [left]
  change Nat.card (M.σ ⊕ Option Bool) + Nat.card (M.Λ ⊕ Fin 3) + Nat.card (M.K ⊕ Unit) +
    ((∑ k : M.K, Nat.card (M.Γ k)) + ∑ _ : Unit, Nat.card (Option Bool)) +
    ((∑ l : M.Λ, statementSize M (M.m l))+13) = _
  simp only [Nat.card_sum,Nat.card_fin,Fintype.sum_unique]
  have card : Nat.card (Option Bool) = 3 := by rw [Nat.card_eq_fintype_card]; decide
  rw [card, show Nat.card Unit = 1 by rw [Nat.card_eq_fintype_card]; decide]
  omega

private def store (st : ∀ k, List (M.Γ k)) (left : List (Option Bool)) : ∀ k, List (Γ M k)
  | .inl k => st k | .inr _ => left

private def frame (left : List (Option Bool)) : (call M).Memory where
  extend st := store M st left
  stack_eq _ _ := rfl
  update_eq st k w := by
    funext j; rcases j with j|j
    · by_cases h : j=k
      · subst j; simp [Function.update,call,store]; rfl
      · simp [Function.update,call,store,h]; rfl
    · rfl

def entry (left : List (Option Bool)) (cfg : M.Cfg) : (machine M pack read).Cfg :=
  (call M).config (frame M left) cfg

variable (saved : ∀ k, List (M.Γ k))
private def ports (r : List (M.Γ M.k₀)) (a : List (M.Γ M.k₁)) :=
  Function.update (Function.update saved M.k₀ r) M.k₁ a

private def state (phase : Option (Fin 3)) (v : V M) (l : List (Option Bool))
    (r : List (M.Γ M.k₀)) (a : List (M.Γ M.k₁)) : (machine M pack read).Cfg :=
  ⟨phase.map Sum.inr,v,store M (ports M saved r a) l⟩

variable (apart : M.k₀ ≠ M.k₁)

include apart in
private theorem topRight (l r a) : store M (ports M saved r a) l (.inl M.k₀) = r := by
  simp [store,ports,Function.update_of_ne apart]

private theorem topAnswer (l r a) : store M (ports M saved r a) l (.inl M.k₁) = a := by
  simp [store,ports]

include apart in
private theorem putRight (l r a xs) : Function.update (store M (ports M saved r a) l) (.inl M.k₀) xs =
    store M (ports M saved xs a) l := by
  funext k; rcases k with k|k
  · by_cases h : k=M.k₀
    · subst k; simp [topRight,apart]
    · simp [Function.update,store,ports,h]
  · rfl

private theorem putAnswer (l r a xs) : Function.update (store M (ports M saved r a) l) (.inl M.k₁) xs =
    store M (ports M saved r xs) l := by
  funext k; rcases k with k|k
  · by_cases h : k=M.k₁
    · subst k; simp [topAnswer]
    · simp [Function.update,store,ports,h]
  · rfl

private theorem putLeft (st : ∀ k, List (M.Γ k)) (l xs : List (Option Bool)) :
    Function.update (store M st l) (.inr ()) xs = store M st xs := by
  funext k; rcases k with k|⟨⟩ <;> rfl

private theorem topLeft (st : ∀ k, List (M.Γ k)) (l : List (Option Bool)) : store M st l (.inr ()) = l := rfl

local macro "returnStep" m:ident p:ident d:ident i:num : tactic => `(tactic|
  (apply runs_step
   change some (TM2.stepAux (code $m $p $d (.inr $i)) _ _) = _
   simp (disch := assumption) [code, TM2.stepAux, bit, state, topLeft, topRight, topAnswer, putRight, putAnswer, putLeft]
   all_goals rfl))

include apart in
private theorem clear (l : List (Option Bool)) (r : List (M.Γ M.k₀)) (a : List (M.Γ M.k₁)) (v : V M) :
    Runs (machine M pack read) (state M pack read saved (some 0) v l r a)
      (state M pack read saved (some 1) (.inr (some false)) [] [] a) (max l.length r.length+1) := by
  cases l with
  | nil =>
    cases r with
    | nil => returnStep M pack read 0
    | cons x r =>
      have step : Runs (machine M pack read) (state M pack read saved (some 0) v [] (x::r) a)
          (state M pack read saved (some 0) (.inr (some true)) [] r a) 1 := by returnStep M pack read 0
      simpa [Nat.add_comm 1] using runs_join step (clear [] r a (.inr (some true)))
  | cons x l =>
    have step : Runs (machine M pack read) (state M pack read saved (some 0) v (x::l) r a)
        (state M pack read saved (some 0) (.inr (some true)) l r.tail a) 1 := by returnStep M pack read 0
    have rest := runs_join step (clear l r.tail a (.inr (some true)))
    cases r <;> simpa [Nat.add_comm 1,Nat.succ_max_succ] using rest
termination_by l.length+r.length
decreasing_by
  · simp
  · simp; omega

private theorem reverseAnswer (xs : List (M.Γ M.k₁)) (rev : List Bool) (v : V M) :
    Runs (machine M pack read) (state M pack read saved (some 1) v (rev.map some) [] xs)
      (state M pack read saved (some 2) (.inr none) (((xs.map read).reverse ++ rev).map some) [] []) (xs.length+1) := by
  induction xs generalizing rev v with
  | nil => returnStep M pack read 1
  | cons x xs ih =>
    have step : Runs (machine M pack read) (state M pack read saved (some 1) v (rev.map some) [] (x::xs))
        (state M pack read saved (some 1) (.inr (some (read x))) ((read x::rev).map some) [] xs) 1 := by
      returnStep M pack read 1
    simpa [List.append_assoc,Nat.add_comm 1] using runs_join step (ih (read x::rev) (.inr (some (read x))))

include apart in
private theorem install (rev out : List Bool) (v : V M) :
    Runs (machine M pack read) (state M pack read saved (some 2) v (rev.map some) (out.map pack) [])
      (state M pack read saved none (.inr none) [] ((rev.reverse ++ out).map pack) []) (rev.length+1) := by
  induction rev generalizing out v with
  | nil => returnStep M pack read 2
  | cons x xs ih =>
    have step : Runs (machine M pack read) (state M pack read saved (some 2) v ((x::xs).map some) (out.map pack) [])
        (state M pack read saved (some 2) (.inr (some x)) (xs.map some) ((x::out).map pack) []) 1 := by
      returnStep M pack read 2
    simpa [List.append_assoc,Nat.add_comm 1] using runs_join step (ih (x::out) (.inr (some x)))

def returned (answer : List Bool) : (machine M pack read).Cfg :=
  state M pack read saved none (.inr none) [] (answer.map pack) []

include apart in
theorem execute (left : List (Option Bool)) (right : List (M.Γ M.k₀)) (answer : List (M.Γ M.k₁))
    (initial finished : M.Cfg) (steps : ℕ) (ran : Runs M initial finished steps)
    (halted : finished.l = none) (layout : finished.stk = Function.update (Function.update saved M.k₀ right) M.k₁ answer) :
    Runs (machine M pack read) (entry M pack read left initial) (returned M pack read saved (answer.map read))
      (steps + (max left.length right.length + 2*answer.length + 3)) := by
  have body := (call M).run (frame M left) M.m (code M pack read) (fun _ => rfl) steps ran
  have finish : (call M).config (frame M left) finished =
      state M pack read saved (some 0) (.inl finished.var) left right answer := by
    unfold Call.config state
    rw [halted,layout]
    rfl
  change Runs (machine M pack read) _ _ steps at body
  rw [finish] at body
  have first := clear M pack read saved apart left right answer (.inl finished.var)
  have second := reverseAnswer M pack read saved answer [] (.inr (some false))
  have third := install M pack read saved apart (answer.map read).reverse [] (.inr none)
  simp only [List.map_nil,List.append_nil,List.reverse_reverse,List.length_reverse,List.length_map] at second third
  have all := runs_join (runs_join (runs_join body first) second) third
  rw [show steps + (max left.length right.length + 2*answer.length + 3) =
    steps + (max left.length right.length + 1) + (answer.length+1) + (answer.length+1) by omega]
  exact all

section Matrix

open AdaptiveFoldGame KeyOracleInvocation

variable (P : TM2ComputableAux (Option Bool) Bool) (bits : ℕ)

private abbrev invoked := KeyOracleInvocation.matrixMachine P bits
abbrev service := machine (invoked P bits) some id

def startCall (w : ℕ) (p : TapePair) (pool : List Bool) : (service P bits).Cfg :=
  entry (invoked P bits) some id p.1 (matrixStart P bits w p.2 pool)

def endCall (w : ℕ) (answer tail : List Bool) : (service P bits).Cfg :=
  ⟨none,.inr none,store (invoked P bits) (matrixStart P bits w (answer.map some) tail).stk []⟩

private theorem updateRight (w : ℕ) (r s : List (Option Bool)) (tail : List Bool) :
    Function.update (matrixStart P bits w r tail).stk (invoked P bits).k₀ s = (matrixStart P bits w s tail).stk := by
  funext k
  rcases k with k|k
  · cases k <;> rfl
  · rfl

theorem roundTrip (w : ℕ) (p : TapePair) (pool xs : List Bool) (steps : ℕ)
    (ran : Runs (invoked P bits) (matrixStart P bits w p.2 pool) (matrixReady P bits w p.2 (pool.drop bits) xs) steps) :
    let answer := replyString w xs
    let suffix := (p.2.dropWhile Option.isSome).tail
    Runs (service P bits) (startCall P bits w p pool) (endCall P bits w answer (pool.drop bits))
      (steps + replyTransferSteps p.1 suffix answer) := by
  let m := invoked P bits
  let answer := replyString w xs
  let suffix := (p.2.dropWhile Option.isSome).tail
  let tail := pool.drop bits
  let saved := (matrixStart P bits w suffix tail).stk
  have reset : Function.update saved m.k₀ suffix = saved := updateRight P bits w suffix suffix tail
  have layout := matrix_ready_memory P bits w p.2 tail xs
  have use := execute m some id saved (by intro h; cases h) p.1 suffix answer _ _ steps ran (by rfl)
    (by rw [reset]; exact layout)
  simp only [List.map_id_fun,id_eq] at use
  have empty : Function.update (matrixStart P bits w (answer.map some) tail).stk m.k₁ [] =
      (matrixStart P bits w (answer.map some) tail).stk := Function.update_eq_self_iff.mpr rfl
  have final : returned m some id saved answer = endCall P bits w answer tail := by
    unfold returned state ports
    rw [show Function.update saved m.k₀ (answer.map some) = _ from updateRight P bits w suffix (answer.map some) tail, empty]
    rfl
  rw [final] at use
  exact use

theorem admittedReturn (profile : MachineProfile) (bits : ℕ) (encoded : List Bool → (Fin bits → Bool) → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ P : TM2ComputableAux (Option Bool) Bool,
      (∀ k, Finite ((service P bits).Γ k)) ∧ controlSize (service P bits) ≤ profile.control+4*bits+3473 ∧
      ∀ a : Params.ModuleSISGame.Input, ∃ work : (Fin bits → Bool) → ℕ,
        (∀ (w : ℕ) (p : TapePair) (pool : List Bool), queryStackPrefix p.2 = matrix a → bits ≤ pool.length →
          let r := solverCoinBlock bits pool
          let answer := replyString w (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)
          ∃ n ≤ work r + replyTransferSteps p.1 (p.2.dropWhile Option.isSome).tail answer,
            Runs (service P bits) (startCall P bits w p pool) (endCall P bits w answer (pool.drop bits)) n) ∧
        ∑ r, work r ≤ (KeyOracleUniformCall.meanBound profile bits + KeyOracleInvocation.overhead bits (matrix a).length)*2^bits := by
  obtain ⟨P,finite,cost,calls⟩ := KeyOracleInvocation.admitted profile bits encoded admits
  refine ⟨P, ?_, ?_, ?_⟩
  · rintro (k|k)
    · exact finite k
    · exact inferInstanceAs (Finite (Option Bool))
  · rw [service,control]
    change controlSize (KeyOracleInvocation.matrixMachine P bits)+23 ≤ _
    omega
  intro a
  obtain ⟨work,run,mean⟩ := calls a
  refine ⟨work,?_,mean⟩
  intro w p pool valid enough r answer
  obtain ⟨n,bound,body⟩ := run w p.2 pool valid enough
  exact ⟨_,Nat.add_le_add_right bound _,roundTrip P bits w p pool _ n body⟩

end Matrix

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleTapeReturn
