import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.RunMean

/-! # Exporting the bit prefix at the terminal outer tape head -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput

open Turing Protocols.IVC TypedSubroutine Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_step runs_join)

variable (M : FinTM2) (read : M.Γ M.k₁ → Option Bool)
private abbrev K := M.K ⊕ Bool
private abbrev Γ : K M → Type | .inl k => M.Γ k | .inr _ => Bool
private abbrev V := M.σ ⊕ Option Bool
private abbrev L := M.Λ ⊕ Bool
private def reg : V M → Option Bool := Sum.elim (fun _ => none) id
private def call : Call M.K (Γ M) M.Λ M.σ (L M) (V M) where
  stack := .inl
  label := .inl
  resume := .inr false
  state := .inl
  localState := Sum.elim id fun _ => M.initialState
  local_state _ := rfl

private def code : L M → TM2.Stmt (Γ M) (L M) (V M)
  | .inl l => (call M).code (M.m l)
  | .inr false => .pop (.inl M.k₁) (fun _ x => .inr (x.bind read)) <|
      .branch (fun v => (reg M v).isSome)
        (.push (.inr false) (fun v => (reg M v).getD false) (.goto fun _ => .inr false)) (.goto fun _ => .inr true)
  | .inr true => .pop (.inr false) (fun _ x => .inr x) <|
      .branch (fun v => (reg M v).isSome)
        (.push (.inr true) (fun v => (reg M v).getD false) (.goto fun _ => .inr true)) .halt

abbrev machine : FinTM2 := by
  letI := M.kFin
  letI := M.ΛFin
  letI := M.σFin
  exact {
    K := K M, Γ := Γ M, k₀ := .inl M.k₀, k₁ := .inr true, Γk₀Fin := M.Γk₀Fin
    Λ := L M, main := .inl M.main, σ := V M, initialState := .inl M.initialState
    m := code M read }

theorem control : controlSize (machine M read) = controlSize M + 21 := by
  let _ := M.kFin
  let _ := M.ΛFin
  let _ := M.σFin
  let tm := machine M read
  let size (l : L M) := statementSize tm (code M read l)
  have left (l : M.Λ) : size (.inl l) = statementSize M (M.m l) :=
    (nodes_eq _ _).trans (((call M).nodes_code _).trans (nodes_eq _ _).symm)
  have extra : (∑ i : Bool, size (.inr i)) = 10 := by rw [Fintype.sum_bool]; rfl
  unfold controlSize
  change Nat.card (V M) + Nat.card (L M) + Nat.card (K M) +
    (∑ k : K M, Nat.card (Γ M k)) + (∑ l, size l) = _
  rw [Fintype.sum_sum_type (fun k : K M => Nat.card (Γ M k)),Fintype.sum_sum_type size,extra]
  simp only [left]
  change Nat.card (M.σ ⊕ Option Bool) + Nat.card (M.Λ ⊕ Bool) + Nat.card (M.K ⊕ Bool) +
    ((∑ k : M.K, Nat.card (M.Γ k)) + ∑ _ : Bool, Nat.card Bool) +
    ((∑ l : M.Λ, statementSize M (M.m l))+10) = _
  simp [Nat.card_eq_fintype_card]
  omega

private def store (st : ∀ k, List (M.Γ k)) (rev out : List Bool) : ∀ k, List (Γ M k)
  | .inl k => st k | .inr false => rev | .inr true => out

private def frame (rev out : List Bool) : (call M).Memory where
  extend st := store M st rev out
  stack_eq _ _ := rfl
  update_eq st k w := by
    funext j; rcases j with j|(_|_)
    · by_cases h : j=k
      · subst j; simp [Function.update,call,store]; rfl
      · simp [Function.update,call,store,h]; rfl
    · rfl
    · rfl

def entry (c : M.Cfg) : (machine M read).Cfg := (call M).config (frame M [] []) c

variable (saved : ∀ k, List (M.Γ k))
private def state (phase : Option Bool) (v : V M) (right : List (M.Γ M.k₁)) (rev out : List Bool) : (machine M read).Cfg :=
  ⟨phase.map Sum.inr,v,store M (Function.update saved M.k₁ right) rev out⟩

private theorem aux (st : ∀ k, List (M.Γ k)) (rev out xs : List Bool) (b : Bool) :
    Function.update (store M st rev out) (.inr b) xs =
      if b then store M st rev xs else store M st xs out := by
  funext j; cases b <;> rcases j with j|(_|_) <;> rfl

private theorem src (xs ys rev out) : Function.update (store M (Function.update saved M.k₁ xs) rev out) (.inl M.k₁) ys =
    store M (Function.update saved M.k₁ ys) rev out := by
  exact ((frame M rev out).update_eq (Function.update saved M.k₁ xs) M.k₁ ys).trans
    (congrArg (fun st => store M st rev out) (Function.update_idem (a := M.k₁) (β := fun k => List (M.Γ k)) xs ys saved))

private theorem top (right rev out) :
    store M (Function.update saved M.k₁ right) rev out (.inl M.k₁) = right := Function.update_self ..

private theorem scan (xs tail : List (M.Γ M.k₁)) (bs rev : List Bool) (v : V M)
    (each : xs.map read = bs.map some) (blank : tail.head?.bind read = none) :
    Runs (machine M read) (state M read saved (some false) v (xs++tail) rev [])
      (state M read saved (some true) (.inr none) tail.tail (bs.reverse++rev) []) (bs.length+1) := by
  induction xs generalizing bs rev v with
  | nil =>
    cases bs with
    | nil =>
      apply runs_step
      change some (TM2.stepAux (code M read (.inr false)) _ _) = _
      simp [state,code,TM2.stepAux,reg,top,blank,src]
      rfl
    | cons => contradiction
  | cons x xs ih =>
    cases bs with
    | nil => contradiction
    | cons b bs =>
      obtain ⟨bit,rest⟩ := List.cons.inj each
      have step : Runs (machine M read) (state M read saved (some false) v ((x::xs)++tail) rev [])
          (state M read saved (some false) (.inr (some b)) (xs++tail) (b::rev) []) 1 := by
        apply runs_step
        change some (TM2.stepAux (code M read (.inr false)) _ _) = _
        simp [state,code,TM2.stepAux,reg,bit,src,aux,store]
        rfl
      simpa [List.append_assoc,Nat.add_comm 1] using runs_join step (ih bs (b::rev) (.inr (some b)) rest)

private theorem restore (right : List (M.Γ M.k₁)) (rev out : List Bool) (v : V M) :
    Runs (machine M read) (state M read saved (some true) v right rev out)
      (state M read saved none (.inr none) right [] (rev.reverse++out)) (rev.length+1) := by
  induction rev generalizing out v with
  | nil =>
    apply runs_step
    change some (TM2.stepAux (code M read (.inr true)) _ _) = _
    simp [state,code,TM2.stepAux,reg,aux,store]
    rfl
  | cons b bs ih =>
    have step : Runs (machine M read) (state M read saved (some true) v right (b::bs) out)
        (state M read saved (some true) (.inr (some b)) right bs (b::out)) 1 := by
      apply runs_step
      change some (TM2.stepAux (code M read (.inr true)) _ _) = _
      simp [state,code,TM2.stepAux,reg,aux,store]
      rfl
    simpa [List.append_assoc,Nat.add_comm 1] using runs_join step (ih (b::out) (.inr (some b)))

theorem exportRun (initial finished : M.Cfg) (halted : finished.l = none) (steps : ℕ)
    (ran : Runs M initial finished steps) (xs tail : List (M.Γ M.k₁)) (bs : List Bool)
    (right : finished.stk M.k₁ = xs++tail) (bits : xs.map read = bs.map some) (blank : tail.head?.bind read = none) :
    ∃ last : (machine M read).Cfg, last.l = none ∧ last.stk (machine M read).k₁ = bs ∧
      Runs (machine M read) (entry M read initial) last (steps + 2*bs.length+2) := by
  have body := (call M).run (frame M [] []) M.m (code M read) (fun _ => rfl) steps ran
  have started : entry M read finished = state M read finished.stk (some false) (.inl finished.var) (xs++tail) [] [] := by
    unfold entry Call.config state
    rw [← right,Function.update_eq_self,halted]
    rfl
  change Runs (machine M read) (entry M read initial) (entry M read finished) steps at body
  rw [started] at body
  have first := scan M read finished.stk xs tail bs [] (.inl finished.var) bits blank
  simp only [List.append_nil] at first
  have second := restore M read finished.stk tail.tail bs.reverse [] (.inr none)
  simp only [List.reverse_reverse,List.append_nil,List.length_reverse] at second
  refine ⟨state M read finished.stk none (.inr none) tail.tail [] bs,rfl,rfl,?_⟩
  convert runs_join (runs_join body first) second using 1
  omega

open KeyOracleOuterCall KeyOracleRunMean

variable {k bits : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (P : TM2ComputableAux (Option Bool) Bool)

abbrev outputMachine := machine (matrixMachine bits rule 0 2 start resume P) id

def initialized (width fuel : ℕ) (input raw : List Bool) : (outputMachine (bits := bits) rule start resume P).Cfg :=
  let tapes := splitMachineCoins fuel bits raw
  entry _ id (atState bits rule 0 2 start resume P width (.inl start) (initialPairs k input tapes.1) (fun _ => none) tapes.2)

theorem fromRawRun (width fuel : ℕ) (input raw out : List Bool) (t : ℕ)
    (ran : RawRuns (bits := bits) rule start resume P fuel width input raw out t) :
    let tm := outputMachine (bits := bits) rule start resume P
    ∃ last : tm.Cfg, last.l = none ∧ last.stk tm.k₁ = out ∧
      Runs tm (initialized (bits := bits) rule start resume P width fuel input raw) last (t+2*out.length+3) := by
  obtain ⟨tapes,heads,pool,output,run⟩ := ran
  let m := matrixMachine bits rule 0 2 start resume P
  let stop : m.Cfg := atState bits rule 0 2 start resume P width (.inr true) tapes heads pool
  let final : m.Cfg := ⟨none,stop.var,stop.stk⟩
  have halt : Runs m stop final 1 := by apply runs_step; rfl
  let right := (tapes 0).2
  have layout : ((right.takeWhile Option.isSome).filterMap id).map some ++ right.dropWhile Option.isSome = right ∧
      (right.dropWhile Option.isSome).head?.join = none := by
    clear_value right
    induction right with
    | nil => simp
    | cons b xs ih => cases b <;> simp [ih]; exact ih.1
  have align : ((right.takeWhile Option.isSome).filterMap id).map some = out.map some := congrArg (List.map some) output
  have go := exportRun m id _ final rfl (t+1) (runs_join run halt) _ _ out
    (show final.stk m.k₁ = _ from layout.1.symm) (by simpa using align) (by simpa [Option.join] using layout.2)
  rw [show t+1+2*out.length+2 = t+2*out.length+3 by omega] at go
  exact go

private theorem headroom (p : TapePair) (a : Option Bool × SignType) :
    (moveTape p a).2.length ≤ p.2.length + 2 := by
  rcases a with ⟨x,(_|_|_)⟩ <;> simp [moveTape,List.length_tail] <;> omega

private theorem output_length {n bits : ℕ} {Q : Type} (rule : TapeRule n Q) (io query : Fin n) (apart : io ≠ query)
    (resume : Q) (reply : List Bool → (Fin bits → Bool) → List Bool) (fuel : ℕ)
    (cfg : (Q ⊕ Bool) × (Fin n → TapePair)) (coins log out)
    (done : (playStacks rule io query resume reply fuel cfg coins log).1 = some out) :
    out.length ≤ (cfg.2 io).2.length + 2*fuel := by
  have read (t : TapePair) : (queryStackPrefix t.2).length ≤ t.2.length := by
    have splitSize := congrArg List.length (List.takeWhile_append_dropWhile (p := Option.isSome) (l := t.2))
    rw [List.length_append] at splitSize
    exact (List.length_filterMap_le ..).trans (by omega)
  induction fuel generalizing cfg coins log with
  | zero => obtain ⟨q|(_|_),p⟩ := cfg <;> simp [playStacks] at done; simpa [← done] using read (p io)
  | succ k ih =>
    obtain ⟨q|(_|_),p⟩ := cfg
    · have tail := ih (outerStep rule q p) coins log done
      have grow := headroom (p io) ((rule q (fun j => tapeHead (p j))).2 io)
      change ((outerStep rule q p).2 io).2.length ≤ _ at grow
      change out.length ≤ (p io).2.length + 2*(k+1)
      omega
    · let str := queryStackPrefix (p query).2
      let a := reply str (solverCoinBlock bits coins)
      have tail := ih (.inl resume, Function.update p query ([],a.map some)) (coins.drop bits) ((str,a)::log) done
      simp only [Function.update_of_ne apart] at tail
      change out.length ≤ (p io).2.length + 2*(k+1)
      omega
    · simp [playStacks] at done
      have := read (p io)
      rw [done] at this
      exact this.trans (Nat.le_add_right ..)
open AdaptiveFoldGame in
theorem admitted {k : ℕ} {Q : Type} [Fintype Q] (rule : TapeRule (k+3) Q) (start resume : Q)
    (profile : MachineProfile) (bits : ℕ) (encoded : List Bool → Block bits → List Bool)
    (admits : profile.Admits (fun _ => bits) encoded) :
    ∃ P : TM2ComputableAux (Option Bool) Bool,
      let tm := outputMachine (bits := bits) rule start resume P
      (∀ j, Finite (tm.Γ j)) ∧ controlSize tm ≤
        KeyOracleOuterStep.controlBound (k+3) (Fintype.card Q) + (profile.control + 4*bits + 3494) ∧
      ∀ (fuel width : ℕ) (input : List Bool) (reply : List Bool → Block bits → List Bool),
      (∀ a r, reply (matrix a) r = replyString width (encoded (seedBits (KeyOracleMatrixTape.bytes a)) r)) →
      (∀ raw : List Bool, raw.length = fuel*bits+fuel →
        let z := playLoaded rule start resume reply fuel input raw
        (∃ out, z.1 = some out) ∧ ∀ e ∈ z.2, ∃ a, e.1 = matrix a) →
      ∃ steps : Block (fuel*bits+fuel) → ℕ,
        (∀ raw, ∃ out, ∃ last : tm.Cfg, (playLoaded rule start resume reply fuel input (List.ofFn raw)).1 = some out ∧
          last.l = none ∧ last.stk tm.k₁ = out ∧ Runs tm
            (initialized (bits := bits) rule start resume P width fuel input (List.ofFn raw)) last (steps raw)) ∧
        ∑ raw, steps raw ≤ 2^(fuel*bits+fuel) *
          (fuel * stepBound (k+3) (invocationBase profile bits) width + 2*(input.length+2*fuel)+3) := by
  obtain ⟨P,work,sim,mean⟩ := KeyOracleRunMean.admitted rule start resume profile bits encoded admits
  refine ⟨P,?_,?_,?_⟩
  · rintro (j|j)
    · exact sim.alphabet j
    · exact inferInstanceAs (Finite Bool)
  · have h := sim.control
    rw [outputMachine,control]
    omega
  intro fuel width input reply agrees paths
  obtain ⟨steps,run,time⟩ := mean fuel width input reply agrees paths
  choose out done physical using run
  refine ⟨fun raw => steps raw + 2*(out raw).length + 3,?_,?_⟩
  · intro raw
    obtain ⟨last,stop,answer,ran⟩ := fromRawRun rule start resume P width fuel input _ _ _ (physical raw)
    exact ⟨out raw,last,done raw,stop,answer,ran⟩
  · have len (raw) := output_length rule 0 2 (by intro h; have := congrArg Fin.val h; simp [Nat.mod_eq_of_lt (show 2 < k+3 by omega)] at this) resume reply fuel _ _ _ _ (done raw)
    have size (raw) : (out raw).length ≤ input.length+2*fuel := by simpa [initialPairs] using len raw
    calc
      _ ≤ ∑ raw, (steps raw + (2*(input.length+2*fuel)+3)) := Finset.sum_le_sum fun raw _ => by have := size raw; omega
      _ = ∑ raw, steps raw + 2^(fuel*bits+fuel) * (2*(input.length+2*fuel)+3) := by simp [Finset.sum_add_distrib,Block]
      _ ≤ _ := (Nat.add_le_add_right time _).trans_eq (by ring)

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleOuterOutput
