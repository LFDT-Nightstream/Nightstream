import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Row

/-! # A finite machine for the full Paper 2 indexed Module-SIS witness -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter

open Turing Protocols.IVC AdaptiveFoldGame Params.ModuleSISWire
open BytePipeline.BlockMap (Runs runs_step runs_join)
open PhysicalBitFilter (Stack mem)
private abbrev R := (KeyOracleRow.program false).tm
private abbrev K := Option R.K
private abbrev Γ (m : ℕ) : K → Type
  | none => Fin (m+1)
  | some k => R.Γ k
private abbrev L (m : ℕ) := R.Λ ⊕ (Bool ⊕ Fin (m+1))
private abbrev V (m : ℕ) := R.σ ⊕ Fin (m+1)
private abbrev Code (m : ℕ) := TM2.Stmt (Γ m) (L m) (V m)
private def call (m : ℕ) : TypedSubroutine.Call R.K (Γ m) R.Λ R.σ (L m) (V m) where
  stack := some
  label := .inl
  resume := .inr (.inl true)
  state := .inl
  localState := Sum.elim id (fun _ => R.initialState)
  local_state _ := rfl

private def prepend {m : ℕ} : List Bool → Code m → Code m
  | [],tail => tail
  | b::bs,tail => prepend bs (.push (some R.k₁) (fun _ => b) tail)

private def enter {m : ℕ} (n : Fin (m+1)) : Code m :=
  Fin.cases (.pop (some R.k₀) (fun _ _ => .inl R.initialState) .halt)
    (fun i => .push none (fun _ => i.castSucc) (.load (fun _ => .inl R.initialState) (.goto fun _ => .inl R.main))) n

private def code (m : ℕ) : L m → Code m
  | .inl l => (call m).code (R.m l)
  | .inr (.inl false) => .push (some R.k₁) (fun _ => false) (enter (Fin.last m))
  | .inr (.inl true) => .pop none (fun _ x => .inr (x.getD 0)) (.goto fun v => .inr (.inr (v.elim (fun _ => 0) id)))
  | .inr (.inr i) => prepend (true :: true :: natural i.val) (enter i)

abbrev machine (m : ℕ) : TM2ComputableAux (Option Bool) Bool where
  tm := { K := K, k₀ := some R.k₀, k₁ := some R.k₁, Γ := Γ m, Γk₀Fin := inferInstanceAs (Fintype (Option Bool))
          Λ := L m, main := .inr (.inl false), σ := V m, initialState := .inl R.initialState, m := code m }
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

private def storage {m : ℕ} (indices : List (Fin (m+1))) (st : ∀ k, List (R.Γ k)) : ∀ k, List (Γ m k)
  | none => indices | some k => st k

private def memory {m : ℕ} (indices : List (Fin (m+1))) : (call m).Memory where
  extend := storage indices
  stack_eq _ _ := rfl
  update_eq := by
    intro st k w; funext j; cases j with
    | none => rfl
    | some j => cases k <;> cases j <;> rfl

private def tapes {m : ℕ} (indices : List (Fin (m+1))) (xs : List (Option Bool)) (out : List Bool) :=
  storage indices (mem xs [] out)

private theorem putOut {m : ℕ} (is : List (Fin (m+1))) (xs out ys) :
    Function.update (tapes is xs out) (some R.k₁) ys = tapes is xs ys := by
  funext k; cases k with | none => rfl | some k => cases k <;> rfl

private theorem putIndex {m : ℕ} (is js : List (Fin (m+1))) (xs out) :
    Function.update (tapes is xs out) none js = tapes js xs out := by funext k; cases k <;> rfl

private theorem putIn {m : ℕ} (is : List (Fin (m+1))) (xs ys out) :
    Function.update (tapes is xs out) (some R.k₀) ys = tapes is ys out := by
  funext k; cases k with | none => rfl | some k => cases k <;> rfl

private theorem prepend_spec {m : ℕ} (bs : List Bool) (tail : Code m) (v : V m) (is xs out) :
    TM2.stepAux (prepend bs tail) v (tapes is xs out) = TM2.stepAux tail v (tapes is xs (bs++out)) := by
  induction bs generalizing tail with
  | nil => rfl
  | cons b bs ih =>
    rw [prepend,ih]
    simp only [TM2.stepAux]; erw [putOut]; rfl

private abbrev Poly := RqC Params.v1Modulus 64

private def point {m : ℕ} (l : L m) (v : V m) (is : List (Fin (m+1))) (xs : List (Option Bool)) (out : List Bool) : (machine m).tm.Cfg :=
  ⟨some l,v,tapes is xs out⟩

private theorem body {m : ℕ} (i : Fin (m+1)) (v : Poly) (xs out) :
    Runs (machine m).tm (point (.inl R.main) (.inl R.initialState) [i] ((KeyOracleRow.rowInput v).map some ++ xs) out)
      (point (.inr (.inl true)) (.inl R.initialState) [i] xs (KeyOracleRow.rowOutput v ++ out)) 4162 :=
  (call m).run (memory [i]) R.m (code m) (fun _ => rfl) 4162
    (a := KeyOracleRow.boundary (some R.main) ((KeyOracleRow.rowInput v).map some ++ xs) out)
    (b := KeyOracleRow.boundary none xs (KeyOracleRow.rowOutput v ++ out)) (KeyOracleRow.append_row v xs out)

private def afterEnter {m : ℕ} (n : Fin (m+1)) (xs : List (Option Bool)) (out : List Bool) : (machine m).tm.Cfg :=
  Fin.cases ⟨none,.inl R.initialState,tapes [] xs.tail out⟩
    (fun i => point (.inl R.main) (.inl R.initialState) [i.castSucc] xs out) n

private theorem enter_spec {m : ℕ} (n : Fin (m+1)) (v : V m) (xs out) :
    TM2.stepAux (enter n) v (tapes [] xs out) = afterEnter n xs out := by
  refine Fin.cases ?_ (fun i => ?_) n
  · change TM2.Cfg.mk _ _ (Function.update _ _ _) = _
    rw [putIn]; rfl
  · change TM2.Cfg.mk _ _ (Function.update _ _ _) = _
    rw [putIndex]; rfl

private theorem next {m : ℕ} (i : Fin (m+1)) (xs out) :
    Runs (machine m).tm (point (.inr (.inl true)) (.inl R.initialState) [i] xs out)
      (afterEnter i xs (true :: true :: (natural i.val ++ out))) 2 := by
  have pop : (machine m).tm.step (point (.inr (.inl true)) (.inl R.initialState) [i] xs out) =
      some (point (.inr (.inr i)) (.inr i) [] xs out) := by
    change some (TM2.stepAux _ _ (tapes [i] xs out)) = _
    simp only [code,TM2.stepAux,point]; erw [putIndex]; rfl
  have header : (machine m).tm.step (point (.inr (.inr i)) (.inr i) [] xs out) =
      some (afterEnter i xs (true :: true :: (natural i.val ++ out))) := by
    change some (TM2.stepAux (prepend _ _) _ (tapes [] xs out)) = _
    rw [prepend_spec,enter_spec]; rfl
  exact runs_join (runs_step pop) (runs_step header)

private def centered {n : ℕ} (v : Fin n → Poly) :=
  (List.ofFn v).reverse.flatMap KeyOracleRow.rowInput

private def entries {n : ℕ} (v : Fin n → Poly) :=
  (List.finRange n).flatMap fun i => true :: true :: (natural i.val ++ KeyOracleRow.rowOutput (v i))

private theorem iterate {m n : ℕ} (bound : n ≤ m) (v : Fin n → Poly) (out : List Bool) :
    Runs (machine m).tm (afterEnter ⟨n,by omega⟩ ((centered v).map some ++ [none]) out)
      ⟨none,.inl R.initialState,tapes [] [] (entries v ++ out)⟩ (4164*n) := by
  induction n generalizing out with
  | zero => rfl
  | succ n ih =>
    let i : Fin m := ⟨n,by omega⟩
    let last := v (Fin.last n)
    let earlier := fun j : Fin n => v j.castSucc
    let xs := (centered earlier).map some ++ [none]
    let bits := true :: true :: (natural n ++ (KeyOracleRow.rowOutput last ++ out))
    have h₁ := body i.castSucc last xs out
    have h₂ := next i.castSucc xs (KeyOracleRow.rowOutput last ++ out)
    have h₃ := ih (by omega) earlier bits
    have path := runs_join (runs_join h₁ h₂) h₃
    have input : centered v = KeyOracleRow.rowInput last ++ centered earlier := by
      unfold centered; rw [List.ofFn_succ_last,List.reverse_append]; rfl
    have inds : List.finRange (n+1) = (List.finRange n).map Fin.castSucc ++ [Fin.last n] := by
      change List.ofFn _ = _
      rw [List.ofFn_succ_last]
      change _ = (List.ofFn id).map Fin.castSucc ++ _
      rw [List.map_ofFn]; rfl
    have output : entries v ++ out = entries earlier ++ bits := by
      simp only [entries,inds,List.flatMap_append,List.flatMap_map,List.flatMap_cons,List.flatMap_nil,List.append_nil,
        List.append_assoc,Fin.val_castSucc,Fin.val_last,List.cons_append,earlier,bits,last]
    rw [input,List.map_append,List.append_assoc,output,Nat.mul_succ,Nat.add_comm (4164*n)]
    exact path

theorem framed {m : ℕ} (v : Fin m → Poly) :
    Runs (machine m).tm (initList (machine m).tm (machineInput (centered v) []))
      (haltList (machine m).tm (witness fun i j => centre ((v i).coeff j))) (1+4164*m) := by
  let input := machineInput (centered v) []
  have initial : (initList (machine m).tm input).stk = tapes [] input [] := by
    funext k; cases k with | none => rfl | some k => cases k <;> rfl
  have start : (machine m).tm.step (initList (machine m).tm input) =
      some (afterEnter (Fin.last m) input [false]) := by
    change some (TM2.stepAux (code m (.inr (.inl false))) _ (initList (machine m).tm input).stk) = _
    rw [initial]
    simp only [code,TM2.stepAux]
    erw [putOut,enter_spec]; rfl
  have halt : haltList (machine m).tm (witness fun i j => centre ((v i).coeff j)) =
      ⟨none,.inl R.initialState,tapes [] [] (entries v ++ [false])⟩ := by
    unfold haltList; congr 1; funext k; cases k with | none => rfl | some k => cases k <;> rfl
  rw [halt]
  simp only [input,machineInput,List.map_nil,List.append_nil] at start ⊢
  exact runs_join (runs_step (m := (machine m).tm) start) (iterate (m := m) le_rfl v [false])

private theorem center {m : ℕ} (v : Fin m → Poly) :
    Runs KeyOracleCenter.stream.tm (initList KeyOracleCenter.stream.tm (machineInput (seedBits (RqC.encodeVec v)) []))
      (haltList KeyOracleCenter.stream.tm (centered v)) (64*m+1) := by
  let polys := List.ofFn v
  let words := polys.flatMap fun p => List.ofFn p.coeff
  have input : seedBits (RqC.encodeVec v) = words.flatMap (fun a => seedBits (wordBytes 8 a.val)) := by
    simp only [words,polys,RqC.encodeVec,RqC.encode,encodeFn,seedBits,List.ofFn_eq_map,← List.flatMap_def,
      List.flatMap_assoc,List.flatMap_map]
  have output : words.reverse.flatMap (fun a => KeyOracleMagnitude.input (centre a) 63) = centered v := by
    simp only [words,polys,List.reverse_flatMap,List.flatMap_assoc,centered]
    rfl
  have len : words.length = 64*m := by simp [words,polys,Function.comp_def,Nat.mul_comm]
  rw [input,← output,← len]
  exact KeyOracleCenter.stream_run words

private theorem midLength {m : ℕ} (v : Fin m → Poly) : (centered v).length = 4096*m := by
  have width (a : Fin Params.v1Modulus) : (KeyOracleMagnitude.input (centre a) 63).length = 64 := by
    have fit : (centre a).natAbs < 2^63 := by
      rw [centre_eq_valMinAbs]; exact (ZMod.natAbs_valMinAbs_le _).trans_lt (by decide)
    simp only [KeyOracleMagnitude.input,List.length_cons,List.length_append,List.length_replicate,
      Nat.size_eq_bits_len,Nat.add_sub_of_le (Nat.size_le.mpr fit)]
  have row (p : Poly) : (KeyOracleRow.rowInput p).length = 4096 := by
    change ((List.ofFn p.coeff).reverse.flatMap (fun a => KeyOracleMagnitude.input (centre a) 63)).length = _
    simp [width]
  simp [centered,row,Function.comp_def,Nat.mul_comm]

private theorem enterSize {m : ℕ} (n : Fin (m+1)) : statementSize (machine m).tm (enter n) ≤ 3 :=
  Fin.cases (show 2 ≤ 3 by decide) (fun _ => by rfl) n

private theorem headerSize {m : ℕ} (i : Fin (m+1)) :
    statementSize (machine m).tm (code m (.inr (.inr i))) ≤ 4*m.size+6 := by
  let size := statementSize (machine m).tm
  have pushSize (bs : List Bool) (k : Code m) : size (prepend bs k) = bs.length+size k := by
    induction bs generalizing k with
    | nil => simp [prepend]
    | cons b bs ih =>
      rw [prepend,ih]; change bs.length+(1+size k) = _; simp; omega
  change size (prepend _ (enter i)) ≤ _
  rw [pushSize]
  have ih := enterSize i
  have digits := natural_length i.val
  have hi := Nat.size_le_size (Nat.le_of_lt_succ i.isLt)
  simp only [List.length_cons]
  change _ + statementSize (machine m).tm (enter i) ≤ _
  omega

theorem frame_control (m : ℕ) : controlSize (machine m).tm ≤ 12458+(m+1)*(4*m.size+9) := by
  have bodySize (r : R.Stmt) : statementSize (machine m).tm ((call m).code r) = statementSize R r := by
    induction r <;> simp_all [TypedSubroutine.Call.code,statementSize]
  have initSize : statementSize (machine m).tm (code m (.inr (.inl false))) ≤ 4 := by
    change 1 + statementSize (machine m).tm (enter (Fin.last m)) ≤ 4
    have := enterSize (Fin.last m); omega
  have sum := Finset.sum_le_sum (s := Finset.univ) (fun i _ => @headerSize m i)
  simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,smul_eq_mul] at sum
  have old := KeyOracleRow.program_control false
  change Nat.card R.σ + Nat.card R.Λ + Nat.card R.K + (∑ k, Nat.card (R.Γ k)) +
    (∑ l, statementSize R (R.m l)) = 12449 at old
  change Nat.card (V m) + Nat.card (L m) + Nat.card K + (∑ k, Nat.card (Γ m k)) +
    (∑ l, statementSize (machine m).tm (code m l)) ≤ _
  have reg : Nat.card (V m) = Nat.card R.σ+(m+1) := by rw [V,Nat.card_sum,Nat.card_fin]
  have labels : Nat.card (L m) = Nat.card R.Λ+(2+(m+1)) := by rw [L,Nat.card_sum,Nat.card_sum,Nat.card_fin,show Nat.card Bool = 2 by simp [Nat.card_eq_fintype_card]]
  have slots : Nat.card K = Nat.card R.K+1 := by simp only [K,Nat.card_eq_fintype_card,Fintype.card_option]
  have alph : (∑ k : K, Nat.card (Γ m k)) = m+1+∑ k, Nat.card (R.Γ k) := by
    rw [Fintype.sum_option]
    change Nat.card (Fin (m+1)) + _ = _; rw [Nat.card_fin]
  let size := fun l => statementSize (machine m).tm (code m l)
  have localSize (l : R.Λ) : size (.inl l) = statementSize R (R.m l) := bodySize (R.m l)
  have costs : (∑ l, size l) = (∑ l, statementSize R (R.m l)) +
      ((2+size (.inr (.inl false))) + ∑ i : Fin (m+1), size (.inr (.inr i))) := by
    rw [Fintype.sum_sum_type,Fintype.sum_sum_type (f := fun l : Bool ⊕ Fin (m+1) => size (.inr l))]
    simp_rw [localSize]
    rw [Fintype.sum_bool]; rfl
  change _ + (∑ l, size l) ≤ _
  rw [reg,labels,slots,alph,costs]
  change size (.inr (.inl false)) ≤ 4 at initSize
  change (∑ i : Fin (m+1), size (.inr (.inr i))) ≤ _ at sum
  rw [show (m+1)*(4*m.size+9) = (m+1)*(4*m.size+6)+3*(m+1) by ring]
  omega

def writer (m : ℕ) := PhysicalTapeSequence.machine KeyOracleCenter.stream (machine m)

theorem resources (m : ℕ) :
    controlSize (writer m).tm ≤ 12850+(m+1)*(4*m.size+9) ∧ ∀ v : Fin m → RqC Params.v1Modulus 64,
      Nonempty (TM2OutputsInTime (writer m).tm
        ((machineInput (seedBits (RqC.encodeVec v)) []).map (writer m).inputAlphabet.symm)
        (some ((witness fun i j => centre ((v i).coeff j)).map (writer m).outputAlphabet.symm)) (12420*m+6)) := by
  constructor
  · rw [writer,PhysicalTapeSequence.control,KeyOracleCenter.stream_control]
    have := frame_control m; omega
  intro v
  let raw := machineInput (seedBits (RqC.encodeVec v)) []
  let mid := centered v
  let out := witness fun i j => centre ((v i).coeff j)
  have left : TM2OutputsInTime KeyOracleCenter.stream.tm (raw.map KeyOracleCenter.stream.inputAlphabet.symm)
      (some (mid.map KeyOracleCenter.stream.outputAlphabet.symm)) (64*m+1) := by
    change TM2OutputsInTime KeyOracleCenter.stream.tm (raw.map id) (some (mid.map id)) _
    erw [List.map_id,List.map_id]
    exact {steps := _, evals_in_steps := center v, steps_le_m := le_rfl}
  have right : TM2OutputsInTime (machine m).tm ((machineInput mid []).map (machine m).inputAlphabet.symm)
      (some (out.map (machine m).outputAlphabet.symm)) (1+4164*m) := by
    change TM2OutputsInTime (machine m).tm ((machineInput mid []).map id) (some (out.map id)) _
    erw [List.map_id,List.map_id]
    exact {steps := _, evals_in_steps := framed v, steps_le_m := le_rfl}
  have h := PhysicalTapeSequence.outputs KeyOracleCenter.stream (machine m) left right
  rw [show mid.length = _ from midLength v,show 64*m+1+(1+4164*m)+2*(4096*m)+4 = 12420*m+6 by omega] at h
  exact h

private theorem alphabet (m : ℕ) : ∀ k, Finite ((writer m).tm.Γ k) := by
  apply PhysicalTapeSequence.finiteAlphabet
  · intro k; cases k with
    | input => exact inferInstanceAs (Finite (Option Bool))
    | saved => exact inferInstanceAs (Finite (Bool × Bool))
    | out => exact inferInstanceAs (Finite Bool)
  · rintro (_ | k)
    · exact inferInstanceAs (Finite (Fin (m+1)))
    · cases k with
      | input => exact inferInstanceAs (Finite (Option Bool))
      | saved | out => exact inferInstanceAs (Finite Bool)

theorem report (app : Encoding Application) :
    ∃ M : TM2ComputableAux (Option Bool) Bool, controlSize M.tm ≤ 46674658 ∧ (∀ k, Finite (M.tm.Γ k)) ∧
      ∀ out z, KeyOracleWitness.read app out = some z →
        Nonempty (TM2OutputsInTime M.tm ((machineInput out []).map M.inputAlphabet.symm)
          (some ((witness z).map M.outputAlphabet.symm)) (out.length+12954107916)) := by
  obtain ⟨P,cost,finiteP,project⟩ := KeyOracleVectorOutput.projection app
  let W := writer (2^19)
  refine ⟨PhysicalTapeSequence.machine P W,?_,PhysicalTapeSequence.finiteAlphabet _ _ finiteP (alphabet _),?_⟩
  · rw [PhysicalTapeSequence.control,cost]
    have h : controlSize W.tm ≤ 46674571 := (resources (2^19)).1
    omega
  intro out z read
  obtain ⟨⟨first⟩,parsed⟩ := project out
  have decoded := parsed z read
  change (((readOctets (KeyOracleVectorOutput.vector out)).bind (RqC.decodeVec (2^19))).map
    KeyOracleWitness.coefficients) = some z at decoded
  obtain ⟨v,bytes,rfl⟩ := Option.map_eq_some_iff.mp decoded
  obtain ⟨bs,octets,ok⟩ := Option.bind_eq_some_iff.mp bytes
  have raw := (RqC.decodeVec_eq_some_iff (by decide) _ _).mp ok
  subst bs
  have input := seedBits_readOctets octets
  have len : (KeyOracleVectorOutput.vector out).length = 2^31 := by
    rw [← input,seedBits_length,RqC.length_encodeVec]; decide
  obtain ⟨second⟩ := (resources (2^19)).2 v
  rw [input] at second
  have h := PhysicalTapeSequence.outputs P W first second
  rw [len,show out.length+2^31+2+(12420*(2^19)+6)+2*2^31+4 = out.length+12954107916 by omega] at h
  exact h

theorem from_certificate (app : Encoding Application) {profile : MachineProfile} {bits : ℕ → ℕ}
    {run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool} (S : ExpectedTime profile.time bits run)
    (bound : controlSize S.machine.tm ≤ profile.control) :
    ∃ M : TM2ComputableAux (Option Bool) Bool,
      controlSize M.tm ≤ profile.control+46674701 ∧ (∀ k, Finite (M.tm.Γ k)) ∧
      ∀ x r z, KeyOracleWitness.read app (run x r) = some z →
        Nonempty (TM2OutputsInTime M.tm ((machineInput x (List.ofFn r)).map M.inputAlphabet.symm)
          (some ((witness z).map M.outputAlphabet.symm)) (S.steps x r+3*(run x r).length+12954107920)) := by
  obtain ⟨W,cost,alphabetW,convertReport⟩ := report app
  refine ⟨PhysicalTapeSequence.machine S.machine W,?_,PhysicalTapeSequence.finiteAlphabet _ _ S.finiteAlphabet alphabetW,?_⟩
  · rw [PhysicalTapeSequence.control]; omega
  intro x r z read
  obtain ⟨first⟩ := S.computes x r
  obtain ⟨second⟩ := convertReport _ _ read
  have result := PhysicalTapeSequence.outputs S.machine W first second
  rwa [show S.steps x r+((run x r).length+12954107916)+2*(run x r).length+4 =
    S.steps x r+3*(run x r).length+12954107920 by omega] at result

theorem solver (app : Encoding Application) (profile : MachineProfile) (bits : ℕ → ℕ)
    (run : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool) (admits : profile.Admits bits run) :
    ∃ (M : TM2ComputableAux (Option Bool) Bool) (steps : (x : List Bool) → (Fin (bits x.length) → Bool) → ℕ),
      controlSize M.tm ≤ profile.control+46674701 ∧ (∀ k, Finite (M.tm.Γ k)) ∧
      (∀ x, ∑ r, steps x r ≤ profile.time.eval x.length * 2^bits x.length) ∧
      ∀ x r z, KeyOracleWitness.read app (run x r) = some z →
        Nonempty (TM2OutputsInTime M.tm ((machineInput x (List.ofFn r)).map M.inputAlphabet.symm)
          (some ((witness z).map M.outputAlphabet.symm)) (steps x r+3*(run x r).length+12954107920)) := by
  obtain ⟨_,S,bound⟩ := admits
  obtain ⟨M,size,finite,converts⟩ := from_certificate app S bound
  exact ⟨M,S.steps,size,finite,S.expected,converts⟩

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleVectorWriter
