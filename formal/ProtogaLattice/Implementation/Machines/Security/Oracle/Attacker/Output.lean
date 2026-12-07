import ProtogaLattice.Implementation.Machines.Security.Oracle.Attacker.BytePlanes
/-! # Exporting a simulated machine's output bits from a distinguishing byte plane -/

namespace ProtogaLattice.Exec.IVC.LaneCost.AttackerOutput
open Turing AttackerBytePlanes
variable (M : TM2ComputableAux (Option Bool) Bool) (finite : ∀ k, Finite (M.tm.Γ k))
private noncomputable abbrev word (b : Bool) := encoding M.tm finite M.tm.k₁ (some (M.outputAlphabet.symm b))
theorem distinguishes : ∃ i, word M finite false i ≠ word M finite true i := by
  by_contra! same
  have h := (encoding M.tm finite M.tm.k₁).injective (funext same)
  have bad := M.outputAlphabet.symm.injective (Option.some.inj h)
  contradiction
noncomputable def index := Classical.choose (distinguishes M finite)
noncomputable def decode (x : UInt8) := x == byte (word M finite true (index M finite))
theorem projection (st : ∀ k, List (M.tm.Γ k)) :
    ((bank (encoding M.tm finite) st) (some (M.tm.k₁,index M finite))).map (decode M finite) =
      (st M.tm.k₁).map M.outputAlphabet := by
  simp only [bank,List.map_map]
  apply List.map_congr_left
  intro x _
  obtain ⟨b,rfl⟩ := M.outputAlphabet.symm.surjective x
  have ne : word M finite false (index M finite) ≠ word M finite true (index M finite) :=
    Classical.choose_spec (distinguishes M finite)
  change (byte (word M finite b (index M finite)) == byte (word M finite true (index M finite))) = _
  rw [M.outputAlphabet.apply_symm_apply]
  cases b
  · cases h : word M finite false (index M finite) <;> cases t : word M finite true (index M finite) <;> simp_all [byte]
  · simp
open AdaptiveFoldGame.BitByteCall (extend)
variable {K L V : Type} [DecidableEq K] {w : ℕ}

def collect (slot : Bank K w) (i : Fin w) (bit : UInt8 → Bool) (collecting reversing : L) : Code K L V w :=
  .peek (.inl slot) (fun v head => (v.1,fun _ => head.isSome))
    (.branch (fun v => v.2 i)
      (.pop (.inl slot) (fun v head => (v.1,fun _ => bit (head.getD 0)))
        (.push (.inr .scratch) (fun v => v.2 i) (.goto (fun _ => collecting))))
      (.goto (fun _ => reversing)))

def flush (i : Fin w) (reversing : L) : Code K L V w :=
  .peek (.inr .scratch) (fun v head => (v.1,fun _ => head.isSome))
    (.branch (fun v => v.2 i)
      (.pop (.inr .scratch) (fun v head => (v.1,fun _ => head.getD false))
        (.push (.inr .result) (fun v => v.2 i) (.goto (fun _ => reversing))))
      .halt)

private theorem setBank (s : Bank K w → List UInt8) (slot : Bank K w) (xs a b c) :
    Function.update (extend s a b c) (.inl slot) xs = extend (Function.update s slot xs) a b c := by
  funext j
  rcases j with j | p
  · by_cases h : j=slot
    · subst j; simp [extend]
    · simp [extend,Function.update_of_ne h,Function.update_of_ne (show Sum.inl j ≠ (Sum.inl slot : AdaptiveFoldGame.BitByteCall.Stack _) from fun e => h (Sum.inl.inj e))]
  · cases p <;> rfl

abbrev advance (machine : L → Code K L V w) := flip Option.bind (TM2.step machine)

theorem flush_run (machine : L → Code K L V w) (i : Fin w) (label : L) (code : machine label = flush i label)
    (xs : List Bool) (s : Bank K w → List UInt8) (a out) (v : V) (old : Word w) :
    (advance machine)^[xs.length+1] (some ⟨some label,(v,old),extend s a xs out⟩) =
      some ⟨none,(v,blank),extend s a [] (xs.reverse++out)⟩ := by
  induction xs generalizing old out with
  | nil => simp [advance,flip,TM2.step,code,flush,TM2.stepAux,extend]; rfl
  | cons x xs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    simpa [advance,flip,TM2.step,code,flush,TM2.stepAux,extend,setScratch,setResult,List.append_assoc] using
      ih (x::out) (fun _ => x)

theorem collect_run (machine : L → Code K L V w) (slot : Bank K w) (i : Fin w) (bit : UInt8 → Bool)
    (scan emit : L) (code : machine scan = collect slot i bit scan emit)
    (xs : List UInt8) (s : Bank K w → List UInt8) (a scratch out) (v : V) (old : Word w) :
    (advance machine)^[xs.length+1] (some ⟨some scan,(v,old),extend (Function.update s slot xs) a scratch out⟩) =
      some ⟨some emit,(v,blank),extend (Function.update s slot []) a ((xs.map bit).reverse++scratch) out⟩ := by
  induction xs generalizing old scratch with
  | nil => simp [advance,flip,TM2.step,code,collect,TM2.stepAux,extend]; rfl
  | cons x xs ih =>
    rw [List.length_cons,Function.iterate_succ_apply]
    simpa [advance,flip,TM2.step,code,collect,TM2.stepAux,extend,setBank,setScratch,List.append_assoc] using
      ih (bit x::scratch) (fun _ => bit x)

theorem export_run {L : Type} (machine : L → Code M.tm.K L M.tm.σ (planeWidth M.tm))
    (scan emit : L)
    (reader : machine scan = collect (some (M.tm.k₁,index M finite)) (index M finite) (decode M finite) scan emit)
    (writer : machine emit = flush (index M finite) emit)
    (st : ∀ k, List (M.tm.Γ k)) (v : M.tm.σ) (old : Word (planeWidth M.tm)) :
    let slot := some (M.tm.k₁,index M finite)
    let s := bank (encoding M.tm finite) st
    let xs := st M.tm.k₁
    (advance machine)^[2*xs.length+2] (some ⟨some scan,(v,old),extend s [] [] []⟩) =
      some ⟨none,(v,blank),extend (Function.update s slot []) [] [] (xs.map M.outputAlphabet)⟩ := by
  dsimp only
  let s := bank (encoding M.tm finite) st
  let slot := some (M.tm.k₁,index M finite)
  have size : (s slot).length = (st M.tm.k₁).length := List.length_map ..
  have first := collect_run machine slot (index M finite) (decode M finite) scan emit reader (s slot) s [] [] [] v old
  rw [size,Function.update_eq_self,List.append_nil,projection] at first
  have second := flush_run machine (index M finite) emit writer ((st M.tm.k₁).map M.outputAlphabet).reverse
    (Function.update s slot []) [] [] v blank
  simp only [List.length_reverse,List.length_map,List.reverse_reverse,List.append_nil] at second
  rw [show 2*(st M.tm.k₁).length+2 = ((st M.tm.k₁).length+1) + ((st M.tm.k₁).length+1) by omega,
    Function.iterate_add_apply,first]
  exact second

end ProtogaLattice.Exec.IVC.LaneCost.AttackerOutput
