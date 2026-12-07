import ProtogaLattice.Proofs.Security.Oracle.Keys.KeyOracleProgramming
import ProtogaLattice.Proofs.Transcript.Duplex.RateSwap

/-! # Answering DR-011 programmed word queries from a supplied matrix

DR-011 encodes the row in four little-endian bytes and the column in eight.
-/

namespace ProtogaLattice.Exec.IdealDR011.KeyOracleSimulator

open KeyOracleGame KeyOracleProgramming OracleComp

def indices (s : SetupSeed) (x : OracleInput) : Entry :=
  let tail := (List.ofFn x).drop (setupId.toUTF8.toList ++ List.ofFn s).length
  (Fin.ofNat _ (wordValue (tail.take 4)),Fin.ofNat _ (wordValue (tail.drop 4)))

def decode (s : SetupSeed) (x : OracleInput) : Option Entry :=
  let e := indices s x
  if query s e = List.ofFn x then some e else none

theorem indices_entry (s : SetupSeed) (e : Entry) : indices s (oracleInput s e) = e := by
  unfold indices
  rw [oracleInput_bytes,query,keyInput,List.append_assoc (setupId.toUTF8.toList ++ List.ofFn s),List.drop_left]
  dsimp only
  rw [List.take_left' (length_wordBytes 4 _),List.drop_left' (length_wordBytes 4 _),wordValue_wordBytes,wordValue_wordBytes]
  have row := e.1.isLt
  have col := e.2.isLt
  simp only [Nat.mod_eq_of_lt (show e.1.val < 256^4 by omega),Nat.mod_eq_of_lt (show e.2.val < 256^8 by omega),
    Fin.ofNat, Nat.mod_eq_of_lt row,Nat.mod_eq_of_lt col]

theorem decode_entry (s : SetupSeed) (x : OracleInput) (e : Entry) :
    decode s x = some e ↔ oracleInput s e = x := by
  constructor
  · intro ok
    simp only [decode] at ok
    split at ok
    next equal =>
      cases Option.some.inj ok
      apply List.ofFn_injective
      exact (oracleInput_bytes ..).trans equal
    next => contradiction
  · rintro rfl
    simp only [decode,indices_entry,oracleInput_bytes,ite_true]

def replaceWords (raw : Stream) (v : Coefficients) : Stream :=
  if h : 64 ≤ (accepted (rejected raw)).length then
    fun i => match RoK.RateSwap.locate (selected _ h) i with
      | some j => liftCoeff (v j)
      | none => raw i
  else raw

theorem replace_eq (raw : Stream) (v : Coefficients) : replaceWords raw v = swapStream raw v := by
  funext i
  by_cases h : 64 ≤ (accepted (rejected raw)).length
  · by_cases hit : ∃ j, selected (rejected raw) h j = i
    · obtain ⟨j,rfl⟩ := hit
      rw [swap_selected _ _ h j]
      simp [replaceWords,h,RoK.RateSwap.present _ (selected _ h).injective]
    · rw [swap_unselected raw v h i hit]
      simp [replaceWords,h,RoK.RateSwap.absent _ _ (fun j eq => hit ⟨j,eq⟩)]
  · simp [replaceWords,swapStream,h]

abbrev Sources := Words + Entries

def simulator (s : SetupSeed) : QueryImpl Words (OracleComp Sources) :=
  ⟨fun x => do
    let raw ← liftM (Sources.query (.inl x))
    match decode s x with
    | none => pure raw
    | some e =>
      let v ← liftM (Sources.query (.inr e))
      pure (replaceWords raw v)⟩

def answers (table : Table) (key : KeyCoefficients) : QueryImpl Sources Id :=
  (⟨table⟩ : QueryImpl Words Id) + (⟨key⟩ : QueryImpl Entries Id)

attribute [local irreducible] setupId oracleInput replaceWords decode

theorem reply (s : SetupSeed) (table : Table) (key : KeyCoefficients) (x : OracleInput) :
    evalWithAnswerFn (answers table key) (simulator s x) = embed table s key x := by
  unfold simulator
  simp only [evalWithAnswerFn_bind,evalWithAnswerFn_liftM_query,answers,QueryImpl.add_apply_inl]
  cases d : decode s x with
  | none =>
    have miss : ¬ ∃ e, oracleInput s e = x := by
      rintro ⟨e,h⟩
      rw [(decode_entry ..).mpr h] at d
      contradiction
    simp only [evalWithAnswerFn_pure,embed,program,dite_eq_right miss]
  | some e =>
    have eqn := (decode_entry ..).mp d
    subst x
    simp only [evalWithAnswerFn_bind,evalWithAnswerFn_liftM_query,QueryImpl.add_apply_inr,evalWithAnswerFn_pure,
      replace_eq,embed_at,swapEntry]

attribute [local irreducible] embed

theorem answers_eq (s : SetupSeed) (table : Table) (key : KeyCoefficients) :
    (⟨fun t => evalWithAnswerFn (answers table key) (simulator s t)⟩ : QueryImpl Words Id) =
      ⟨embed table s key⟩ := by
  apply QueryImpl.ext
  intro x
  exact reply s table key x

theorem simulation {α : Type} (s : SetupSeed) (table : Table) (key : KeyCoefficients) (solver : OracleComp Words α) :
    evalWithAnswerFn (answers table key) (simulateQ (simulator s) solver) =
      evalWithAnswerFn ⟨embed table s key⟩ solver := by
  rw [evalWithAnswerFn_simulateQ]
  apply congrArg (fun impl : QueryImpl Words Id => evalWithAnswerFn impl solver)
  exact answers_eq s table key

theorem reply_queries (s : SetupSeed) (table : Table) (key : KeyCoefficients) (x : OracleInput) :
    (runLog (answers table key) (simulator s x)).length = 1 + (decode s x).toList.length := by
  unfold simulator
  rw [runLog_query_bind]
  cases d : decode s x <;> simp only [runLog_pure,runLog_query_bind,List.length_cons,List.length_nil,
    Option.toList_none,Option.toList_some]

theorem query_count {α : Type} (s : SetupSeed) (table : Table) (key : KeyCoefficients) (solver : OracleComp Words α) :
    let trace := runLog ⟨embed table s key⟩ solver
    (runLog (answers table key) (simulateQ (simulator s) solver)).length =
      trace.length + trace.countP (fun request => (decode s request.1).isSome) := by
  rw [runLog_simulateQ,answers_eq]
  induction runLog ⟨embed table s key⟩ solver with
  | nil => rfl
  | cons q qs ih =>
    simp only [List.flatMap_cons,List.length_append,List.length_cons,List.countP_cons,reply_queries]
    cases decode s q.1 <;> simp_all <;> omega

theorem queries {α : Type} (s : SetupSeed) (table : Table) (key : KeyCoefficients) (solver : OracleComp Words α) :
    (runLog (answers table key) (simulateQ (simulator s) solver)).length ≤
      2 * (runLog ⟨embed table s key⟩ solver).length := by
  rw [query_count]
  have le := List.countP_le_length (l := runLog ⟨embed table s key⟩ solver) (p := fun request => (decode s request.1).isSome)
  omega

theorem costs {α : Type} (s : SetupSeed) (table : Table) (key : KeyCoefficients) (solver : OracleComp Words α) :
    evalWithAnswerFn (answers table key) (simulateQ (simulator s) solver) =
      evalWithAnswerFn ⟨embed table s key⟩ solver ∧
    (runLog (answers table key) (simulateQ (simulator s) solver)).length ≤
      2 * (runLog ⟨embed table s key⟩ solver).length :=
  ⟨simulation s table key solver,queries s table key solver⟩

end ProtogaLattice.Exec.IdealDR011.KeyOracleSimulator
