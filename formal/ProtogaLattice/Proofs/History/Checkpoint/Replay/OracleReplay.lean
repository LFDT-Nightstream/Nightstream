import ProtogaLattice.Spec.Transcript.FiatShamir.Transcript
import VCVio.OracleComp.QueryTracking.RunLog

/-! # Resuming adaptive byte-oracle provers before the first selected address -/

namespace ProtogaLattice.Exec.IVC.HistoryAddressResume

open OracleSpec OracleComp

abbrev Spec := (Transcript × ℕ) →ₒ List UInt8

def answer (H : Transcript → ℕ → List UInt8) : QueryImpl Spec Id := ⟨fun (tr,n) => H tr n⟩

variable {α : Type} (H : Transcript → ℕ → List UInt8) (select : Transcript → Bool)

def save : OracleComp Spec α → QueryLog Spec × OracleComp Spec α
  | .pure v => ([],pure v)
  | .liftBind q next =>
    if select q.1 = true then ([],.liftBind q next)
    else
      let bs := H q.1 q.2
      let (prior,rest) := save (next bs)
      (⟨q,bs⟩ :: prior,rest)

theorem save_pure (v : α) : save H select (pure v) = ([],pure v) := rfl

theorem save_query (q : Spec.Domain) (next : List UInt8 → OracleComp Spec α) :
    save H select (liftM (Spec.query q) >>= next) =
      if select q.1 = true then ([],liftM (Spec.query q) >>= next)
      else let bs := H q.1 q.2
           let (prior,rest) := save H select (next bs)
           (⟨q,bs⟩ :: prior,rest) := by
  change save H select (.liftBind q next) = _
  rw [save]
  rfl

theorem resume (A : OracleComp Spec α) (G : Transcript → ℕ → List UInt8)
    (agree : ∀ tr n, select tr = false → G tr n = H tr n) :
    let (prior,rest) := save H select A
    evalWithAnswerFn (answer G) rest = evalWithAnswerFn (answer G) A ∧
      runLog (answer G) A = prior ++ runLog (answer G) rest ∧
      prior = (runLog (answer H) A).takeWhile (fun e => !select e.1.1) := by
  induction A using OracleComp.inductionOn with
  | pure v => simp [save_pure]
  | query_bind q next ih =>
    rw [save_query]
    by_cases hit : select q.1 = true
    · simp [hit]
    · have same := agree q.1 q.2 (by simpa using hit)
      obtain ⟨out,log,prior⟩ := ih (H q.1 q.2)
      change evalWithAnswerFn (answer G) (save H select (next (H q.1 q.2))).2 = _ at out
      simp only [hit,runLog_query_bind]
      change _ = evalWithAnswerFn (answer G) (next (G q.1 q.2)) ∧ _ = _ ∧ _ = _
      simpa [answer,same,hit] using And.intro out (And.intro (congrArg (List.cons ⟨q,H q.1 q.2⟩) log) (congrArg (List.cons ⟨q,H q.1 q.2⟩) prior))


variable (lookup : Transcript → Option (List UInt8))

def splice (tr : Transcript) (n : ℕ) :=
  match lookup tr with
  | none => H tr n
  | some bs => (bs ++ (H tr n).drop bs.length).take n

def cachedRead (q : Spec.Domain) := (lookup q.1).any fun bs => decide (q.2 ≤ bs.length)

def handler : QueryImpl Spec (OracleComp Spec) where
  toFun q := match lookup q.1 with
    | none => liftM (Spec.query q)
    | some bs => if q.2 ≤ bs.length then pure (bs.take q.2)
                 else (fun xs => (bs ++ xs.drop bs.length).take q.2) <$> liftM (Spec.query q)

theorem one_read (q : Spec.Domain) :
    evalWithAnswerFn (answer H) (handler lookup q) = splice H lookup q.1 q.2 ∧
      runLog (answer H) (handler lookup q) = if cachedRead lookup q then [] else [⟨q,H q.1 q.2⟩] := by
  cases got : lookup q.1 with
  | none => simp [handler,splice,cachedRead,got,answer]
  | some bs =>
    by_cases short : q.2 ≤ bs.length <;>
      simp [handler,splice,cachedRead,got,short,answer,List.take_append,Nat.sub_eq_zero_of_le]

theorem run_cost (A : OracleComp Spec α) :
    let G := splice H lookup
    evalWithAnswerFn (answer H) (simulateQ (handler lookup) A) = evalWithAnswerFn (answer G) A ∧
      (runLog (answer H) (simulateQ (handler lookup) A)).length =
        ((runLog (answer G) A).filter (fun e => !cachedRead lookup e.1)).length := by
  induction A using OracleComp.inductionOn with
  | pure x => simp
  | query_bind q next ih =>
    let G := splice H lookup
    obtain ⟨value,logged⟩ := one_read H lookup q
    obtain ⟨out,cost⟩ := ih (G q.1 q.2)
    simp only [simulateQ_bind,simulateQ_spec_query,evalWithAnswerFn_bind,runLog_bind,value,logged]
    change _ = evalWithAnswerFn (answer G) (next (G q.1 q.2)) ∧ _ = _
    refine ⟨out,?_⟩
    by_cases small : cachedRead lookup q <;> simp [small,answer,G] at cost ⊢ <;> omega

end ProtogaLattice.Exec.IVC.HistoryAddressResume
