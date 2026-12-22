import tests.Research.SingleRefresh.Decider
namespace ProtogaLattice.Research.SingleRefresh.Certificate
open ProtogaLattice.Protocols.IVC ProtogaLattice.Params ProtogaLattice.Protocols
  ProtogaLattice.Relations ProtogaLattice.Math Finset Polynomial
open scoped Matrix
set_option maxRecDepth 6500
set_option maxHeartbeats 1200000
noncomputable section

/-! # Counting interval reads for a verified history with a terminal tail -/

variable {T : Types} {View Cert : Type} (S : Scheme T) (z₀ : T.State)
  (state : Cert → T.State) (verified : ℕ → Cert → Prop)
  (readBlock : View → Cert → Option (Cert × List T.Witness))

def walk (v : View) : ℕ → Cert → List T.Witness → Option (List T.Witness) × ℕ
  | 0, _, tail => (some tail, 0)
  | n+1, last, tail =>
    match readBlock v last with
    | none => (none, 1)
    | some (prev, xs) =>
      let w := walk v n prev (xs ++ tail)
      (w.1, w.2 + 1)

theorem calls (v : View) (n : ℕ) (last : Cert) (tail : List T.Witness) :
    (walk readBlock v n last tail).2 ≤ n := by
  induction n generalizing last tail with
  | zero => exact le_rfl
  | succ n ih =>
    rw [walk]
    split
    · exact Nat.succ_le_succ (Nat.zero_le n)
    · exact Nat.succ_le_succ (ih _ _)

theorem splice (z : T.State) (xs ys : List T.Witness)
    (front : S.ValidRun z xs) (back : S.ValidRun (xs.foldl S.step z) ys) :
    S.ValidRun z (xs ++ ys) := by
  induction xs generalizing z with
  | nil => exact back
  | cons a xs ih => exact ⟨front.1, ih _ front.2 back⟩

def Local (v : View) : Prop :=
  ∀ n last, verified (n+1) last → ∃ prev rows,
    readBlock v last = some (prev, rows) ∧ verified n prev ∧
    rows.length = 64 ∧ S.ValidRun (state prev) rows ∧
    rows.foldl S.step (state prev) = state last

theorem chain (v : View) (genesis : ∀ c, verified 0 c → state c = z₀)
    (localOK : Local S state verified readBlock v)
    (n : ℕ) (last : Cert) (ok : verified n last) (tail : List T.Witness) :
    ∃ rows, walk readBlock v n last tail = (some (rows ++ tail), n) ∧
      rows.length = 64*n ∧ S.ValidRun z₀ rows ∧ rows.foldl S.step z₀ = state last := by
  induction n generalizing last tail with
  | zero => exact ⟨[], rfl, rfl, trivial, (genesis last ok).symm⟩
  | succ n ih =>
    obtain ⟨c,xs,hc,prev,sz,valid,advance⟩ := localOK n last ok
    obtain ⟨rows,walked,len,prior,reached⟩ := ih c prev (xs ++ tail)
    refine ⟨rows ++ xs, ?_, ?_, splice S _ _ _ prior ?_, ?_⟩
    · rw [walk,hc]
      simp only [walked,List.append_assoc]
    · rw [List.length_append,len,sz]; omega
    · rwa [reached]
    · rw [List.foldl_append,reached,advance]

def extract (finish : View → Cert → Option (Cert × List T.Witness))
    (v : View) (n : ℕ) (claim : Cert) :=
  match finish v claim with
  | none => (none, 1)
  | some (last, tail) =>
    let w := walk readBlock v n last tail
    (w.1,w.2+1)

theorem throughFinal (finish : View → Cert → Option (Cert × List T.Witness))
    (v : View) (genesis : ∀ c, verified 0 c → state c = z₀)
    (localOK : Local S state verified readBlock v)
    (n k : ℕ) (claim : Cert) (target : T.State)
    (closed : ∃ last tail, finish v claim = some (last,tail) ∧ verified n last ∧
      tail.length = k ∧ 0 < k ∧ k ≤ 64 ∧ S.ValidRun (state last) tail ∧
      tail.foldl S.step (state last) = target) :
    ∃ ws, extract readBlock finish v n claim = (some ws,n+1) ∧
      ws.length = 64*n+k ∧ (ws.length-1)/64 = n ∧
      S.ValidRun z₀ ws ∧ ws.foldl S.step z₀ = target := by
  obtain ⟨last,tail,opened,ok,len,hlo,hhi,tp,te⟩ := closed
  obtain ⟨rows,done,sz,prior,e⟩ := chain S z₀ state verified readBlock v genesis localOK n last ok tail
  refine ⟨rows ++ tail, ?_, ?_, ?_, splice S _ _ _ prior ?_, ?_⟩
  · rw [extract,opened]; simp only [done]
  · rw [List.length_append,sz,len]
  · rw [List.length_append,sz,len]; omega
  · rwa [e]
  · rw [List.foldl_append,e,te]
end
end ProtogaLattice.Research.SingleRefresh.Certificate
