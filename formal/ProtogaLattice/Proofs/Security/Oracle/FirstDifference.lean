import ProtogaLattice.Proofs.Security.Oracle.Trace

/-! # The first differing answer in two adaptive oracle runs -/

namespace ProtogaLattice.RoK.OracleComp

variable {T F α : Type*} {A : OracleComp T F α} {O P : T → F}

private theorem trace_split_of_run_ne (hne : A.run O ≠ A.run P) :
    ∃ pre t left right, A.trace O = pre ++ (t, O t) :: left ∧
      A.trace P = pre ++ (t, P t) :: right ∧ O t ≠ P t := by
  induction A with
  | pure a => exact absurd rfl hne
  | query q k ih =>
    by_cases hq : O q = P q
    · simp only [run, hq] at hne
      obtain ⟨pre, t, left, right, hO, hP, ht⟩ := ih (P q) hne
      refine ⟨(q, P q) :: pre, t, left, right, ?_, ?_, ht⟩
      · rw [trace, hq, hO, List.cons_append]
      · rw [trace, hP, List.cons_append]
    · exact ⟨[], q, (k (O q)).trace O, (k (P q)).trace P, rfl, rfl, hq⟩

private theorem fresh_answer {pre rest : List (T × F)} {t : T}
    (htrace : A.trace O = pre ++ rest) (ht : t ∉ pre.map Prod.fst)
    (hinj : Function.Injective O) : O t ∉ pre.map Prod.snd := by
  intro h
  obtain ⟨e, he, heq⟩ := List.mem_map.mp h
  have hm : e ∈ A.trace O := htrace.symm ▸ List.mem_append_left _ he
  exact ht (List.mem_map.mpr ⟨e, he, hinj ((eq_of_mem_trace hm).symm.trans heq)⟩)

theorem first_difference (hne : A.run O ≠ A.run P) :
    ∃ pre t left right, A.trace O = pre ++ (t, O t) :: left ∧
      A.trace P = pre ++ (t, P t) :: right ∧ O t ≠ P t ∧ t ∉ pre.map Prod.fst ∧
      (Function.Injective O → O t ∉ pre.map Prod.snd) ∧
      (Function.Injective P → P t ∉ pre.map Prod.snd) := by
  obtain ⟨pre, t, left, right, hO, hP, ht⟩ := trace_split_of_run_ne hne
  have hfresh : t ∉ pre.map Prod.fst := by
    intro h
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp h
    have ho : e ∈ A.trace O := hO.symm ▸ List.mem_append_left _ he
    have hp : e ∈ A.trace P := hP.symm ▸ List.mem_append_left _ he
    exact ht ((eq_of_mem_trace ho).symm.trans (eq_of_mem_trace hp))
  exact ⟨pre, t, left, right, hO, hP, ht, hfresh, fresh_answer hO hfresh, fresh_answer hP hfresh⟩

end ProtogaLattice.RoK.OracleComp
