import ProtogaLattice.Proofs.Security.Oracle.Computes

/-!
# A computed function whose computation also makes chosen calls

`Computes n f` gives a computation of `f` and says nothing of the queries on its runs. For a
list of values that is computed with `f`, the computation here returns `f O` and then runs a
given computation on each value of the list, so its trace on `O` holds the calls of each. An
extractor that reads a trace finds there what those computations ask.

* `runEach`, `queryBound_runEach`, `mem_trace_runEach`: a computation on each of the first `k`
  values of a list, in turn.
* `Computes.warm`: **a function computed within `n` queries with a list of at most `k` values
  is the run of a computation of at most `n + k m` queries whose trace holds the calls of a
  computation of at most `m` queries on each value.**
* `Computes.warm_forward`: the same for a function of a permutation, with forward queries.
-/

namespace ProtogaLattice.RoK.OracleComp

variable {T F α β γ : Type}

/-- The computation `W` on each of the first `k` values of a list, in turn. -/
def runEach (W : β → OracleComp T F γ) : ℕ → List β → OracleComp T F Unit
  | 0, _ => .pure ()
  | _ + 1, [] => .pure ()
  | k + 1, b :: l => (W b).bind fun _ => runEach W k l

theorem queryBound_runEach {W : β → OracleComp T F γ} {m : ℕ} (hW : ∀ b, (W b).QueryBound m) :
    ∀ (k : ℕ) (l : List β), (runEach W k l).QueryBound (k * m)
  | 0, _ => .pure () _
  | _ + 1, [] => .pure () _
  | k + 1, b :: l =>
    ((hW b).bind (Ensures.of_forall (fun _ => trivial) _) fun _ (_ : True) =>
      queryBound_runEach hW k l).mono (by rw [Nat.succ_mul]; omega)

/-- On a list of at most `k` values the trace holds the calls of `W` on each. -/
theorem mem_trace_runEach (W : β → OracleComp T F γ) (O : T → F) :
    ∀ (k : ℕ) (l : List β), l.length ≤ k → ∀ b ∈ l, ∀ p ∈ (W b).trace O,
      p ∈ (runEach W k l).trace O
  | 0, [], _, _, hb, _, _ => absurd hb List.not_mem_nil
  | _ + 1, [], _, _, hb, _, _ => absurd hb List.not_mem_nil
  | 0, _ :: _, hl, _, _, _, _ => absurd hl (by simp)
  | k + 1, a :: l, hl, b, hb, p, hp => by
    rw [runEach, trace_bind]
    rcases List.mem_cons.mp hb with rfl | hb
    · exact List.mem_append_left _ hp
    · exact List.mem_append_right _
        (mem_trace_runEach W O k l (by simpa using hl) b hb p hp)

namespace Computes

/-- **A function computed with a list of values, by a computation that then runs `W` on each
value.** If `f` and a list `g` of at most `k` values are computed within `n` queries and `W`
asks at most `m` queries on every value, a computation of at most `n + k m` queries returns
`f O` on every oracle `O`, and its trace on `O` holds the calls of `W` on each value of
`g O`. -/
theorem warm {n m k : ℕ} {f : (T → F) → α} {g : (T → F) → List β}
    (h : Computes n fun O => (f O, g O)) (hk : ∀ O, (g O).length ≤ k)
    (W : β → OracleComp T F γ) (hW : ∀ b, (W b).QueryBound m) :
    ∃ A : OracleComp T F α, A.QueryBound (n + k * m) ∧
      ∀ O, A.run O = f O ∧ ∀ b ∈ g O, ∀ p ∈ (W b).trace O, p ∈ A.trace O := by
  obtain ⟨A, hA, e⟩ := h
  refine ⟨A.bind fun a => (runEach W k a.2).bind fun _ => .pure a.1,
    hA.bind (Ensures.of_forall (fun _ => trivial) A) fun a (_ : True) =>
      ((queryBound_runEach hW k a.2).bind (Ensures.of_forall (fun _ => trivial) _)
        fun _ (_ : True) => QueryBound.pure a.1 0).mono (Nat.le_refl _),
    fun O => ⟨by simp [run_bind, e], fun b hb p hp => ?_⟩⟩
  rw [trace_bind, trace_bind, e]
  exact List.mem_append_right _ (List.mem_append_left _
    (mem_trace_runEach W O k (g O) (hk O) b hb p hp))

/-- **`warm` for a function of a permutation**: the computation asks forward queries alone, and
its trace on a permutation `σ` holds, as forward queries, the calls of `W` on each value of
`g σ`. -/
theorem warm_forward {S : Type} {n m k : ℕ} {f : (S → S) → α} {g : (S → S) → List β}
    (h : Computes n fun O => (f O, g O)) (hk : ∀ O, (g O).length ≤ k)
    (W : β → OracleComp S S γ) (hW : ∀ b, (W b).QueryBound m) :
    ∃ A : OracleComp (PermQuery S) S α, A.QueryBound (n + k * m) ∧
      ∀ σ : Equiv.Perm S, A.run (PermQuery.answer σ) = f σ ∧
        ∀ b ∈ g σ, ∀ p ∈ (W b).trace σ,
          ((Sum.inl p.1, p.2) : PermQuery S × S) ∈ A.trace (PermQuery.answer σ) := by
  obtain ⟨A, hA, e⟩ := warm h hk W hW
  refine ⟨A.mapQuery Sum.inl, hA.mapQuery Sum.inl, fun σ => ⟨?_, fun b hb p hp => ?_⟩⟩
  · rw [run_mapQuery, ← (e σ).1]
    rfl
  · rw [trace_mapQuery]
    exact List.mem_map.mpr ⟨p, (e σ).2 b hb p hp, rfl⟩

end Computes

end ProtogaLattice.RoK.OracleComp
