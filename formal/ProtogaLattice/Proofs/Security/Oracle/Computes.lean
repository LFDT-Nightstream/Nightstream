import ProtogaLattice.Proofs.Transcript.HashTree.Root
import ProtogaLattice.Proofs.Transcript.Duplex.PermOracle
import ProtogaLattice.Proofs.Security.Oracle.Trace

/-!
# Functions of an oracle that a computation of bounded queries computes

A prover written as a function of the oracle `O` reads `O` at points that depend on earlier
answers. `Computes n f` says that some `OracleComp` of at most `n` queries returns `f O` on every
oracle `O`. The computation is shown to exist; it is not written out.

* `Computes`, `Computes.const`, `Computes.of`, `Computes.mono`, `Computes.congr`: the definition
  and its first facts.
* `Computes.bind`, `Computes.map`, `Computes.pair`, `Computes.pi`: a value and then a function
  of it and of the oracle, a function of a value, two values, and finitely many values.
* `Computes.reads`: a function computed within `n` queries is determined by at most `n` points
  of each oracle.
* `Computes.forward`: **a function of a permutation that is computed within `n` calls is the
  run of a computation of at most `n` forward queries to the permutation.**
-/

namespace ProtogaLattice.RoK.OracleComp

variable {T F α β : Type}

/-- **A function of the oracle is computed within `n` queries**: a computation of at most `n`
queries returns `f O` on every oracle `O`. -/
def Computes (n : ℕ) (f : (T → F) → α) : Prop :=
  ∃ A : OracleComp T F α, A.QueryBound n ∧ ∀ O, A.run O = f O

namespace Computes

theorem const (a : α) : Computes (T := T) (F := F) 0 fun _ => a :=
  ⟨.pure a, .pure a 0, fun _ => rfl⟩

theorem of {n : ℕ} (A : OracleComp T F α) (hA : A.QueryBound n) : Computes n A.run :=
  ⟨A, hA, fun _ => rfl⟩

theorem mono {n n' : ℕ} {f : (T → F) → α} (h : Computes n f) (hle : n ≤ n') : Computes n' f :=
  let ⟨A, hA, e⟩ := h
  ⟨A, hA.mono hle, e⟩

theorem congr {n : ℕ} {f g : (T → F) → α} (h : Computes n f) (e : ∀ O, f O = g O) :
    Computes n g :=
  let ⟨A, hA, e'⟩ := h
  ⟨A, hA, fun O => (e' O).trans (e O)⟩

/-- A value within `n` queries, then a function of it and of the oracle within `m`. -/
theorem bind {n m : ℕ} {f : (T → F) → α} {g : α → (T → F) → β} (hf : Computes n f)
    (hg : ∀ a, Computes m (g a)) : Computes (n + m) fun O => g (f O) O := by
  obtain ⟨A, hA, eA⟩ := hf
  choose B hB eB using hg
  exact ⟨A.bind B, hA.bind (Ensures.of_forall (fun _ => trivial) A) fun a (_ : True) => hB a,
    fun O => by rw [run_bind, eA, eB]⟩

theorem map {n : ℕ} {f : (T → F) → α} (h : Computes n f) (φ : α → β) :
    Computes n fun O => φ (f O) :=
  (h.bind fun a => const (φ a)).mono (Nat.le_refl _)

theorem pair {n m : ℕ} {f : (T → F) → α} {g : (T → F) → β} (hf : Computes n f)
    (hg : Computes m g) : Computes (n + m) fun O => (f O, g O) :=
  hf.bind fun a => hg.map (Prod.mk a)

/-- Finitely many values, each within `n` queries. -/
theorem pi {n k : ℕ} {f : Fin k → (T → F) → α} (h : ∀ i, Computes n (f i)) :
    Computes (k * n) fun O i => f i O := by
  choose A hA eA using h
  exact ⟨collect k A, queryBound_collect k A hA, fun O => by
    rw [run_collect]
    funext i
    exact eA i O⟩

/-- **A function of a permutation computed within `n` calls is the run of a computation of at
most `n` forward queries** to the permutation, which makes no backward query. -/
theorem forward {S : Type} {n : ℕ} {f : (S → S) → α} (h : Computes n f) :
    ∃ A : OracleComp (PermQuery S) S α, A.QueryBound n ∧
      ∀ σ : Equiv.Perm S, A.run (PermQuery.answer σ) = f σ := by
  obtain ⟨A, hA, e⟩ := h
  exact ⟨A.mapQuery Sum.inl, hA.mapQuery Sum.inl, fun σ => by
    rw [run_mapQuery, ← e]
    rfl⟩

/-- **A function computed within `n` queries reads at most `n` points of each oracle**: for
every oracle `O` there are at most `n` points such that the function has the same value on
every oracle that agrees with `O` there. A function that no `n` points of some oracle determine
is therefore not computed within `n` queries. -/
theorem reads {n : ℕ} {f : (T → F) → α} (h : Computes n f) (O : T → F) :
    ∃ S : List T, S.length ≤ n ∧ ∀ O' : T → F, (∀ t ∈ S, O' t = O t) → f O' = f O := by
  obtain ⟨A, hA, e⟩ := h
  suffices hS : ∃ S : List T, S.length ≤ n ∧ ∀ O' : T → F, (∀ t ∈ S, O' t = O t) →
      A.run O' = A.run O by
    obtain ⟨S, hlen, hrun⟩ := hS
    exact ⟨S, hlen, fun O' hO' => by rw [← e, ← e, hrun O' hO']⟩
  clear e
  induction hA with
  | pure a Q => exact ⟨[], Nat.zero_le _, fun _ _ => rfl⟩
  | @query t k Q _ ih =>
    obtain ⟨S, hlen, hrun⟩ := ih (O t)
    refine ⟨t :: S, Nat.succ_le_succ hlen, fun O' hO' => ?_⟩
    show (k (O' t)).run O' = (k (O t)).run O
    rw [hO' t (List.mem_cons_self ..)]
    exact hrun O' fun u hu => hO' u (List.mem_cons_of_mem _ hu)

end Computes

end ProtogaLattice.RoK.OracleComp
