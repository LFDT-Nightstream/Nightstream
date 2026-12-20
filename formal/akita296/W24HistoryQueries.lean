import W24ShortRun

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Digest.Run

variable {K R M D A : Type} {n q h : ℕ}

def collect : {n : ℕ} → (Fin n → Run K R M D A) → Run K R M D (Fin n → A)
  | 0, _ => .done Fin.elim0
  | _ + 1, p => (p 0).follow fun a =>
      (collect (fun i => p i.succ)).follow fun tail => .done (Fin.cons a tail)

variable (p : Fin n → Run K R M D A) (fs : K → R) (hash : M → D)

theorem eval_collect :
    (collect p).eval fs hash = fun i => (p i).eval fs hash := by
  induction n with
  | zero => exact funext fun i => Fin.elim0 i
  | succ n ih =>
    rw [collect, eval_follow, eval_follow, ih]
    funext i
    cases i using Fin.cases <;> rfl

theorem trace_collect :
    (collect p).trace fs hash = (List.ofFn fun i => (p i).trace fs hash).flatten := by
  induction n with
  | zero => simp [collect, trace]
  | succ n ih =>
    rw [collect, trace_follow, trace_follow, ih, List.ofFn_succ]
    simp only [trace, List.append_nil, List.flatten_cons]

theorem trace_mem (i : Fin n) {key : K ⊕ M} (mem : key ∈ (p i).trace fs hash) :
    key ∈ (collect p).trace fs hash := by
  rw [trace_collect]
  exact List.mem_flatten.mpr ⟨_, List.mem_ofFn.mpr ⟨i, rfl⟩, mem⟩

theorem Bound.collect {p : Fin n → Run K R M D A} (lim : ∀ i, (p i).Bound q h) :
    (Run.collect p).Bound (n * q) (n * h) := by
  induction n with
  | zero => rw [Run.collect]; exact .done _ _ _
  | succ n ih =>
    rw [Run.collect, Nat.succ_mul, Nat.succ_mul, Nat.add_comm _ q, Nat.add_comm _ h]
    refine (lim 0).follow fun _ => ?_
    exact Bound.follow (r := 0) (s := 0)
      (ih (p := fun i => p i.succ) (fun i => lim i.succ)) (fun _ => .done _ _ _)

end NightstreamFPrime.Spec.Compression.Akita.Digest.Run

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.eval_collect
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.trace_collect
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.trace_mem
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.Bound.collect
