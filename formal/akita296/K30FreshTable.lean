import K30FreshCoupling
import K30FreshHonest

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree

open NightstreamFPrime.Spec.RandomOracle

noncomputable section

variable {Addr Z K Out X : Type} {m n : ℕ}

private def tickets (p : OracleComp Addr Ticket X) (next : X → Tree Addr Z K Out) :
    Tree Addr Z K Out :=
  match p with
  | .done x => next x
  | .query a k => .ticket a fun y => tickets (k y) next

private theorem tickets_bound {p : OracleComp Addr Ticket X} {next : X → Tree Addr Z K Out}
    (bound : p.QueryBound m) (rest : ∀ x, (next x).Bounded n) :
    (tickets p next).Bounded (n + m) := by
  induction bound generalizing n with
  | done x q =>
    suffices ∀ {t : Tree Addr Z K Out} {b}, t.Bounded b → t.Bounded (b + q) from this (rest x)
    intro t b ht
    induction ht with
    | done => exact .done _ _
    | ticket _ _ _ _ ih => rw [Nat.succ_add]; exact .ticket _ _ _ ih
    | extra _ _ _ _ ih => rw [Nat.succ_add]; exact .extra _ _ _ ih
  | query _ _ _ _ ih => exact .ticket _ _ _ fun y => ih y rest

private theorem tickets_eval (p : OracleComp Addr Ticket X) (next : X → Tree Addr Z K Out)
    (h : Addr → Ticket) (view : Z → K) :
    (tickets p next).run h view = (next (p.run h)).run h view ∧
    (tickets p next).queries h view =
      (p.queries h).map Sum.inl ++ (next (p.run h)).queries h view := by
  induction p with
  | done => exact ⟨rfl, rfl⟩
  | query a _ ih =>
    exact ⟨(ih (h a)).1, congrArg (List.cons (Sum.inl a : Addr ⊕ Z)) (ih (h a)).2⟩

private def batch : {m : ℕ} → (Fin m → (X → Tree Addr Z K Out) → Tree Addr Z K Out) →
    ((Fin m → X) → Tree Addr Z K Out) → Tree Addr Z K Out
  | 0, _, next => next Fin.elim0
  | _ + 1, calls, next => calls 0 fun x =>
    batch (fun i => calls i.succ) fun xs => next (Fin.cons x xs)

private theorem batch_bound {calls : Fin m → (X → Tree Addr Z K Out) → Tree Addr Z K Out}
    {next : (Fin m → X) → Tree Addr Z K Out} {q : ℕ}
    (each : ∀ i k b, (∀ x, (k x).Bounded b) → (calls i k).Bounded (b + q))
    (rest : ∀ xs, (next xs).Bounded n) : (batch calls next).Bounded (n + m * q) := by
  induction m with
  | zero => simpa [batch] using rest Fin.elim0
  | succ m ih =>
    rw [batch, Nat.succ_mul, ← Nat.add_assoc]
    exact each _ _ _ fun x => ih (fun i => each i.succ) fun _ => rest _

private theorem batch_eval (calls : Fin m → (X → Tree Addr Z K Out) → Tree Addr Z K Out)
    (next : (Fin m → X) → Tree Addr Z K Out) (h : Addr → Ticket) (view : Z → K)
    (answers : Fin m → X) (logs : Fin m → List (Addr ⊕ Z))
    (each : ∀ i k, (calls i k).run h view = (k (answers i)).run h view ∧
      (calls i k).queries h view = logs i ++ (k (answers i)).queries h view) :
    (batch calls next).run h view = (next answers).run h view ∧
    (batch calls next).queries h view = (List.ofFn logs).flatten ++ (next answers).queries h view := by
  induction m with
  | zero =>
    have eq : (Fin.elim0 : Fin 0 → X) = answers := Subsingleton.elim _ _
    simp [batch, eq]
  | succ m ih =>
    have tail := ih (fun i => calls i.succ) (fun xs => next (Fin.cons (answers 0) xs))
      (Fin.tail answers) (fun i => logs i.succ) (fun i => each i.succ)
    rw [Fin.cons_self_tail] at tail
    rw [batch, (each 0 _).1, (each 0 _).2, List.ofFn_succ, List.flatten_cons, List.append_assoc]
    exact ⟨tail.1, congrArg (logs 0 ++ ·) tail.2⟩

variable {Root Proof : Type} (C : Test Root Proof) (A : Key) (v : Unmix.Vector)
  (f : Receipt Root Proof → Fin n → Z) (g : Receipt Root Proof → (Fin n → K) → Out)

private def readTable (hits : Fin 16 → Option (Fin (2 ^ 25))) : Tree (Point Root Proof) Z K Out :=
  let r : Receipt Root Proof :=
    ⟨C.commit A (encode v), fun i => honestReply C A v (location (i, (hits i).getD 0))⟩
  batch (fun i => extra (f r i)) fun ys => done (g r ys)

def gather : Tree (Point Root Proof) Z K Out :=
  batch (fun i => tickets (Search.scan (trial C A v i))) (readTable C A v f g)

theorem gather_bound : (gather C A v f g).Bounded (2 ^ 29 + n) := by
  rw [Nat.add_comm, show 2 ^ 29 = 16 * 2 ^ 25 by decide]
  refine batch_bound (fun i _ _ => tickets_bound (Search.scan_bound _)) fun hits => ?_
  conv => rhs; rw [show n = 0 + n * 1 by simp]
  unfold readTable
  exact batch_bound (fun _ _ _ rest => .extra _ _ _ rest) fun _ => .done _ _

variable (h : Oracle Root Proof) (view : Z → K)

private theorem gather_eval :
    (gather C A v f g).run h view = g (honest C A v h) (fun i => view (f (honest C A v h) i)) ∧
    (gather C A v f g).queries h view =
      (List.ofFn fun i => ((Search.scan (trial C A v i)).queries h).map Sum.inl).flatten ++
      (List.ofFn (fun i => [Sum.inr (f (honest C A v h) i)])).flatten := by
  let r := honest C A v h
  have reads := batch_eval (Addr := Point Root Proof) (fun i => extra (f r i))
    (fun ys => done (g r ys)) h view (fun i => view (f r i)) (fun i => [Sum.inr (f r i)])
    (fun _ _ => ⟨rfl, rfl⟩)
  have scans := batch_eval (fun i => tickets (Search.scan (trial C A v i)))
    (readTable C A v f g) h view
    (fun i => (Search.scan (trial C A v i)).run h)
    (fun i => ((Search.scan (trial C A v i)).queries h).map Sum.inl)
    (fun _ k => tickets_eval _ k h view)
  refine ⟨scans.1.trans reads.1, scans.2.trans (congrArg (_ ++ ·) (reads.2.trans ?_))⟩
  simp [queries, r]

theorem gather_run :
    (gather C A v f g).run h view = g (honest C A v h) (fun i => view (f (honest C A v h) i)) :=
  (gather_eval C A v f g h view).1

theorem gather_queries (other : Z → K) :
    (gather C A v f g).queries h view = (gather C A v f g).queries h other :=
  (gather_eval C A v f g h view).2.trans (gather_eval C A v f g h other).2.symm

theorem gather_direct :
    ((gather C A v f g).queries h view).filterMap Sum.getLeft? =
      (List.ofFn fun i => (Search.scan (trial C A v i)).queries h).flatten := by
  rw [(gather_eval C A v f g h view).2, List.filterMap_append, List.filterMap_flatten,
    List.filterMap_flatten, List.map_ofFn, List.map_ofFn]
  simp only [Function.comp_def, List.filterMap_map, Sum.getLeft?, List.filterMap_some,
    List.filterMap_cons, List.filterMap_nil]
  simp

theorem gather_length :
    ((gather C A v f g).queries h view).length = Search.probes (trial C A v) h + n := by
  rw [(gather_eval C A v f g h view).2, List.length_append]
  simp only [List.length_flatten, List.map_ofFn, List.sum_ofFn, Function.comp_apply,
    List.length_map, Search.probes, List.length_singleton, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, smul_eq_mul, mul_one]

theorem gather_ticket {p : Point Root Proof}
    (seen : Sum.inl p ∈ (gather C A v f g).queries h view) :
    ∃ i, p ∈ (Search.scan (trial C A v i)).queries h := by
  rw [(gather_eval C A v f g h view).2] at seen
  rcases List.mem_append.mp seen with left | right
  · obtain ⟨l, hl, hp⟩ := List.mem_flatten.mp left
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hl
    exact ⟨i, by simpa using hp⟩
  · obtain ⟨l, hl, hp⟩ := List.mem_flatten.mp right
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hl
    simp at hp

end
end ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.gather
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.gather_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.gather_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.gather_length
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.gather_ticket
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.gather_queries
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.gather_direct
