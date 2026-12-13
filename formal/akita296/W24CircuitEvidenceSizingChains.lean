import W24CircuitEvidence

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template

open Exec.Memory Exec.Memory.MemoryApp Protocols.Memory

private def LinearBits (xs : List Expr) := ∀ e ∈ xs, products e = 0

private theorem chunkFrom_zero {xs : List Expr} (h : LinearBits xs) (a : Expr)
    (ha : products a = 0) (start : ℕ) : products (Expr.chunkFrom a start xs) = 0 := by
  induction xs generalizing a start with
  | nil => exact ha
  | cons e xs ih =>
    rw [Expr.chunkFrom]
    refine ih (fun x hx => h x (List.mem_cons_of_mem _ hx)) _ ?_ _
    change products a + products e = 0
    rw [ha, h _ List.mem_cons_self]

private theorem chunk_zero {xs : List Expr} (h : LinearBits xs) : products (Expr.chunk xs) = 0 := by
  cases xs with
  | nil => rfl
  | cons e xs =>
    exact chunkFrom_zero (fun x hx => h x (List.mem_cons_of_mem _ hx))
      e (h e List.mem_cons_self) 1

private theorem packed (xs : List Expr) (h : LinearBits xs) :
    ((Expr.pack xs).map products).sum = 0 ∧ (Expr.pack xs).length = (xs.length + 62) / 63 := by
  induction xs using Expr.pack.induct with
  | case1 => rw [Expr.pack]; decide
  | case2 xs nonempty ih =>
    have rest := ih (fun x hx => h x (List.mem_of_mem_drop hx))
    have first : LinearBits (xs.take 63) := fun x hx => h x (List.mem_of_mem_take hx)
    rw [Expr.pack, dite_eq_right nonempty, List.map_cons, List.sum_cons, chunk_zero first,
      rest.1, List.length_cons, rest.2, List.length_drop]
    have pos := List.length_pos_of_ne_nil nonempty
    omega

private theorem chain_size (lane : Lane) (prev : ℕ) (xs : List Expr) (h : LinearBits xs) :
    chainSize lane prev xs =
      150 * chunkCount [(textE (chainTag lane)).length, 5, (xs.length + 62) / 63] := by
  unfold chainSize chainBlocks blockProducts
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, (packed xs h).1, (packed xs h).2]
  have tag : ((textE (chainTag lane)).map products).sum = 0 := by cases lane <;> rfl
  have rest : (products Sym.idxEff +
      (List.map products (wordsE (fun k => Words.seenPrev (prev + k)) 4)).sum + (0 + 0)) = 0 := rfl
  rw [tag, rest, Nat.zero_add]
  rfl

private theorem flatten_bits {n w : ℕ} (f : Fin n → List Expr)
    (each : ∀ i, LinearBits (f i) ∧ (f i).length = w) :
    LinearBits (List.ofFn f).flatten ∧ (List.ofFn f).flatten.length = n * w := by
  constructor
  · intro e he
    obtain ⟨x, hx, mem⟩ := List.mem_flatten.mp he
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hx
    exact (each i).1 _ mem
  · rw [List.length_flatten, List.map_ofFn]
    simp only [Function.comp_def, (each _).2, List.ofFn_const, List.sum_replicate, smul_eq_mul]

theorem opWord (p : Geometry) (j : ℕ) {e : Expr} (he : e ∈ Sym.opLane p j) :
    ∃ k, e = Sym.word k := by
  simp only [Sym.opLane, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
      List.mem_ofFn] at he
  rcases he with (((((rfl | rfl | rfl) | ⟨_, rfl⟩) | ⟨_, rfl⟩) | ⟨_, rfl⟩) | ⟨_, rfl⟩) <;> exact ⟨_, rfl⟩

theorem scanWord (p : Geometry) (j : ℕ) {e : Expr} (he : e ∈ Sym.scanLane p j) :
    ∃ k, e = Sym.word k := by
  simp only [Sym.scanLane, List.mem_append, List.mem_ofFn] at he
  rcases he with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> exact ⟨_, rfl⟩

private theorem op (p : Geometry) (j : ℕ) :
    LinearBits (Sym.opLane p j) ∧ (Sym.opLane p j).length = p.opWidth := by
  constructor
  · intro e he
    obtain ⟨_, rfl⟩ := opWord p j he
    rfl
  · simp [Sym.opLane, Geometry.opWidth]
    omega

private theorem scan (p : Geometry) (j : ℕ) :
    LinearBits (Sym.scanLane p j) ∧ (Sym.scanLane p j).length = p.scanWidth := by
  constructor
  · intro e he
    obtain ⟨_, rfl⟩ := scanWord p j he
    rfl
  · simp only [Sym.scanLane, Geometry.scanWidth, List.length_append, List.length_ofFn]

theorem ops_size (p : Geometry) :
    chainSize .ops 0 (opsLanes p) =
      150 * chunkCount [(textE (chainTag .ops)).length, 5, (p.bOps * p.opWidth + 62) / 63] := by
  have h := flatten_bits (fun j : Fin p.bOps => Sym.opLane p j.val) (fun _ => op p _)
  rw [opsLanes, chain_size _ _ _ h.1, h.2]

theorem scan_size (p : Geometry) (prev : ℕ) (start : ℕ → ℕ) :
    chainSize .mem prev (scanLanes p start) =
      150 * chunkCount [(textE (chainTag .mem)).length, 5, (p.bScan * p.scanWidth + 62) / 63] := by
  have h := flatten_bits (fun j : Fin p.bScan => Sym.scanLane p (start j.val)) (fun _ => scan p _)
  rw [scanLanes, chain_size _ _ _ h.1, h.2]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.opWord
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.scanWord
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.ops_size
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.Template.scan_size
