import ProtogaLattice.Implementation.Transcript.Prefix
import ProtogaLattice.Proofs.Folding.Sumcheck

/-! # Retaining a representation of the folded columns between messages -/

attribute [local csimp] ProtogaLattice.Exec.cons_eq_consAt

namespace ProtogaLattice.Exec.TExpr

abbrev Columns (R : Type) (k n : ℕ) := Vector (Vector R (2^n)) k

variable {R : Type} [CommRing R] {k n : ℕ}

/-- The next message sees only the current state. The invariant need only
hold on the inputs where the caller chooses this implementation. -/
structure Steps (e : TExpr R k) (State : ℕ → Type) where
  message : ∀ {n}, State (n+1) → UPoly R
  bind : ∀ {n}, R → State (n+1) → State n
  represents : ∀ {n}, State n → Columns R k n → Prop
  correct : ∀ {n} {st : State (n+1)} {t : Columns R k (n+1)}, represents st t →
    (message st).toPoly = (firstMsg t e).toPoly
  preserve : ∀ {n} {st : State (n+1)} {t : Columns R k (n+1)}, represents st t →
    ∀ x, represents (bind x st) (t.map (foldVec x))

variable {e : TExpr R k} {State : ℕ → Type}

namespace Steps

variable (a : Steps e State)

def prover : {n : ℕ} → State n → SumcheckProverC R n
  | 0, _, i, _ => i.elim0
  | _ + 1, st, ⟨0, _⟩, _ => a.message st
  | _ + 1, st, ⟨i + 1, h⟩, pre =>
    prover (a.bind (pre 0) st) ⟨i, Nat.lt_of_succ_lt_succ h⟩ (Fin.tail pre)

theorem agree {st : State n} {t : Columns R k n} (ok : a.represents st t)
    (i : Fin n) (pre : Fin i → R) :
    (a.prover st i pre).toPoly = (TExpr.prover t e i pre).toPoly := by
  induction n with
  | zero => exact i.elim0
  | succ n ih =>
    cases i using Fin.cases with
    | zero => exact a.correct ok
    | succ i =>
      change Fin (i.val+1) → R at pre
      exact ih (a.preserve ok (pre 0)) i (Fin.tail pre)

def replace (st : State n) {t : Columns R k n} (ok : a.represents st t) :
    SumcheckProverC.Replacement (TExpr.prover t e) :=
  ⟨⟨t.toArray.map Vector.toArray, a.prover st⟩, a.agree ok⟩

def batch : {n : ℕ} → State n → (Fin n → R) → Vector (UPoly R) n
  | 0, _, _ => #v[]
  | _+1, st, xs =>
    let head := a.message st
    let tail := batch (a.bind (xs 0) st) (Fin.tail xs)
    Vector.ofFn (Fin.cons head tail.get)

theorem batch_succ (st : State (n+1)) (xs : Fin (n+1) → R) :
    (a.batch st xs).get =
      Fin.cons (a.message st) (a.batch (a.bind (xs 0) st) (Fin.tail xs)).get := by
  rw [batch]
  funext i
  exact Vector.getElem_ofFn i.isLt

theorem batch_eq (st : State n) (xs : Fin n → R) :
    (a.batch st xs).get = (a.prover st).msgs xs := by
  induction n with
  | zero => exact funext fun i => i.elim0
  | succ n ih =>
    funext i
    cases i using Fin.cases with
    | zero =>
      rw [batch_succ, Fin.cons_zero]
      rfl
    | succ i =>
      rw [batch_succ, Fin.cons_succ, ih]
      rfl

end Steps

def Stored.replaceSteps {B : SumcheckBox R n} (h : Stored e B) (a : Steps e State)
    (st : State n) (ok : a.represents st h.tables) : SumcheckProverC.Replacement B.run where
  tables := B.tables
  run := a.prover st
  agree := by
    intro i past
    rw [a.agree ok, h.prover_tables]

def Line.steps (L : Line e) : Steps e (Columns R k) where
  message := fun {n} t => Fin.foldr (2^n) (fun j acc => L.eval t j + acc) 0
  bind x t := t.map (L.fold x)
  represents := Eq
  correct := by
    rintro _ _ t rfl
    simp only [firstMsg, Fin.foldr_eq_finRange_foldr, toPoly_foldr_add, L.agree]
  preserve := by
    rintro _ _ t rfl x
    rw [L.fold_eq]

end ProtogaLattice.Exec.TExpr
