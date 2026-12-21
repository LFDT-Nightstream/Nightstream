import ProtogaLattice.Implementation.Transcript.FiatShamir.StepParts

/-!
# Replacing an executable folding sum-check

A replacement receives exactly the preceding challenges.
It may change the length of the coefficient list, provided that the polynomial agrees at every prefix.
`Replacement.rounds` transports that contract through the Fiat–Shamir loop.
`TExpr.Line` is a sufficient local contract for table-based implementations.
-/

namespace ProtogaLattice.Exec

namespace SumcheckProverC

/-- As in `SumcheckBox`, retain the prepared tables as data so the compiler cannot
eta-expand their construction into the body of every round. -/
structure Replacement {R : Type} [CommRing R] {ℓ : ℕ} (P : SumcheckProverC R ℓ)
    extends SumcheckBox R ℓ where
  agree : ∀ i pre, (run i pre).toPoly = (P i pre).toPoly

namespace Replacement

theorem toSpec {R : Type} [CommRing R] {ℓ : ℕ} {P : SumcheckProverC R ℓ} (S : Replacement P) :
    S.run.toSpec = P.toSpec := funext fun i => funext (S.agree i)

variable {q r ℓ : ℕ} [Fact q.Prime]
  {P : SumcheckProverC (Fq2 q r) ℓ} (S : Replacement P)

theorem message (k : ℕ) (i : Fin ℓ) (pre : Fin i → Fq2 q r) :
    compress k (S.run i pre) = compress k (P i pre) := by
  funext j
  simp only [compress, ← UPoly.coeff_toPoly, S.agree]

theorem path (k : ℕ) (ρ : Fin ℓ → Fq2 q r) (i : Fin ℓ) :
    compress k (S.run.msgs ρ i) = compress k (P.msgs ρ i) :=
  S.message _ _ _

theorem rounds (xof : Transcript → Nat → List UInt8) (absL sqL : String) (K : Fin ℓ → ℕ) :
    scRoundsProve xof absL sqL K S.run = scRoundsProve xof absL sqL K P := by
  funext n tr rs
  induction n generalizing tr rs with
  | zero => rfl
  | succ n ih => simp only [scRoundsProve, S.message, ih]

end Replacement
end SumcheckProverC

namespace TExpr

variable {R : Type} [CommRing R] {k ℓ : ℕ}

/-- A line evaluator at one Boolean suffix, valid for any remaining table width. -/
structure Line (e : TExpr R k) where
  eval : ∀ {n : ℕ}, Vector (Vector R (2 ^ (n + 1))) k → Fin (2 ^ n) → UPoly R
  agree : ∀ {n : ℕ} (T : Vector (Vector R (2 ^ (n + 1))) k) (j : Fin (2 ^ n)),
    (eval T j).toPoly = (line T j e).toPoly
  fold : ∀ {n : ℕ}, R → Vector R (2 ^ (n + 1)) → Vector R (2 ^ n) := foldVec
  fold_eq : ∀ {n : ℕ} (a : R), fold (n := n) a = foldVec a := by intros; rfl

namespace Line

variable {e : TExpr R k} (L : Line e)

def standard (e : TExpr R k) : Line e := {
  eval := fun T j => line T j e
  agree := fun _ _ => rfl }

def prover : {n : ℕ} → Vector (Vector R (2 ^ n)) k → SumcheckProverC R n
  | 0, _, i, _ => i.elim0
  | n + 1, T, ⟨0, _⟩, _ => Fin.foldr (2 ^ n) (fun j acc => L.eval T j + acc) 0
  | _ + 1, T, ⟨i + 1, h⟩, pre =>
    prover (T.map (L.fold (pre 0))) ⟨i, Nat.lt_of_succ_lt_succ h⟩ (Fin.tail pre)

theorem prover_eq : ∀ {n : ℕ} (T : Vector (Vector R (2 ^ n)) k) (i : Fin n) (pre : Fin i → R),
    (L.prover T i pre).toPoly = (TExpr.prover T e i pre).toPoly
  | 0, _, i, _ => i.elim0
  | n + 1, T, ⟨0, _⟩, _ => by
    simp only [prover, TExpr.prover, firstMsg, Fin.foldr_eq_finRange_foldr,
      toPoly_foldr_add, L.agree]
  | _ + 1, T, ⟨i + 1, h⟩, pre => by
    simp only [prover, TExpr.prover, L.fold_eq]
    exact prover_eq _ _ _

def replace (T : Vector (Vector R (2 ^ ℓ)) k) :
    SumcheckProverC.Replacement (TExpr.prover T e) :=
  ⟨⟨T.toArray.map Vector.toArray, L.prover T⟩, L.prover_eq T⟩

end Line

/-- A table-backed sum-check step stores the tables and the prover built from them together. -/
def Stored (e : TExpr R k) (B : SumcheckBox R ℓ) : Prop :=
  ∃ T : Vector (Vector R (2 ^ ℓ)) k, B = ⟨T.toArray.map Vector.toArray, prover T e⟩

namespace Stored

variable {e : TExpr R k} {B : SumcheckBox R ℓ}

theorem width (h : Stored e B) : B.tables.size = k := by
  obtain ⟨T, rfl⟩ := h
  simp

theorem height (h : Stored e B) (i : Fin k) :
    (B.tables[i.val]'(by rw [h.width]; exact i.isLt)).size = 2 ^ ℓ := by
  obtain ⟨T, rfl⟩ := h
  simp

/-- Reuse each existing array directly. All size checks are discharged statically. -/
def tables (h : Stored e B) : Vector (Vector R (2 ^ ℓ)) k :=
  Vector.ofFn fun i => ⟨B.tables[i.val]'(by rw [h.width]; exact i.isLt), h.height i⟩

theorem tables_eq (T : Vector (Vector R (2 ^ ℓ)) k)
    (h : Stored e (ℓ := ℓ) ⟨T.toArray.map Vector.toArray, prover T e⟩) : h.tables = T := by
  apply Vector.ext
  intro i hi
  simp [tables]

theorem prover_tables (h : Stored e B) : prover h.tables e = B.run := by
  obtain ⟨T, rfl⟩ := h
  exact congrArg (fun U => prover U e) (tables_eq T (e := e) ⟨T, rfl⟩)

def replace (h : Stored e B) (L : Line e) : SumcheckProverC.Replacement B.run where
  tables := B.tables
  run := L.prover h.tables
  agree := by
    intro i pre
    rw [L.prover_eq, h.prover_tables]

end Stored
end TExpr

end ProtogaLattice.Exec
