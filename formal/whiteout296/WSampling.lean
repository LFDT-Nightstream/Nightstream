import WQuery

/-! Akita Theorem 10.17 for a fixed pair of weighted suffix experiments. -/

namespace Whiteout.WSampling
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument (E Chunk)
open scoped BigOperators

run_cmd do
  for m in [`WRoot, `WVerifier, `WBinding, `WRows, `WExtract, `WQuery] do
    let ns := Lean.mkPrivateNameCore m (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance low] Classical.propDecidable
attribute [local instance] Circuit.fact_nonSquare_v1 v1Algebra degree
noncomputable section

variable {Wire Coord Slot : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord]
  [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E] {total : ℕ}
  (s : VerifierInputs Wire Coord Slot total)
  (r : Trial (Wire := Wire) (total := total) (Coord := Coord) (Slot := Slot))

private abbrev Sample :=
  (Address Wire total → Option Coord → Slot) ×
    Tape (Address Wire total) (Option Coord) Slot (Trial.budget r) (body s).protocol.stages

private def acceptAt (x : Sample s r) :=
  accepts s ((body s).protocol.final (Trial.prover r) x.1)

private def output (x : Sample s r) :=
  NightstreamFPrime.Spec.Checkpoint.extract (body s) (Trial.prover r) (Trial.budget r) x.1 x.2

private def failed (x : Sample s r) := acceptAt s r x ∧ output s r x = none

private def broken (x : Sample s r) :=
  ∃ b, output s r x = some (.inr b) ∧ (body s).breaks b

private def returned (q : Query) (g : Chunk 2) (x : Sample s r) (w : root.Weak) :=
  (∃ c, output s r x = some (.inl c) ∧ (body s).witness c = some w) ∧
    Valid s w ∧ Weighted q g w

private def loss : ℝ :=
  (Trial.queries r + 1) * stageError s + (Trial.queries r + 1) * 118 / Trial.budget r

variable [Finite Wire] {q : Query} {g : Chunk 2} {key : Keys}

private def mean (f : Sample s r → ℝ) : ℝ := 𝔼 table, 𝔼 tape, f (table, tape)

private def indicator (p : Prop) : ℝ := if p then 1 else 0

set_option maxRecDepth 8192 in
private theorem missed (ok : Checks s) (reg : Registered s key q g) :
    mean s r (fun x => indicator (failed s r x)) ≤ loss s r := by
  have bound := (extraction s ok reg (Trial.prover r) (Trial.bounded r) (Trial.positive r)).2
  refine le_trans ?_ bound
  apply Finset.expect_le_expect
  intro table _
  apply Finset.expect_le_expect
  intro tape _
  dsimp only
  unfold indicator failed acceptAt output
  split_ifs <;> exact le_rfl

private theorem work (ok : Checks s) :
    mean s r (fun x => (extractRuns (body s) (Trial.prover r) (Trial.budget r) x.1 x.2 : ℝ)) ≤
      277228224 + (Trial.queries r + 1) * (277228224 - 1) :=
  (suffix s ok).runs_le rfl (Trial.prover r) (Trial.bounded r) (Trial.budget r)

set_option maxRecDepth 8192 in
private theorem classified (ok : Checks s) (reg : Registered s key q g)
    (x : Sample s r) (passed : acceptAt s r x) :
    failed s r x ∨ broken s r x ∨ ∃ w, returned s r q g x w := by
  cases eq : output s r x with
  | none => exact .inl ⟨passed, eq⟩
  | some out =>
    have got := ((extraction s ok reg (Trial.prover r) (Trial.bounded r)
      (Trial.positive r)).1 x.1 x.2 out eq).2
    rcases out with c | b
    · obtain ⟨w, same, valid, weighted⟩ := got
      exact .inr (.inr ⟨w, ⟨c, eq, same⟩, valid, weighted⟩)
    · exact .inr (.inl ⟨b, eq, got⟩)

variable (t : VerifierInputs Wire Coord Slot total)
  (r' : Trial (Wire := Wire) (total := total) (Coord := Coord) (Slot := Slot))
  {g' : Chunk 2}

private def accounts (key : Keys) (q : Query) (g g' : Chunk 2) (x : Sample s r) (y : Sample t r') :=
  broken s r x ∨ broken t r' y ∨
  ∃ w w', returned s r q g x w ∧ returned t r' q g' y w' ∧
    (PairBad key w w' ∨ (decoded w = decoded w' ∧ Evaluates q w))

private theorem indicator_le {p a b : Prop} (cover : p → a ∨ b) :
    indicator p ≤ indicator a + indicator b := by
  unfold indicator
  split_ifs <;> norm_num
  tauto

set_option maxRecDepth 8192 in
private theorem pair_le (ok : Checks s) (ok' : Checks t)
    (one : Registered s key q g) (two : Registered t key q g')
    (apart : g 0 * g' 1 ≠ g 1 * g' 0) (x : Sample s r) (y : Sample t r') :
    indicator (acceptAt s r x ∧ acceptAt t r' y ∧ ¬accounts s r t r' key q g g' x y) ≤
      indicator (failed s r x) + indicator (failed t r' y) := by
  apply indicator_le
  rintro ⟨accepted, accepted', missing⟩
  rcases classified s r ok one x accepted with fail | bad | ⟨w, a⟩
  · exact .inl fail
  · exact False.elim (missing (.inl bad))
  rcases classified t r' ok' two y accepted' with fail | bad | ⟨w', b⟩
  · exact .inr fail
  · exact False.elim (missing (.inr (.inl bad)))
  apply False.elim
  apply missing
  refine .inr (.inr ⟨w, w', a, b, ?_⟩)
  by_cases bad : PairBad key w w'
  · exact .inl bad
  have same := binding s t one two a.2.1 b.2.1 bad
  exact .inr ⟨same, split_weights a.2.2 b.2.2 same apart⟩

omit [Nonempty Coord] [FieldSlot Slot E] in
private theorem mean_mono {f h : Sample s r → ℝ} (le : ∀ x, f x ≤ h x) :
    mean s r f ≤ mean s r h :=
  Finset.expect_le_expect fun _ _ => Finset.expect_le_expect fun _ _ => le _

omit [Nonempty Coord] [FieldSlot Slot E] in
private theorem mean_add (f h : Sample s r → ℝ) :
    mean s r (fun x => f x + h x) = mean s r f + mean s r h := by
  unfold mean
  simp only [Finset.expect_add_distrib]

omit [Nonempty Coord] [FieldSlot Slot E] in
private theorem mean_const (c : ℝ) : mean s r (fun _ => c) = c := by
  unfold mean
  simp only [Finset.expect_const Finset.univ_nonempty]

set_option maxRecDepth 8192 in
private theorem pair_bound (ok : Checks s) (ok' : Checks t)
    (one : Registered s key q g) (two : Registered t key q g')
    (apart : g 0 * g' 1 ≠ g 1 * g' 0) :
    mean s r (fun x => mean t r' (fun y =>
      indicator (acceptAt s r x ∧ acceptAt t r' y ∧ ¬accounts s r t r' key q g g' x y))) ≤
      loss s r + loss t r' := by
  refine le_trans (b := mean s r (fun x => indicator (failed s r x) + loss t r')) ?_ ?_
  · apply mean_mono
    intro x
    refine le_trans (mean_mono t r' (pair_le s r t r' ok ok' one two apart x)) ?_
    rw [mean_add, mean_const]
    exact add_le_add le_rfl (missed t r' ok' two)
  · rw [mean_add, mean_const]
    exact add_le_add (missed s r ok one) le_rfl

end
end Whiteout.WSampling
