import WExtract

/-! Whiteout.BindingPCS.prepare, weights and the direct-create Akita statement. -/

namespace Whiteout.WQuery
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open LaneAccCodec Whiteout.Native

run_cmd do
  for m in [`WRoot, `WRows, `WVerifier, `WBinding, `WBridge, `WExtract] do
    let ns := Lean.mkPrivateNameCore m (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }
  for m in [`BindingPCS, `BoundOpening, `BoundAdaptive] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

attribute [local instance] Circuit.fact_nonSquare_v1 v1Algebra degree

noncomputable section

private def pack (a : Native.Payload) : Fin 1 → Rq 32 :=
  fun _ => ofCoeffs fun j => if h : j < 32 then a ⟨j,h⟩ else 0

private def group : (i : Fin 2) → Native.Payload → (root.shape i).Payload
  | 0 => pack
  | 1 => pack

private theorem roundtrip (a : Native.Payload) (i : Fin 2) : row i (group i a) = a := by
  have eq : coefficients (pack a) = a := by
    funext j
    delta coefficients pack
    rw [coeff_ofCoeffs _ j.isLt]
    change (if h : j.val < 32 then a ⟨j.val,h⟩ else 0) = a j
    rw [dite_eq_left j.isLt]
  fin_cases i <;> exact eq

private def shared (q : Query) : Option Native.Payload := do
  let (w,_) ← (fixed (word.vector 32)).read (Query.proof q).2.val
  return fun j => (w j).val

private theorem shared_read {q : Query} {g : Chunk 2}
    (draw : weights pcsDescriptor q = some g) : ∃ a, shared q = some a := by
  delta weights at draw
  delta shared
  cases h : (fixed (word.vector 32)).read (Query.proof q).2.val with
  | none => simp [h] at draw
  | some p => exact ⟨_, rfl⟩

private def claim (q : Query) (g : Chunk 2) : root.Claim E where
  payload i := group i (Query.rows q i)
  openPayload := pack ((shared q).getD 0)
  point i :=
    let r := List.ofFn (Query.points q i)
    let p := ![3, 2] i
    let b := ![6, 9] i
    Point.ofSegments (root.opening i) (r.drop (p + 7 + b))
      ((r.drop (p + 7)).take b) (r.take p) ((r.drop p).take 7)
  weight := g
  value := batch g (Query.claims q)

variable {Wire Coord Slot : Type} [Fintype Coord] [DecidableEq Coord] [Fintype Slot] [Nonempty Slot]
  {total : ℕ} (s : VerifierInputs Wire Coord Slot total) (q : Query) (g : Chunk 2)

private def atWeights : VerifierInputs Wire Coord Slot total :=
  withClaim s (claim q g)

private theorem registered : Registered (atWeights s q g) (VerifierInputs.key s) q g :=
  Registered.mk rfl (fun i => roundtrip (Query.rows q i) i) (fun _ => rfl) rfl rfl

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundSampler `Whiteout.BoundSampler
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open ProtogaLattice.Compression.Lib Finset
open scoped Classical

private def massOf {Ω : Type} [Fintype Ω] (sample : Ω → Option (Chunk 2)) (p : Chunk 2 → Prop) :=
  density (univ.filter fun w => ∃ h, sample w = some h ∧ p h)

private theorem monotone {Ω : Type} [Fintype Ω] (sample : Ω → Option (Chunk 2))
    {p b : Chunk 2 → Prop} (included : ∀ h, p h → b h) : massOf sample p ≤ massOf sample b := by
  apply density_mono
  intro w hw
  obtain ⟨h, drawn, valid⟩ := (mem_filter.mp hw).2
  exact mem_filter.mpr ⟨mem_univ _, h, drawn, included h valid⟩

private def sampleSix (w : Fin 6 → Fin (2^64)) :=
  Transcript.sample 2 (List.ofFn fun i => wordBytes 8 (w i).val)

private def dense (p : Chunk 2 → Prop) : Prop :=
  1 / (Fintype.card E : ℝ) < massOf sampleSix p

private theorem independent {p : Chunk 2 → Prop} (hg : g ≠ 0) (many : dense p) :
    ∃ h, p h ∧ g 0 * h 1 ≠ g 1 * h 0 := by
  let a : Chunk 2 := ![-g 1, g 0]
  by_contra none
  apply not_le_of_gt many
  have bound : massOf sampleSix (Completion.LinearMiss 0 a) ≤ 1 / (Fintype.card E : ℝ) :=
    sampler_bound a
  refine le_trans (monotone sampleSix ?_) bound
  intro h valid
  have parallel : g 0 * h 1 = g 1 * h 0 := by
    by_contra independent
    exact none ⟨h, valid, independent⟩
  constructor
  · rw [Fin.sum_univ_two]
    change 0 + (h 0 * -g 1 + h 1 * g 0) = 0
    linear_combination parallel
  · intro zero
    have left : -g 1 = 0 := zero.2 0
    have right : g 0 = 0 := zero.2 1
    apply hg
    funext i
    fin_cases i
    · exact right
    · exact neg_eq_zero.mp left

variable [Nonempty Coord] [FieldSlot Slot E] [Finite Wire]
  (runs : Chunk 2 → Trial (Wire := Wire) (total := total) (Coord := Coord) (Slot := Slot))

private def enough (u : Chunk 2) := Frequent (atWeights s q u) (runs u)

private def branch (u : Chunk 2) := TowerEvent (atWeights s q u) (runs u)

private def result (u : Chunk 2) := Produced (atWeights s q u) (runs u) q u

private theorem replay_pair {p : Chunk 2 → Prop} (many : dense p) :
    ∃ u h, p u ∧ p h ∧ u 0 * h 1 ≠ u 1 * h 0 := by
  obtain ⟨u, a, ne⟩ := independent ![1, 0] (by
    intro eq
    exact one_ne_zero (congrFun eq 0)) many
  have nz : u ≠ 0 := by
    intro zero
    subst u
    exact ne (by simp)
  obtain ⟨h, b, apart⟩ := independent u nz many
  exact ⟨u, h, a, b, apart⟩

set_option maxRecDepth 8192 in
omit [Finite Wire] [Nonempty Coord] [FieldSlot Slot E] in
private theorem checks_at (ok : Checks s) : Checks (atWeights s q g) := by
  obtain ⟨slots, injective, units, sparse, injective₁, units₁,
    sparse₁, injective₂, units₂, sparse₂, injective₃, units₃,
    sparse₃, bounded₃, injective₄, units₄, sparse₄, bounded₄,
    next, inside, injectiveL, unitsL, boundedL⟩ := ok
  exact Checks.mk slots injective units sparse injective₁ units₁
    sparse₁ injective₂ units₂ sparse₂ injective₃ units₃
    sparse₃ bounded₃ injective₄ units₄ sparse₄ bounded₄
    next inside injectiveL unitsL boundedL

set_option maxRecDepth 8192 in
private theorem direct (ok : Checks s) (draw : weights pcsDescriptor q = some g)
    (many : dense (enough s q runs)) :
    (∃ a, shared q = some a ∧ (claim q g).openPayload = pack a) ∧
    (∃ u h, u 0 * h 1 ≠ u 1 * h 0 ∧
      (branch s q runs u ∨ branch s q runs h ∨
        ∃ w w', result s q runs u w ∧ result s q runs h w' ∧
          (PairBad (VerifierInputs.key s) w w' ∨ (decoded w = decoded w' ∧ Evaluates q w)))) := by
  obtain ⟨a, read⟩ := shared_read draw
  obtain ⟨u, h, first, second, apart⟩ := replay_pair many
  refine ⟨⟨a, read, ?_⟩, u, h, apart, ?_⟩
  · change pack ((shared q).getD 0) = pack a
    rw [read]
    rfl
  · exact two_evaluations (atWeights s q u) (runs u) (atWeights s q h) (runs h)
      (checks_at s q u ok) (checks_at s q h ok) (registered s q u) (registered s q h)
      first second apart

variable (ref : Reference) (verify : Bytes → Query → Bool)
  {p : Opening.Payload} {pt : Chunk 21} {tag : Chunk 2}

private theorem reached {key : Keys} (prep : prepare p pt tag = some q)
    (draw : weights pcsDescriptor q = some g) (accepted : verify pcsDescriptor q = true)
    (secured : Reliable (recovered ref verify key) p pt tag) :
    Reached (recovered ref verify key) p pt tag (Attempt.mk q g (digits (ref (Query.payloads q)))) := by
  obtain ⟨x, hx, committed, values⟩ := (reliable_iff ..).mp secured q prep g draw accepted
  have same : Sources.flat (columnsOf (digits (ref (Query.payloads q)))) = Sources.flat x :=
    Option.some.inj hx
  refine ⟨prep, draw, accepted, ?_, rfl⟩
  refine RootRelation.mk ?_ ?_ ?_
  · exact (congrArg (PCS.commit (recovered ref verify key) 1) (congrFun same 1)).trans (committed 1)
  · exact (congrArg (PCS.commit (recovered ref verify key) 0) (congrFun same 0)).trans (committed 0)
  · rw [trace_eq, same, funext values, batch_eq]

set_option maxRecDepth 8192 in
private theorem reader (ok : Checks s) (prep : prepare p pt tag = some q)
    (draw : weights pcsDescriptor q = some g) (accepted : verify pcsDescriptor q = true)
    (many : dense (enough s q runs)) (fits : Fits (ref (Query.payloads q)))
    (initial : ∀ i, row i (commit (VerifierInputs.key s i) (ref (Query.payloads q) i)).1 =
      Query.rows q i) :
    (∃ u, branch s q runs u) ∨
    (∃ u h w w', result s q runs u w ∧ result s q runs h w' ∧
      (PairBad (VerifierInputs.key s) w w' ∨ ReferenceEvent ref (VerifierInputs.key s) q w)) ∨
    (Reached (recovered ref verify (VerifierInputs.key s)) p pt tag
      (Attempt.mk q g (digits (ref (Query.payloads q)))) ∧
      Reliable (recovered ref verify (VerifierInputs.key s)) p pt tag) := by
  obtain ⟨_, u, h, _, fork⟩ := direct s q g runs ok draw many
  rcases fork with bad | bad | ⟨w, w', a, b, out⟩
  · exact .inl ⟨u, bad⟩
  · exact .inl ⟨h, bad⟩
  right
  rcases out with bad | ⟨_, eq⟩
  · exact .inl ⟨u, h, w, w', a, b, .inl bad⟩
  by_cases bad : ReferenceEvent ref (VerifierInputs.key s) q w
  · exact .inl ⟨u, h, w, w', a, b, .inr bad⟩
  have secure := (to_whiteout (atWeights s q u) ref verify (registered s q u) prep
    a.2.1 eq fits initial bad).2
  exact .inr ⟨reached q g ref verify prep draw accepted secure, secure⟩

end
end Whiteout.WQuery
