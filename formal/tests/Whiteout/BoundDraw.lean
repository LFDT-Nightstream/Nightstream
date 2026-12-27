import tests.Whiteout.BoundOpening
import tests.Whiteout.BoundSampler

/-! # The six row words after the root nonce gate -/

namespace Whiteout.BoundDraw
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundOpening `Whiteout.BoundOpening
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundSampler `Whiteout.BoundSampler
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open Finset LaneAccCodec
open scoped Classical
noncomputable section

private abbrev Tape := Fin 6 → Fin (2^64)

private def slice (state : Array UInt64) (i : ℕ) :=
  ((Keccak.rateBytes 56 state).drop (8*(i+1))).take 8

private theorem width (state : Array UInt64) (i : Fin 6) :
    (slice state i.val).length = 8 := by
  simp only [slice,List.length_take,List.length_drop,Keccak.rateBytes,List.length_map,List.length_range]
  omega

private def tape (state : Array UInt64) : Tape := fun i =>
  ⟨wordValue (slice state i.val),by
    have h := wordValue_lt (slice state i.val)
    rw [width state i] at h
    exact h⟩

private theorem encoded (state : Array UInt64) :
    bytes (tape state) = (List.range 6).map (slice state) := by
  delta bytes
  apply List.ext_getElem (by simp)
  intro i hi hj
  have small : i < 6 := by simpa using hj
  rw [List.getElem_ofFn,List.getElem_map,List.getElem_range]
  exact (congrArg (fun n => wordBytes n (wordValue (slice state i)))
    (width state ⟨i,small⟩).symm).trans (wordBytes_wordValue _)

private def draw (q : Query) : Option Tape := do
  let (payload,suffix) ← (fixed (word.vector 32)).read (Query.proof q).2.val
  let (nonce,_) ← AkitaRootSponge.readNonce suffix
  let state ← AkitaRootSponge.squeezeState (AkitaRootSponge.preamble (Query.seed q).val pcsDescriptor ++
    Query.publicBytes q ++ (word.vector 32).encode payload ++ wordBytes 8 nonce.val)
  guard (wordValue ((Keccak.rateBytes 56 state).take 8) % 4 = 0)
  return tape state

private theorem exact_draw (q : Query) :
    weights pcsDescriptor q = (draw q).bind (fun w => Transcript.sample 2 (bytes w)) := by
  delta weights draw
  simp only [Option.bind_eq_bind,Option.bind_assoc,Option.pure_def,Option.bind_some,encoded]
  rfl

variable {Ω P : Type} [Fintype Ω] [Fintype P] [Nonempty P]

private structure Trial (Ω P : Type) where
  split : Ω ≃ Tape × P
  discrepancy : P → Chunk 2

private def hit (f : Chunk 2 → Finset Tape) (t : Trial Ω P) (o : Ω) :=
  (t.split o).1 ∈ f (t.discrepancy (t.split o).2)

private theorem sections {A : Type} [Fintype A] [Nonempty A] [DecidableEq A]
    (split : Ω ≃ A × P) (f : P → Finset A) (ε : ℝ) (pos : 0 ≤ ε)
    (bound : ∀ p, density (f p) ≤ ε) :
    density (univ.filter fun o => (split o).1 ∈ f (split o).2) ≤ ε := by
  let S := univ.filter fun z : A × P => z.1 ∈ f z.2
  rw [density_congr split _ S (by intro o; simp only [S,mem_filter,mem_univ])]
  apply (density_prod_le S ∅ ε pos ?_).trans
  · rw [density_empty,add_zero]
  · intro p _
    refine (density_mono ?_).trans (bound p)
    intro w hw
    simp only [S,mem_filter,mem_univ,true_and] at hw ⊢
    exact hw

variable (f : Chunk 2 → Finset Tape) (b : ∀ a, density (f a) ≤ 1 / Fintype.card E)

include b in
private theorem trial_bound (t : Trial Ω P) :
    density (univ.filter (hit f t)) ≤ 1 / Fintype.card E := by
  refine (density_mono ?_).trans (sections t.split (fun p => f (t.discrepancy p))
    _ (by positivity) (fun p => b (t.discrepancy p)))
  intro o ho
  exact mem_filter.mpr (mem_filter.mp ho)

include b in
private theorem attempts {n : ℕ} (t : Fin n → Trial Ω P) :
    density (univ.filter fun o => ∃ i, hit f (t i) o) ≤ (n:ℝ) / Fintype.card E := by
  induction n with
  | zero =>
    have h : (univ.filter fun o => ∃ i, hit f (t i) o) = ∅ := by
      exact filter_false_of_mem fun _ _ => fun ⟨i,_⟩ => Fin.elim0 i
    rw [h,density_empty,Nat.cast_zero,zero_div]
  | succ n ih =>
    refine (density_mono ?_).trans ((density_union_le _ _).trans
      ((add_le_add (trial_bound f b (t 0)) (ih (fun i => t i.succ))).trans ?_))
    · intro o ho
      obtain ⟨i,h⟩ := (mem_filter.mp ho).2
      cases i using Fin.cases with
      | zero => exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _,h⟩)
      | succ j => exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _,j,h⟩)
    · push_cast
      exact le_of_eq (by ring)

private def Covered {n : ℕ} (t : Fin n → Trial Ω P) (o : Ω) (r : Read)
    (p : Opening.Payload) (pt : Chunk 21) (tag : Chunk 2) :=
  ∀ q, prepare p pt tag = some q → ∀ w, draw q = some w →
    ∃ i, ((t i).split o).1 = w ∧
      (t i).discrepancy ((t i).split o).2 = error q (source r q)

private theorem reliable_bound {n : ℕ} (t : Fin n → Trial Ω P) (k : PCS)
    (r : Ω → Read) (p : Ω → Opening.Payload) (pt : Ω → Chunk 21) (tag : Ω → Chunk 2) :
    density (univ.filter fun o => ¬Reliable (recover k (r o)) (p o) (pt o) (tag o)) ≤
      density (univ.filter fun o => ¬(Knowledge k (r o) (p o) (pt o) (tag o) ∧
        Covered t o (r o) (p o) (pt o) (tag o))) + (n:ℝ) / Fintype.card E := by
  refine (density_mono ?_).trans ((density_union_le _ _).trans
    (add_le_add le_rfl (attempts badset sampler_bound t)))
  intro o ho
  apply mem_union.mpr
  by_cases h : Knowledge k (r o) (p o) (pt o) (tag o) ∧ Covered t o (r o) (p o) (pt o) (tag o)
  · right
    have miss := not_not.mp (mt (reliable h.1) (mem_filter.mp ho).2)
    obtain ⟨q,hq,g,hg,badrow⟩ := miss
    rw [exact_draw,Option.bind_eq_some_iff] at hg
    obtain ⟨w,hw,hg⟩ := hg
    obtain ⟨i,same,err⟩ := h.2 q hq w hw
    refine mem_filter.mpr ⟨mem_univ _,i,?_⟩
    rw [hit,same,err]
    delta badset
    rw [mem_filter, and_iff_right (mem_univ _)]
    exact ⟨g,hg,badrow⟩
  · exact Or.inl (mem_filter.mpr ⟨mem_univ _,h⟩)

end
end Whiteout.BoundDraw
