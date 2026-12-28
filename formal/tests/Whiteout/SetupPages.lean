import tests.Whiteout.BindingPrefix
import ProtogaLattice.Implementation.Transcript.Keccak.Machine.KeyPadding
import ProtogaLattice.Proofs.Compression.Akita.Setup.PrefixTableStream

/-! # The shared setup stream for Whiteout create -/

namespace Whiteout.SetupPages

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane AkitaSetupPage
open Whiteout.FiatShamir
local notation "Q" => ProtogaLattice.Params.v1Modulus

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPrefix `Whiteout.BindingPrefix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev FullPages := Vector (Vector CompressedPrefix.Field 4096) 400
private abbrev TailPage := Vector CompressedPrefix.Field 1280

private def fullPages (budget : ℕ) : Option FullPages :=
  collect (Vector.ofFn fun i : Fin 400 =>
    page fixedSeed i.val.toUInt64 budget ⟨4096,by decide⟩)

private def tailPage (budget : ℕ) : Option TailPage :=
  page fixedSeed 400 budget ⟨1280,by decide⟩

private def assemble (ps : FullPages) (last : TailPage) : Array CompressedPrefix.Field :=
  Array.ofFn fun k : Fin 1639680 =>
    if h : k.val / 4096 < 400 then
      ps[k.val / 4096][k.val % 4096]'(by omega)
    else last[k.val % 4096]'(by omega)

private def load (budget : ℕ) : Option (Array CompressedPrefix.Field) := do
  let ps ← fullPages budget
  let last ← tailPage budget
  return assemble ps last

private theorem load_iff {budget : ℕ} {out : Array CompressedPrefix.Field} :
    load budget = some out ↔ ∃ (ps : FullPages) (last : TailPage),
      (∀ i : Fin 400, page fixedSeed i.val.toUInt64 budget ⟨4096,by decide⟩ = some ps[i]) ∧
      tailPage budget = some last ∧ assemble ps last = out := by
  simp only [load, fullPages, Option.bind_eq_bind, Option.bind_eq_some_iff, collect_iff,
    Fin.getElem_fin, Vector.getElem_ofFn, pure, Option.some.injEq, exists_and_left]

private theorem load_size {budget : ℕ} {out : Array CompressedPrefix.Field}
    (h : load budget = some out) : out.size = 1639680 := by
  obtain ⟨ps,last,_,_,rfl⟩ := load_iff.mp h
  simp [assemble]

private theorem load_unique {a b : ℕ} {x y : Array CompressedPrefix.Field}
    (ha : load a = some x) (hb : load b = some y) : x = y := by
  obtain ⟨ps,last,hps,hlast,rfl⟩ := load_iff.mp ha
  obtain ⟨qs,tail,hqs,htail,rfl⟩ := load_iff.mp hb
  apply congrArg₂ assemble
  · apply Vector.ext
    intro i hi
    exact AkitaSetupPrefixTable.page_budget_unique (hps ⟨i,hi⟩) (hqs ⟨i,hi⟩)
  · exact AkitaSetupPrefixTable.page_budget_unique hlast htail

private theorem collect_none {α : Type} {n : ℕ} (xs : Vector (Option α) n) :
    collect xs = none ↔ ∃ i : Fin n, xs[i] = none := by
  unfold collect
  split <;> rename_i h
  · simp only [reduceCtorEq, false_iff, not_exists]
    exact fun i => Option.isSome_iff_ne_none.mp (h i)
  · simpa only [not_forall, Option.not_isSome_iff_eq_none, true_iff, eq_self] using h

private theorem load_none_iff {budget : ℕ} :
    load budget = none ↔ ∃ i : Fin 401,
      (kept (wordWindow fixedSeed i.val.toUInt64 budget)).length < min 4096 (1639680 - 4096*i.val) := by
  have fail : load budget = none ↔ fullPages budget = none ∨ tailPage budget = none := by
    unfold load
    cases fullPages budget <;> cases tailPage budget <;> simp
  rw [fail]
  simp only [fullPages, tailPage, collect_none, Fin.getElem_fin, Vector.getElem_ofFn]
  constructor
  · rintro (⟨i,hi⟩ | h)
    · refine ⟨⟨i.val,by omega⟩,?_⟩
      change _ < min 4096 (1639680 - 4096*i.val)
      rw [min_eq_left (by omega)]
      exact page_none_iff.mp hi
    · exact ⟨400,page_none_iff.mp h⟩
  · rintro ⟨i,hi⟩
    by_cases h : i.val < 400
    · exact .inl ⟨⟨i.val,h⟩,page_none_iff.mpr (hi.trans_le (min_le_left ..))⟩
    · have e : i = 400 := Fin.ext (by change i.val = 400; omega)
      subst i
      exact .inr (page_none_iff.mpr hi)

private theorem load_mono {a b : ℕ} {out : Array CompressedPrefix.Field}
    (h : load a = some out) (hab : a ≤ b) : load b = some out := by
  cases hb : load b with
  | some ys => rw [load_unique h hb]
  | none =>
    obtain ⟨i,hi⟩ := load_none_iff.mp hb
    have pref : kept (wordWindow fixedSeed i.val.toUInt64 a) <+:
        kept (wordWindow fixedSeed i.val.toUInt64 b) :=
      (AkitaSetupPrefixTable.wordWindow_prefix _ _ hab).filterMap _
    exact absurd (load_none_iff.mpr ⟨i,pref.length_le.trans_lt hi⟩) (by simp [h])

-- akita-types/src/proof/setup/range.rs::fill_page and jolt-algebra/src/solinas/mod.rs::sample_uniform_below.
private def fillPage (words : List ℕ) : ℕ → Option ℕ :=
  words.foldr (fun x next offset =>
    if x < Q then
      match offset with
      | 0 => some x
      | j+1 => next j
    else next offset) (fun _ => none)

private theorem fillPage_eq (words : List ℕ) (offset : ℕ) :
    fillPage words offset = (words.filter (· < Q))[offset]? := by
  induction words generalizing offset with
  | nil => simp [fillPage]
  | cons x xs ih =>
    simp only [fillPage,List.foldr_cons] at ih ⊢
    by_cases hx : x < Q <;> cases offset <;> simp [hx,ih]

private theorem page_get {index : UInt64} {budget : ℕ} {count : Fin (pageSize + 1)}
    {xs : Vector Coefficient count.val} (h : page fixedSeed index budget count = some xs)
    {j : ℕ} (hj : j < count.val) :
    fillPage (wordWindow fixedSeed index budget) j = some xs[j].val := by
  rw [fillPage_eq, ← List.getElem?_take_of_lt hj, ← page_values h, List.getElem?_map,
    Vector.getElem?_toList, Vector.getElem?_eq_getElem hj]
  rfl

private theorem load_get {budget : ℕ} {out : Array CompressedPrefix.Field}
    (h : load budget = some out) (i : Fin 1639680) :
    fillPage (wordWindow fixedSeed (i.val / 4096).toUInt64 budget) (i.val % 4096) =
      some (out[i.val]'(by rw [load_size h]; exact i.isLt)).val := by
  obtain ⟨ps,last,hps,hlast,rfl⟩ := load_iff.mp h
  simp only [assemble,Array.getElem_ofFn]
  split <;> rename_i hpage
  · exact page_get (hps ⟨_,hpage⟩) (show i.val % 4096 < 4096 by omega)
  · conv => lhs; rw [show i.val / 4096 = 400 by omega]
    exact page_get hlast (show i.val % 4096 < 1280 by omega)

-- akita-types/src/proof/setup.rs::sample_akita_setup_seed and SetupSeedPageXof::new.
private theorem seed_eq : fixedSeed.toList = createSeed.val := by
  delta fixedSeed createSeed
  simp

private theorem input_eq (i : Fin 401) :
    input fixedSeed i.val.toUInt64 =
      frame "domain" "akita/commitment/public-field-stream".toUTF8.toList ++
      frame "derivation" "shake256-paged-v1".toUTF8.toList ++
      frame "page_field_elements" (wordBytes 8 4096) ++
      frame "seed" createSeed.val ++
      frame "field" (wordBytes 32 Q).reverse ++
      frame "page" (wordBytes 8 i.val) := by
  have index : i.val.toUInt64.toNat = i.val := by
    simp
    omega
  delta input
  rw [seed_eq,index,pageSize]

open ProtogaLattice.Exec.IVC.LaneCost.KeccakMachine

private theorem candidate_byte (pageIndex : Fin 401) {budget : ℕ} (i : Fin budget) (j : Fin 8) :
    let index := pageIndex.val.toUInt64
    let bytes := shake256 (input fixedSeed index) (8 * budget)
    let candidate := (wordWindow fixedSeed index budget)[i.val]'(by
      rw [wordWindow_length]
      exact i.isLt)
    candidate < 2^64 ∧ laneByte candidate.toUInt64 j =
      bytes[8 * i.val + j.val]'(by dsimp only [bytes]; rw [AkitaSetupPrefixTable.shake_length]; omega) := by
  simp only [wordWindow,List.getElem_map,List.getElem_range]
  refine ⟨UInt64.toNat_lt _,?_⟩
  rw [Nat.toUInt64_eq,UInt64.ofNat_toNat,loadLane_byte,getElem!_pos _ _ (by
    rw [List.size_toArray,AkitaSetupPrefixTable.shake_length]
    omega),List.getElem_toArray]

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingSponge `Whiteout.BindingSponge
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingMasked `Whiteout.BindingMasked
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open CompressedArgument Whiteout.Native LaneAccCodec
attribute [local instance] Circuit.fact_nonSquare_v1

-- akita-config/src/transcript_binding.rs::transcript_instance_descriptor.
private theorem masked_seed :
    (maskedDescriptor.drop 96).take 32 =
      AkitaCommitmentDigest.sha3_256 ([1] ++ fixedSeed.toList) := by
  let words := fun xs : List ℕ => xs.flatMap (wordBytes 8)
  let seed := [1] ++ wordBytes 8 0xDEADBEEFCAFEBABE ++ List.replicate 24 0
  have digest : (AkitaCommitmentDigest.sha3_256 seed).length = 32 := by
    simp only [AkitaCommitmentDigest.sha3_256,Keccak.rateBytes,List.length_map,List.length_range]
  have tag : [1] ++ fixedSeed.toList = seed := by
    delta fixedSeed
    simp [seed]
  rw [tag]
  delta maskedDescriptor
  simp only [List.append_assoc]
  rw [show 96 = 8 + (32 + 56) by decide, ← List.drop_drop, List.drop_left'
      (show (words [6]).length = 8 by decide), ← List.drop_drop,
    List.drop_left' (show (wordBytes 32 Q).reverse.length = 32 by decide),
    List.drop_left' (show (words [1,2,3,64,0,1,4]).length = 56 by decide)]
  exact List.take_left' digest

-- akita-zk-verifier/src/sigma/verifier.rs::verify_sigma_transcript.
private theorem sigma_seed (a : FiatShamir.Prefix) (point : Chunk 20) (cm : BaseWords) (s : Sponge) :
    sigmaState a point cm s = (do
      let (_,pads,_,_,_,nonce,fm,attempt) := a
      let s := append (fixedSeed.toList ++ wordBytes 8 25256) s
      let s := append ((word.vector 32).encode pads.2 ++ (word.vector 32).encode cm) s
      let s := fields (List.ofFn point).reverse s
      let s := append (AkitaRootSponge.frame "akita/zk-sigma/v4".toUTF8.toList) s
      let s ← grind 4 nonce s
      let (rho,s) ← draw 11 s
      return (rho,append ((word.vector 32).encode fm ++ attempt.val) s)) := by
  rw [seed_eq]
  rfl

end Whiteout.SetupPages
