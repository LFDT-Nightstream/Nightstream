import ProtogaLattice.Proofs.Folding.Lane.Extraction.Retry.Blocks
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Cycle
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Extraction

/-!
# Replaying the public-coin v1 fold with short private randomness
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.ShortExtraction

open AdaptiveFoldGame Protocols Protocols.IVC Finset Fintype
open scoped BigOperators

set_option maxRecDepth 3000

local notation "C" => Params.nega64ChallengeSet.C

noncomputable def prefixes : Finset Prefix :=
  (stackPaths fieldChallenges 6 25 3 ×ˢ C) ×ˢ C ×ˢ C

def rowOf (y : Path) : Prefix := (y.1,y.2.1,y.2.2.1)
noncomputable def join (p : Prefix) (x : Fin (Finset.card C)) : Path := (p.1,p.2.1,p.2.2,(Cycle.challenge x).val)

def separate {α β γ : Type} (G : Finset α) (H : Finset β) (e : γ ≃ ↥H) :
    ↥(stepTuples G H) ≃ ↥(G ×ˢ H ×ˢ H) × γ where
  toFun := fun ⟨(g,a,b,c),h⟩ => by
    have all := mem_product.mp h
    have ab := mem_product.mp all.2
    have bc := mem_product.mp ab.2
    exact (⟨(g,a,b),mem_product.mpr ⟨all.1,mem_product.mpr ⟨ab.1,bc.1⟩⟩⟩,e.symm ⟨c,bc.2⟩)
  invFun := fun (⟨(g,a,b),h⟩,i) => by
    have all := mem_product.mp h
    have ab := mem_product.mp all.2
    exact ⟨(g,a,b,(e i).val),mem_product.mpr ⟨all.1,mem_product.mpr ⟨ab.1,mem_product.mpr ⟨ab.2,(e i).property⟩⟩⟩⟩
  left_inv := by
    rintro ⟨⟨g,a,b,c⟩,h⟩
    apply Subtype.ext
    simp only [Equiv.apply_symm_apply]
  right_inv := by
    rintro ⟨⟨⟨g,a,b⟩,h⟩,i⟩
    exact Prod.ext rfl (e.symm_apply_apply i)

noncomputable def rows : ↥paths ≃ ↥prefixes × Fin (Finset.card C) :=
  separate (stackPaths fieldChallenges 6 25 3 ×ˢ C) C Cycle.enumeration

noncomputable def width := sampleWidth (RetryBlocks.choices paths.card) 128
abbrev Coins := Fin width → Bool

theorem tape_bound : width < 2^27 := RetryBlocks.tape_bits

noncomputable def privateTape (b : Coins) := RetryBlocks.sample (card_pos.mpr paths_nonempty) b

abbrev Index := Fin (121*2^122)

def drawIndex : Index ≃ Fin 121 × (Fin 122 → Bool) :=
  finProdFinEquiv.symm.trans ((Equiv.refl _).prodCongr (bitIndex 122).symm)

noncomputable def retry (b : Coins) (i : Index) : ↥paths :=
  let ei := drawIndex i
  RetryBlocks.pathAt (privateTape b) ei.1 ei.2

variable (seed : List UInt8) (s : Statement seed) (pr : Strategy)

noncomputable def candidate (t : RewindTape) (b : Coins) (i : Index) :=
  collisionVector seed s pr t (retry b i).val

open Classical in
noncomputable def output (t : RewindTape) (b : Coins) : List Bool :=
  if validPair seed s pr t then openingEncoding.encode (pairEvidence seed s pr t) else
  if found : ∃ i, concreteBreak seed s (candidate seed s pr t b i) then
    openingEncoding.encode (breakEvidence (candidate seed s pr t b (Fin.find _ found)))
  else []

theorem from_pair (t : RewindTape) (b : Coins) (cap : s.2.folds<64) (v : validPair seed s pr t) :
    recovered seed s (output seed s pr t b) := by
  classical
  rw [output,ite_eq_left v]; exact valid_pair_recovered seed s pr cap t v

theorem from_break (t : RewindTape) (b : Coins) (cap : s.2.folds<64)
    (found : ∃ i, concreteBreak seed s (candidate seed s pr t b i)) : recovered seed s (output seed s pr t b) := by
  classical
  by_cases v : validPair seed s pr t
  · exact from_pair seed s pr t b cap v
  · rw [output,ite_eq_right v,dite_eq_left found]
    exact break_recovered seed s _ (Fin.find_spec found)

open Classical in
noncomputable def selectRewind (y : Path) : Option RewindTape :=
  if accepts seed s pr y then
    if good : y.2.2.2 ∈ C then
      let p := rowOf y
      let x := PathIndex.rankRing ⟨y.2.2.2,good⟩
      if Cycle.wins seed s pr p x then some (Cycle.rewind p x) else none
    else none
  else none

theorem rejected (y : Path) (h : ¬accepts seed s pr y) : selectRewind seed s pr y = none := by
  classical
  rw [selectRewind,ite_eq_right h]

open Classical in
theorem select_join (p : Prefix) (x : Fin (Finset.card C)) (accepted : accepts seed s pr (join p x)) :
    selectRewind seed s pr (join p x) =
      if Cycle.wins seed s pr p x then some (Cycle.rewind p x) else none := by
  rw [selectRewind,ite_eq_left accepted,dite_eq_left (show (join p x).2.2.2 ∈ C from (Cycle.challenge x).property)]
  change (if Cycle.wins seed s pr p (PathIndex.rankRing (Cycle.challenge x)) then
    some (Cycle.rewind p (PathIndex.rankRing (Cycle.challenge x))) else none) = _
  rw [PathIndex.read_ring]

theorem failed_rewind (p : Prefix) (x : Fin (Finset.card C)) (lost : ¬ Cycle.wins seed s pr p x) :
    selectRewind seed s pr (join p x) = none := by
  classical
  by_cases ok : accepts seed s pr (join p x)
  · rw [select_join seed s pr p x ok,ite_eq_right lost]
  · exact rejected seed s pr _ ok

noncomputable def onPath (y : Path) (b : Coins) : List Bool :=
  (selectRewind seed s pr y).elim [] (fun t => output seed s pr t b)

theorem no_retry (y : Path) (noTape : selectRewind seed s pr y = none) (b : Coins) :
    onPath seed s pr y b = [] := by rw [onPath,noTape]; rfl

theorem on_join (p : Prefix) (x : Fin (Finset.card C)) (accepted : accepts seed s pr (join p x))
    (won : Cycle.wins seed s pr p x) (b : Coins) :
    onPath seed s pr (join p x) b = output seed s pr (Cycle.rewind p x) b := by
  classical
  rw [onPath,select_join seed s pr p x accepted,ite_eq_left won]; rfl

def framed {α : Type} (enc : Encoding α) (emit : List UInt8 → List Bool → α → List Bool) (input : List Bool) :=
  (do
    let (inner,pathBits) ← readFrame input
    let (setupBits,tapeBits) ← readFrame inner
    let z ← readOctets setupBits
    let y ← enc.decode pathBits
    return emit z tapeBits y).getD []

theorem frame_replay {α : Type} (enc : Encoding α) (emit : List UInt8 → List Bool → α → List Bool)
    (z : List UInt8) (tape : List Bool) (y : α) :
    framed enc emit (extractorInput (extractorInput (seedBits z) tape) (enc.encode y)) = emit z tape y := by
  simp only [framed,readFrame_encode,Option.bind_eq_bind,Option.bind_some,readOctets_seedBits,
    (enc.canonical _ _).mpr rfl,Option.pure_def,Option.getD_some]

noncomputable def extract {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) : Run (fun _ => width) := fun input b =>
  framed wire.path (fun z tape y =>
    let r := fun i : Fin (bits (seedBits z).length) => tape.getD i.val false
    onPath z (A.statement z r) (A.strategy z r) y b) input

theorem replay {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) (r : Fin (bits (seedBits seed).length) → Bool)
    (y : Path) (b : Coins) :
    extract wire A (extractorInput (extractorInput (seedBits seed) (List.ofFn r)) (wire.path.encode y)) b =
      onPath seed (A.statement seed r) (A.strategy seed r) y b := by
  have tape : (fun i : Fin (bits (seedBits seed).length) => (List.ofFn r).getD i.val false) = r := by
    funext i; simp [List.getD_eq_getElem?_getD]
  simp only [extract,frame_replay,tape]

end ProtogaLattice.Exec.IVC.InteractiveGame.ShortExtraction
