import ProtogaLattice.Proofs.IVC.Verifier.Key.BoundedPreparation
import ProtogaLattice.Proofs.IVC.Verifier.Key.Layout.CompactDimension

/-!
# The sparse CCS used by an honest fold at an arbitrary v1 column exponent
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverSetup

open Circuit CompilerModel CompilerCCS KeyCCSAssembly

def occupied (s : KeyInput) := v1LaneFirstColumn + s.app.block.k

theorem span_budget (xs : List Span) : xs.length ≤ spanLanes 41 xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.length_cons,spanLanes_cons]
    cases x <;> simp only [Span.width] <;> omega

theorem occupied_fits (s : KeyInput) : occupied s ≤ 2^25 := by
  have fit := ((v1LaneFits_iff_first s.app.room _ _).mp s.app.fits)
  have n := span_budget s.app.spans
  rcases fit with ⟨_,_,len,layout⟩
  unfold spanElements v1LaneFirstColumn at layout
  unfold occupied v1LaneFirstColumn
  omega

def clipped (s : KeyInput) : BoundedKeyInput :=
  let h : 4+4<2^25 := by decide
  let fit := ((v1LaneFits_iff_first s.app.room _ _).mp s.app.fits)
  ⟨⟨s.seed,⟨25,h,s.app.block,s.app.spans,(v1LaneFits_iff_first h _ _).mpr
    ⟨fit.1,occupied_fits s,fit.2.2⟩⟩⟩,by change 25≤30; decide⟩

def forms (s : KeyInput) (l : Fin 4) := ((placed s).map (Row.shift 9)).map (select l)

theorem form_support (s : KeyInput) (l : Fin 4) (f : Lin Params.v1Modulus) (hf : f ∈ forms s l) :
    f.DependsBelow (occupied s) := by
  simp only [forms,placed,List.map_map,Function.comp_def] at hf
  obtain ⟨r,_,rfl⟩ := List.mem_map.mp hf
  have eq : select l ((r.place s.app.block.width (blockColumn 4 17 (v1LaneFirstColumn-9))).shift 9) =
      KeyPlacedCoefficient.placed s.app.block.width (select l r) := by fin_cases l <;> rfl
  rw [eq]
  apply Lin.dependsBelow_of_terms
  intro t ht
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp ht
  obtain ⟨z,hz,rfl⟩ := List.mem_map.mp hp
  have bound := (List.mem_filter.mp hz).2
  simp only [decide_eq_true_eq] at bound
  change z.1 ≠ 0 ∧ z.1 < 9+s.app.block.k at bound
  change blockColumn 4 17 (v1LaneFirstColumn-9) z.1 + 9 < occupied s
  unfold blockColumn occupied v1LaneFirstColumn
  split <;> omega

theorem application_words (s : KeyInput) (l : Fin 4) :
    let fs := forms s l
    let cs := (linRows v1LaneFirstRow fs : List (FqCell Params.v1Modulus (2^25) (occupied s)))
    (appCells s l).length = cs.length ∧ (appCells s l).flatMap KeyCCSWords.cellWords = cs.flatMap KeyCCSWords.cellWords := by
  have room : occupied s ≤ Cols s := ((v1LaneFits_iff_first s.app.room _ _).mp s.app.fits).2.1
  have pos : 0<occupied s := by unfold occupied v1LaneFirstColumn; omega
  have narrow := linRows_castLE (n:=2^25) room pos v1LaneFirstRow (forms s l) (form_support s l)
  change appCells s l = _ at narrow
  rw [narrow]
  exact ⟨List.length_map _,List.flatMap_map ..⟩

theorem sparse_words (s : KeyInput) (l : Fin 4) :
    KeyCCSWords.matrixWords s l = KeyCCSWords.matrixWords (clipped s).val l := by
  have a := application_words s l
  have b := application_words (clipped s).val l
  unfold KeyCCSWords.matrixWords
  simp only [List.length_append,List.flatMap_append,package,FqCCS.padCols,List.length_map,List.flatMap_map,
    a.1,a.2,b.1,b.2]
  rfl

theorem ccs_tail (s : KeyInput) : (ccsWords s.lane.dk.cs).drop 2 = (ccsWords (clipped s).val.lane.dk.cs).drop 2 := by
  rw [KeyCCSWords.words,KeyCCSWords.words]
  simp only [List.cons_append,List.nil_append,List.drop_succ_cons,List.drop_zero]
  rw [funext (sparse_words s)]

theorem digest_words (s : KeyInput) : KeyDigestInput.words s = KeyDigestInput.setup s ++
    ([2^25,Cols s] ++ ((ccsWords (clipped s).val.lane.dk.cs).drop 2 ++ s.lane.layWords)) := by
  have split : ccsWords s.lane.dk.cs = [2^25,Cols s] ++ (ccsWords s.lane.dk.cs).drop 2 := by
    rw [KeyCCSWords.words]; simp
  unfold KeyDigestInput.words
  conv_lhs => rw [split,ccs_tail]
  simp only [List.append_assoc]

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverSetup
