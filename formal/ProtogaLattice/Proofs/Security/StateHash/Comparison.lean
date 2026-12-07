import ProtogaLattice.Proofs.Security.StateHash.FixedPairDensity
import ProtogaLattice.Proofs.Security.StateHash.Cardinality

/-!
# The deployed state hash and uniform functions on 17-word messages

DR-008 and DR-018 A2. The fixed state-message pair is existential and is chosen
independently of the ideal function.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StateHashComparison

open Protocols.IVC Circuit FramedStateHash
attribute [local instance] fact_nonSquare_v1

theorem common_state_pair (a : Application) :
    ∃ p : SpongePair, p.domain = .state ∧ p.AtDomainWidth ∧ p.Wins := by
  obtain ⟨v,w,ne,collide⟩ := family_collision a
  let x := family [] a v
  let y := family [] a w
  have diff : x ≠ y := fun h => ne (family_injective [] a h)
  have xCount : x.iteration < Params.v1Modulus := (show 0 < Params.v1Modulus by decide)
  have yCount : y.iteration < Params.v1Modulus := (show 0 < Params.v1Modulus by decide)
  have win := spongePair_wins (a.lane []) rfl rfl rfl rfl x y xCount yCount diff (collide [])
  have distinct : (a.lane []).stateElems x ≠ (a.lane []).stateElems y := by
    intro eq
    obtain ⟨_,_,start,current,_⟩ := (a.lane []).stateElems_eq xCount yCount eq
    exact ne (Prod.ext start (congrFun current (0 : Fin 4)))
  exact ⟨_,by simp [spongePair,distinct],spongePair_width [] a x y,win⟩

abbrev StateMessage := Fin 17 → Fin Params.v1Modulus

/-- A pair of valid-width state messages collides under the deployed tag. Its collision
probability is exactly q⁻⁴ when the same pair is evaluated by a uniform random function. -/
theorem fixed_pair (a : Application) :
    ∃ x y : StateMessage, x ≠ y ∧
      Duplex.hash Duplex.v1 HashDomain.state.tag (List.ofFn x) 4 =
        Duplex.hash Duplex.v1 HashDomain.state.tag (List.ofFn y) 4 ∧
      Compression.Game.chance (fun f : StateMessage → Fin 4 → Fin Params.v1Modulus => f x = f y) =
        1 / (Params.v1Modulus : ℝ)^4 := by
  obtain ⟨⟨domain,left,right⟩,rfl,widths,win⟩ := common_state_pair a
  obtain ⟨leftWidth,rightWidth⟩ := widths
  have asWords (xs : List (Fin Params.v1Modulus)) {n : ℕ} (width : xs.length = n) :
      ∃ x : Fin n → Fin Params.v1Modulus, List.ofFn x = xs := by
    subst n
    exact ⟨xs.get,List.ofFn_get xs⟩
  obtain ⟨x,rfl⟩ := asWords left (n := 17) leftWidth
  obtain ⟨y,rfl⟩ := asWords right (n := 17) rightWidth
  have different : x ≠ y := fun h => win.1 (congrArg List.ofFn h)
  exact ⟨x,y,different,win.2,FixedPairDensity.v1_chance x y different⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StateHashComparison
