import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Cycle

/-!
# Computing one collision candidate from the cached rewind pair and one fresh transcript
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Candidate

open Protocols Math Finset

set_option maxRecDepth 3000

def fromThree {R : Type*} [CommRing R] {m : ℕ} (c c' r : R) (a b v : Fin m → R) :=
  (c-c') • (v-a) + (c-r) • (a-b)

theorem cleared {R : Type*} [CommRing R] {m : ℕ} (w : (Fin 1 → R) → Fin m → R)
    (c c' r : R) (v : Fin m → R) (unit : IsUnit (c-c')) :
    rewindCollision w (fun _ => c) (fun _ => c') (fun _ => r) v =
      fromThree c c' r (w fun _ => c) (w fun _ => c') v := by
  classical
  let f : Fin 1 → R := fun _ => c
  let g : Fin 1 → R := fun _ => c'
  let slope := rewindOpening w f g 0
  have update : Function.update f 0 (g 0) = g := by ext i; fin_cases i; simp [g]
  have hs : (c-c') • slope = w f - w g := by
    simpa only [slope,update] using (smul_rewindOpening (w := w) (c := f) (c' := g) (j := 0) unit)
  change rewindCollision w f g _ v = _
  unfold rewindCollision rewindSlack rewindExtract
  simp only [Fin.sum_univ_one,Fin.prod_univ_one,Fin.cons_zero,Fin.cons_succ]
  change (c-c') • (v - (w f - c • slope + r • slope)) = fromThree c c' r (w f) (w g) v
  have inner : v - (w f - c • slope + r • slope) = (v-w f) + (c-r) • slope := by rw [sub_smul]; abel
  rw [inner,smul_add,smul_comm (c-c') (c-r),hs,fromThree]

theorem from_transcripts (seed : List UInt8) (s : Statement seed) (pr : Strategy) (p : Prefix)
    (i : Fin Params.nega64ChallengeSet.C.card) (won : Cycle.wins seed s pr p i) (y : Path) :
    let c := (Cycle.challenge i).val
    let t := Cycle.rewind p i
    let c' := secondChallenge seed s pr t
    collisionVector seed s pr t y = fromThree c c' y.2.2.2
      (transcript pr (p.1,p.2.1,p.2.2,c)).opening.w
      (transcript pr (p.1,p.2.1,p.2.2,c')).opening.w (transcript pr y).opening.w := by
  dsimp only
  have second := Cycle.second seed s pr p i won
  have unit := Params.nega64ChallengeSet.isUnit_sub _ (Cycle.challenge i).property _ second.1 second.2.1.symm
  exact cleared _ _ _ _ _ unit

end ProtogaLattice.Exec.IVC.InteractiveGame.Candidate
