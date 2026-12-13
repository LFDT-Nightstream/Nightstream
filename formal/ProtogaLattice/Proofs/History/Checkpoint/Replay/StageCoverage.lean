import ProtogaLattice.Proofs.History.Checkpoint.Replay.StageInput

/-! # Locating a fixed-candidate hit in the original query log -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame Math Relations Protocols Protocols.IVC RoK FoldSegment Finset ChallengeWords
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

abbrev Log := Input → Word → Prop

variable (log : Log) {seed : List UInt8} {s : Statement seed} (cert : Certificate seed s)

def loggedRound {n : ℕ} (p : Prior (n+1)) (g : Polynomial E) (r : E) : Prop :=
  ∃ b, log (.sumcheck p g) b ∧ scalar b = r

def loggedField (pr : Strategy) (π : Front) : Prop :=
  let (a,b,γ,r) := π.1
  let front := pr.rp 0
  (∃ t, log .fresh t ∧ high t = a) ∧
  (∃ t, log .running t ∧ low t = b) ∧
  (∃ t, log (.batch a b) t ∧ scalar t = γ) ∧
  RoundsSeen (loggedRound log) (.start a b γ) (front.sc a b γ) r ∧
  ∃ t, log (.reads b r (front.v1 a b γ r) (front.v0 a b γ r)) t ∧ mix t = π.2

def stacked (pr : Strategy) (π : Front) : Stacked :=
  let (a,b,γ,r) := π.1
  let front := pr.rp 0
  ⟨b,r,π.2,front.Y1 a b γ r π.2,front.Y0 a b γ r π.2⟩

def CoveredAt (pr : Strategy) (p : Prefix) (F : Fin 1 → Math.NegaQ Q 64) : Prop :=
  let z := stacked pr p.1.1
  loggedField log pr p.1.1 ∧
  (∃ b, log (.sigma z) b ∧ ringValue b = p.1.2) ∧
  ∃ b, log (.alpha z p.1.2 p.2.1 F) b ∧ ringValue b = p.2.2

def Covered : Prop := CoveredAt log cert.prover cert.pre (coeff cert)

def marked (s : Statement seed) (w : Openings) : Prop :=
  ∃ i b, log i b ∧ fails s w i b

theorem field_marked (s : Statement seed) (w : Openings) (pr : Strategy) (π : Front)
    (covered : loggedField log pr π) (hit : fieldHit seed s pr π w) : marked log s w := by
  obtain ⟨⟨a,b,γ,r⟩,lam⟩ := π
  obtain ⟨⟨u,hu,eu⟩,⟨v,hv,ev⟩,⟨t,ht,et⟩,sc,⟨l,hl,el⟩⟩ := covered
  rcases hit with left | right | batch | rounds | mix
  · refine ⟨_,_,hu,?_⟩
    rw [fails,eu]
    exact left
  · refine ⟨_,_,hv,?_⟩
    rw [fails,ev]
    exact right
  · refine ⟨_,_,ht,?_⟩
    rw [fails]
    rw [et]
    exact batch
  · have deg := (sumcheck_bounds seed s w a b γ).1
    rw [deg] at rounds
    have start : SumcheckSegment.hit fieldChallenges (fun _ : Fin 25 => 8)
        (polynomial s w (.start a b γ)) (incoming s (.start a b γ)) ((pr.rp 0).sc a b γ) r := by
      rw [polynomial,incoming]
      exact rounds
    obtain ⟨_,_,_,_,⟨_,seen,eq⟩,inside⟩ := find_round s w (loggedRound log) _ _ _ sc start
    refine ⟨_,_,seen,?_⟩
    rw [fails,eq]
    exact inside
  · refine ⟨_,_,hl,?_⟩
    rw [fails]
    rw [el]
    exact mix

theorem hit_marked (w : Openings) (covered : Covered log cert) (hit : Hit cert w) :
    marked log s w := by
  obtain ⟨front,⟨_,hs,es⟩,⟨_,ha,ea⟩⟩ := covered
  rcases hit with initial | sigma | alpha
  · exact field_marked log s w _ _ front initial
  · refine ⟨_,_,hs,?_⟩
    rw [fails,es]
    exact sigma
  · refine ⟨_,_,ha,?_⟩
    rw [fails,ea]
    exact alpha

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
