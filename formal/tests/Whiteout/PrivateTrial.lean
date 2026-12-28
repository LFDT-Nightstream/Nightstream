import tests.Whiteout.PrivateCompletion
import tests.Whiteout.PrivateRing

/-! # Replacing the joint image distribution and the accepted response law -/

namespace Whiteout.PrivateTrial
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
open ProtogaLattice.Exec.IVC.DirectFresh Whiteout.Execution Whiteout.Privacy
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule Game.finite
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`PrivateCompletion,`PrivateLaw,`PrivateRing,`BindingPrefix,`SetupProfile] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev Mask := Fin 63 → E
private abbrev Early := Slots E
private abbrev View (Side Extra : Type) := AttemptView Bytes (Side × Option Extra)

private structure Procedure (Extra : Type) where
  setup : Loaded
  bounds : Sigma.Bounds ChallengeRing (Vec slices)
  render : Render
  pcs : Request → Game (Recorded Opening.Completion Extra)

private def Procedure.profile {Extra : Type} (k : Procedure Extra) : Profile :=
  concrete k.setup k.bounds

private structure PublicLaw (Side : Type) where
  images : Game Images
  answers : Images → PublicRounds → Late → ExtRing → Game (Recorded Answer Side)

private structure Issuance (Side : Type) where
  witness : ℕ → ZMod Q
  images : Early → Late → Mask → Game Images
  clear : Early → Images → PublicRounds → Late → Late
  causal : ∀ a x t, CausalTail (clear a x t)
  square : Early → Late → Images → Mask → ExtRing
  answers : Early → Late → Mask → Images → Game (Recorded Answer Side)

private def Fresh (f : Mask → ExtRing) :=
  ∀ see : ExtRing → ℝ, average (fun g => see (f g)) = average (fun g => see (zeroRing g))

private theorem native_fresh (rel : Residual.Relation E) (pre : Native.Prefix) (rho : Fin 11 → E)
    (p : Native.Linear slices (Vec 340)) (s y : Mask → Vec slices)
    (aligned : Aligned rel) (valid : Decoded rel pre (s 0))
    (mask : ∀ x, packed 99 24 (1,s x) = zeroRing x) (fixed : FixedRows rel pre s) :
    Fresh (fun g => (p.commit rel pre rho (s g) (y g)).e2) :=
  e2_uniform rel pre rho p s y aligned valid mask fixed

variable {n : ℕ} (r : Joint.Registered n) (shape : CreateProfile r.batches r.profile.wVars)
    {Side Extra : Type} (k : Procedure Extra) (sim : PublicLaw Side) (src : Issuance Side)

private def post (x : Images) (t : PublicRounds) (w : Late) (square : ExtRing)
    (v : Recorded Answer Side) : Game (View Side Extra) :=
  let reg := registration r shape
  (finish reg k.pcs (query k.profile reg (coefficients r shape) k.render x t w square) v).map
    (AttemptView.mk (header k.profile x) t)

private def rounds (a : Early) (x : Images) : PublicRounds :=
  let h := header k.profile x
  prove r shape h.1 h.2 src.witness a

private def wires (a : Early) (l : Late) (x : Images) : Late :=
  transmit (src.causal a x (rounds r shape k src a x)) l

private def actual : Game (View Side Extra) :=
  Game.uniform fun a => Game.uniform fun l => Game.uniform fun g =>
    (src.images a l g).bind fun x =>
      (src.answers a l g x).bind (post r shape k x (rounds r shape k src a x)
        (wires r shape k src a l x) (src.square a l x g))

private def ideal (x : Images) (t : PublicRounds) (w : Late) (e : ExtRing) :=
  (sim.answers x t w e).bind (post r shape k x t w e)

private def simulate : Game (View Side Extra) :=
  sim.images.bind fun x => Game.uniform fun wire : Early =>
    let h := header k.profile x
    let t := ((session r shape h.1 h.2).read wire).map (wire, ·)
    Game.uniform fun w => Game.uniform fun g =>
      ideal r shape k sim x t w (zeroRing g)

private def bridge (a : Early) (l : Late) (g : Mask) :=
  sim.images.bind fun x => ideal r shape k sim x (rounds r shape k src a x)
    (wires r shape k src a l x) (src.square a l x g)

private def responseLoss (a : Early) (l : Late) (g : Mask) (x : Images) :=
  deficit (src.answers a l g x)
    (sim.answers x (rounds r shape k src a x) (wires r shape k src a l x) (src.square a l x g))

private def cost (a : Early) (l : Late) (g : Mask) :=
  (src.images a l g).mean (responseLoss r shape k sim src a l g) +
    deficit (src.images a l g) sim.images

private def loss :=
  average fun a => average fun l => average fun g => cost r shape k sim src a l g

private theorem uniform_cost {X Y : Type} [Fintype X] [Nonempty X] {a b : X → Game Y}
    (d : X → ℝ) (h : ∀ x, Close (a x) (b x) (d x)) :
    Close (Game.uniform a) (Game.uniform b) (average d) := by
  intro f hf
  rw [Game.mean_uniform,Game.mean_uniform]
  unfold average
  rw [← sub_div,abs_div,abs_of_nonneg (Nat.cast_nonneg (Fintype.card X) : (0 : ℝ) ≤ _),
    ← Finset.sum_sub_distrib]
  exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun x _ => h x f hf)) (Nat.cast_nonneg _)

private def hybrid := Game.uniform fun a => Game.uniform fun l =>
  Game.uniform (bridge r shape k sim src a l)

private theorem replace_laws :
    Close (actual r shape k src) (hybrid r shape k sim src) (loss r shape k sim src) := by
  apply uniform_cost
  intro a
  apply uniform_cost
  intro l
  apply uniform_cost
  intro g
  apply (joint (src.images a l g) sim.images).bind
  intro x
  exact process (joint _ _) _

private theorem mean_three {X : Type} (f : Early → Late → Mask → Game X) (see : X → ℝ) :
    (Game.uniform fun a => Game.uniform fun l => Game.uniform (f a l)).mean see =
      average fun a => average fun l => average fun g => (f a l g).mean see := by
  rw [Game.mean_uniform]
  apply congrArg average
  funext a
  rw [Game.mean_uniform]
  apply congrArg average
  funext l
  exact Game.mean_uniform _ _

private theorem hybrid_mean (mask : ∀ a l x, Fresh (src.square a l x))
    (see : View Side Extra → ℝ) :
    (hybrid r shape k sim src).mean see = (simulate r shape k sim).mean see := by
  rw [hybrid,mean_three,simulate,Game.mean_bind]
  conv_lhs => simp only [bridge,Game.mean_bind,switch]
  apply congrArg sim.images.mean
  funext x
  rw [mean_three]
  let h := header k.profile x
  let test := fun t w e => (ideal r shape k sim x t w e).mean see
  have inner (a : Early) (l : Late) := mask a l x
    (test (rounds r shape k src a x) (wires r shape k src a l x))
  change average (fun a => average (fun l => average (fun g =>
      test (rounds r shape k src a x) (wires r shape k src a l x) (src.square a l x g)))) = _
  simp only [inner]
  let observe := fun t => average fun w => average fun g => test t w (zeroRing g)
  refine Eq.trans (b := average fun a => observe (rounds r shape k src a x)) ?_ ?_
  · apply congrArg average
    funext a
    exact late_uniform (src.causal a x (rounds r shape k src a x)) (fun w =>
      average fun g => test (rounds r shape k src a x) w (zeroRing g))
  · exact issue_uniform shape r.split.group r.weights (publicTable r) (session r shape h.1 h.2)
      (RegisteredLanes.embedTable src.witness) observe

private theorem trial (mask : ∀ a l x, Fresh (src.square a l x)) :
    Close (actual r shape k src) (simulate r shape k sim) (loss r shape k sim src) := by
  intro f hf
  rw [← hybrid_mean r shape k sim src mask]
  exact replace_laws r shape k sim src f hf

end
end Whiteout.PrivateTrial
