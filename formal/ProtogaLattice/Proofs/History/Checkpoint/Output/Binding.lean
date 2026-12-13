import ProtogaLattice.Proofs.History.Checkpoint.Output.SeedBinding

/-! # Comparing the final public digests of seed-dependent clear proof files -/

namespace ProtogaLattice.Exec.IVC.CheckpointOutputBinding
open AdaptiveFoldGame Kind14History CheckpointClearFileProducer LaneCost Protocols.IVC Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
variable (app : Application) (z w : Seed) (x y : CheckpointClearFileProducer.Arguments)

def digest (s : Submission) (seed : Seed) : Option (Fin 4 → Fin Q) := do
  let c ← s.read seed
  let p ← c.proof
  return fun j => p.fresh.2 (Fin.natAdd 4 j)

theorem digest_read (s : Submission) (z : Seed) (dig : Fin 4 → Fin Q) (hit : digest s z = some dig) :
    ∃ c, s.read z = some c ∧ ∃ p, c.proof = some p ∧ (s.key z).lane.scheme.out p.fresh = dig := by
  obtain ⟨c,hc,inner⟩ := Option.bind_eq_some_iff.mp hit
  obtain ⟨p,hp,h⟩ := Option.bind_eq_some_iff.mp inner
  exact ⟨c,hc,p,hp,Option.some.inj h⟩

def projected (app : Application) (z : Seed) (x : CheckpointClearFileProducer.Arguments) :=
  let s := submission app x
  do
    let c ← s.read z
    let p ← c.proof
    return CheckpointSeedBinding.expected s z c p

def report : Option CheckpointSeedBinding.Evidence :=
  let s := submission app x
  let t := submission app y
  if (s.key z).lane.ppElems = (t.key w).lane.ppElems then
    some (.inl (CheckpointSeedBinding.input s z,CheckpointSeedBinding.input t w))
  else do
    let a ← projected app z x
    let b ← projected app w y
    return .inr (spongePair (s.key z).lane a b)

def reported := ∃ e, report app z w x y = some e ∧ CheckpointSeedBinding.wins (submission app x) z e

theorem reports (different : z ≠ w) (dig : Fin 4 → Fin Q)
    (lx : digest (submission app x) z = some dig) (ly : digest (submission app y) w = some dig)
    (left : Kind14Verifier.verifyV1 ((submission app x).key z) x.steps x.start x.finish x.file = some ())
    (right : Kind14Verifier.verifyV1 ((submission app y).key w) y.steps y.start y.finish y.file = some ()) :
    reported app z w x y := by
  let s := submission app x
  let t := submission app y
  by_cases equal : (s.key z).lane.ppElems = (t.key w).lane.ppElems
  · exact ⟨.inl _,ite_eq_left equal,CheckpointSeedBinding.seed_prefix s z w s different,CheckpointSeedBinding.pp_collision s z w equal⟩
  obtain ⟨c,hc,p,hp,hd⟩ := digest_read s z dig lx
  obtain ⟨d,hk,q,hq,he⟩ := digest_read t w dig ly
  obtain ⟨ha,hr⟩ := CheckpointSeedBinding.accepted_hash s z c p hc hp left
  obtain ⟨hb,hs⟩ := CheckpointSeedBinding.accepted_hash t w d q hk hq right
  let a := CheckpointSeedBinding.expected s z c p
  let b := CheckpointSeedBinding.expected t w d q
  have neq : a ≠ b := fun same => equal (congrArg HashInput.key same)
  refine ⟨.inr (spongePair (s.key z).lane a b),?_,spongePair_width (List.ofFn z) app a b,spongePair_wins (s.key z).lane rfl rfl rfl rfl a b hr hs neq
    (ha.symm.trans (hd.trans (he.symm.trans hb)))⟩
  have get₁ : projected app z x = some a := by
    change (s.read z >>= fun c => c.proof >>= fun p => some (CheckpointSeedBinding.expected s z c p)) = _
    simp only [hc,Option.bind_eq_bind,Option.bind_some,hp,a]
  have get₂ : projected app w y = some b := by
    change (t.read w >>= fun d => d.proof >>= fun q => some (CheckpointSeedBinding.expected t w d q)) = _
    simp only [hk,Option.bind_eq_bind,Option.bind_some,hq,b]
  change (if (s.key z).lane.ppElems = (t.key w).lane.ppElems then _ else _) = _
  simp only [ite_eq_right equal,get₁,get₂,Option.bind_eq_bind,Option.bind_some,Option.pure_def,s]

end ProtogaLattice.Exec.IVC.CheckpointOutputBinding
