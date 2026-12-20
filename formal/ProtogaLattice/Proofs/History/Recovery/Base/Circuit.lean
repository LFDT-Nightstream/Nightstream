import ProtogaLattice.Proofs.History.Recovery.Base.Failure

/-! # Recovering a one-step history or state-hash collision from a satisfying assignment -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseCircuit
open Protocols.IVC AdaptiveFoldGame CheckpointBaseOpening
attribute [local instance] Circuit.fact_nonSquare_v1

def verdict {T : Types} (equal : DecidableEq (HashInput T)) (expected : HashInput T)
    (inp : Input T) (out : Output T) : Extraction T :=
  letI := equal
  if inp.next out = expected then .history [inp.witness] else .collision expected (inp.next out)

theorem verdict_valid {T : Types} (S : Scheme T) (R : Relations T) {P : Type} (claim : Claim T P)
    (one : claim.steps = 1) (U : T.Running) (inp : Input T) (out : Output T)
    (equal : DecidableEq (HashInput T)) (tr : S.Transition inp out)
    (hashed : S.hash ⟨S.key,1,claim.z0,claim.zn,U⟩ = out.x) :
    (verdict equal ⟨S.key,1,claim.z0,claim.zn,U⟩ inp out).Valid S R claim := by
  obtain ⟨valid,next,digest,hcase⟩ := tr
  unfold verdict
  split
  next same =>
    simp only [Input.next, HashInput.mk.injEq] at same
    obtain ⟨_,it,z0,zn,_⟩ := same
    have start : inp.zi = inp.z0 := hcase.elim (fun h => h.2.1) (fun h => by omega)
    exact ⟨one.symm,⟨by simpa only [start,z0] using valid,trivial⟩,by simpa only [List.foldl_cons,List.foldl_nil,←z0,←start,←next] using zn⟩
  next different => exact ⟨Ne.symm different,hashed.trans digest⟩

variable (a : Application) (seed : List UInt8)

def readAssignment (z0 zn : (a.lane seed).types.State) (running : (a.lane seed).types.Running)
    (publicState : Fin 8 → Fin Params.v1Modulus) (w : (a.lane seed).types.FreshWitness) :
    Option (Extraction (a.lane seed).types) :=
  let X := a.lane seed
  let z := pubZC X.lay X.dk.cs publicState w
  if X.dk.cs.satC z then
    let io := (v1LaneLayout a.room seed a.block a.spans).read z
    some (verdict (PhysicalPendingUpdate.hashInputEquality a seed)
      ⟨X.ppElems,1,z0,zn,running⟩ io.1 io.2)
  else none

def read (claim : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) : Option (Extraction (a.lane seed).types) :=
  if claim.steps = 1 then claim.proof.bind fun p =>
    readAssignment a seed claim.z0 claim.zn p.running p.fresh.2 (fromProof a seed p)
  else none

def satisfies (p : FinalProof (a.lane seed).types (a.lane seed).types.RunningWitness) : Bool :=
  let X := a.lane seed
  X.dk.cs.satC (pubZC X.lay X.dk.cs p.fresh.2 (fromProof a seed p))

theorem selects {α β : Type} (p : Option α) (test : α → Bool) (out : α → β) :
    (p.bind (fun x => if test x then some (out x) else none)).isSome = true ↔
      ∃ x, p = some x ∧ test x = true := by
  cases p with
  | none => simp
  | some x => cases h : test x <;> simp [h]

theorem returned (claim : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (one : claim.steps = 1) :
    (read a seed claim).isSome = true ↔ ∃ p, claim.proof = some p ∧ satisfies a seed p = true := by
  rw [read,ite_eq_left one]
  exact selects claim.proof (satisfies a seed) (fun p =>
    let X := a.lane seed
    let z := pubZC X.lay X.dk.cs p.fresh.2 (fromProof a seed p)
    let io := (v1LaneLayout a.room seed a.block a.spans).read z
    verdict (PhysicalPendingUpdate.hashInputEquality a seed) ⟨X.ppElems,1,claim.z0,claim.zn,p.running⟩ io.1 io.2)

attribute [local irreducible] fromProof verdict
set_option maxRecDepth 5000 in
theorem checked_of_hash (claim : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (bound : ∀ p, claim.proof = some p → (a.scheme seed).out p.fresh =
      (a.scheme seed).hash ⟨(a.scheme seed).key,1,claim.z0,claim.zn,p.running⟩) (e : Extraction (a.lane seed).types) (hit : read a seed claim = some e) :
    e.Valid (a.scheme seed) (a.relation seed) claim ∧ counterSafe (.done e) := by
  let X := a.lane seed
  by_cases one : claim.steps = 1
  · cases hp : claim.proof with
    | none => simp [read,one,hp] at hit
    | some p =>
      let z := pubZC X.lay X.dk.cs p.fresh.2 (fromProof a seed p)
      let io := (v1LaneLayout a.room seed a.block a.spans).read z
      by_cases sat : X.dk.cs.satC z = true
      · have h : verdict (PhysicalPendingUpdate.hashInputEquality a seed)
            ⟨X.ppElems,1,claim.z0,claim.zn,p.running⟩ io.1 io.2 = e := by
          rw [read,ite_eq_left one,hp,Option.bind_some] at hit
          change (if X.dk.cs.satC z then some _ else none) = some e at hit
          exact Option.some.inj ((ite_eq_left sat).symm.trans hit)
        subst e
        obtain ⟨tr,output,_,bounded⟩ := Circuit.laneFprime_v1_sound a.room seed a.block a.spans a.fits
          z (pubZC_zero X.lay X.dk.cs p.fresh.2 _) sat
        have outputHash := bound p hp
        have hashed : X.scheme.hash ⟨X.scheme.key,1,claim.z0,claim.zn,p.running⟩ = io.2.x := by
          refine outputHash.symm.trans ?_
          funext j
          change p.fresh.2 (Fin.natAdd X.dk.cs.w j) = _
          exact ((congrFun (pubOf_pubZC X.lay X.dk.cs X.dk.two_w_lt p.fresh.2 _) _).symm.trans (congrFun output j))
        refine ⟨verdict_valid X.scheme _ claim one _ _ _ _ tr hashed,?_⟩
        unfold verdict
        split
        · trivial
        · exact ⟨by change 1 < Params.v1Modulus; decide,bounded⟩
      · rw [read,ite_eq_left one,hp,Option.bind_some] at hit
        change (if X.dk.cs.satC z then some _ else none) = some e at hit
        rw [ite_eq_right sat] at hit
        cases hit
  · simp [read,one] at hit

theorem checked (claim : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (ok : clearAccepts a seed claim) (e : Extraction (a.lane seed).types) (hit : read a seed claim = some e) :
    e.Valid (a.scheme seed) (a.relation seed) claim ∧ counterSafe (.done e) := by
  have one : claim.steps = 1 := by
    by_contra other
    simp [read,other] at hit
  apply checked_of_hash a seed claim _ e hit
  intro p hp
  have acc := ((a.lane seed).verifyAccepts claim.steps claim.z0 claim.zn claim.proof).mp ok
  simp only [Scheme.Accepts,hp,one] at acc
  exact acc.2.1

theorem verdict_ne {T : Types} (eqn : DecidableEq (HashInput T)) (expected : HashInput T) (inp : Input T) (out : Output T) (v : T.Break) :
    verdict eqn expected inp out ≠ .broken v := by unfold verdict; split <;> intro h <;> cases h

set_option maxRecDepth 5000 in
theorem no_break (claim : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (v : (a.lane seed).types.Break) : read a seed claim ≠ some (.broken v) := by
  intro hit
  unfold read at hit
  split at hit
  · obtain ⟨p,_,ret⟩ := Option.bind_eq_some_iff.mp hit
    dsimp only [readAssignment] at ret
    split at ret
    · exact verdict_ne _ _ _ _ v (Option.some.inj ret)
    · cases ret
  · cases hit

theorem collision (claim : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (ok : clearAccepts a seed claim) (x y : HashInput (a.lane seed).types)
    (hit : read a seed claim = some (.collision x y)) :
    (spongePair (a.lane seed) x y).AtDomainWidth ∧ (spongePair (a.lane seed) x y).Wins := by
  obtain ⟨valid,bounded⟩ := checked a seed claim ok _ hit
  refine ⟨spongePair_width seed a x y, ?_⟩
  exact spongePair_wins (a.lane seed) rfl rfl rfl rfl x y bounded.1 bounded.2 valid.1 valid.2

end ProtogaLattice.Exec.IVC.CheckpointBaseCircuit
