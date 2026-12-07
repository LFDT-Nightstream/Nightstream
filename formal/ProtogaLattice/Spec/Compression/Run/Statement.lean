import ProtogaLattice.Implementation.Compression.Run.Prefix
import ProtogaLattice.Proofs.Compression.Transfer.OpeningTransfer

/-!
# Registered run statements in the kind-15 prefix
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedPrefix

open Circuit Protocols.IVC

attribute [local instance] fact_nonSquare_v1

/-- The caller supplies the step count and both four-word states. The registered v1 key is
fixed by the seed, block and spans in `v1Runs` (Rust `RunStatement`). -/
structure Statement where
  steps : ℕ
  z0 : State
  zn : State

variable {e k : ℕ} (h8 : 4+4<2^e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans

private noncomputable def digest (c : Fin k) (s : Statement) (p : Part) : State :=
  (X c).stateHash ⟨(X c).ppElems,s.steps,s.z0,s.zn,p.running⟩

attribute [local irreducible] LaneIVC.stateHash

noncomputable def run (c : Fin k) (s : Statement) (p : Part) : RunProof (X c) :=
  ⟨s.steps,s.z0,s.zn,p.running,(p.commitment,Fin.append p.input
    (digest h8 seed B spans c s p))⟩

theorem pre (c : Fin k) (s : Statement) (p : Part)
    (legal : 0<s.steps ∧ s.steps≤64 ∧ (s.steps=1 → p.running=laneInitAcc)) :
    (run h8 seed B spans c s p).Pre := by
  refine ⟨legal.1,legal.2.1,funext fun j => ?_,legal.2.2⟩
  let hash : State := (X c).scheme.hash ⟨(X c).scheme.key,s.steps,s.z0,s.zn,p.running⟩
  change Fin.append p.input hash (Fin.natAdd 4 j) = hash j
  exact Fin.append_right _ _ _

/-- The first four fresh words come from the proof. The final four come from hashing the
registered parameter digest, caller's step count and endpoints, and the decoded accumulator. -/
theorem public_words (c : Fin k) (s : Statement) (p : Part) :
    List.ofFn (run h8 seed B spans c s p).fresh.2 =
      List.ofFn p.input ++ List.ofFn ((X c).stateHash ⟨(X c).ppElems,s.steps,s.z0,s.zn,p.running⟩) := by
  exact List.ofFn_fin_append p.input (digest h8 seed B spans c s p)

/-- The Boolean callback must check the remaining argument against these exact runs, including
the Akita opening. This adapter models the kind-15 public input convention in
`verify_lane_ivc_compressed`; it returns only the runs submitted to that callback. -/
noncomputable def checked (statements : Fin k → Statement)
    (verifyArgument : Runs X → List UInt8 → Bool) (bs : List UInt8) : Option (Runs X) := do
  let (parts,tail) ← read (fun c => (statements c).steps) bs
  let runs := fun c => run h8 seed B spans c (statements c) (parts c)
  if verifyArgument runs tail then some runs else none

theorem accepted {α : Type} (x y : α) (flag : Bool) :
    (if flag then some x else none) = some y → x=y ∧ flag=true := by cases flag <;> simp

theorem checked_statement (st : Fin k → Statement) (verifyArgument : Runs X → List UInt8 → Bool)
    (bs : List UInt8) (runs : Runs X) (ok : checked h8 seed B spans st verifyArgument bs = some runs) :
    (∀ c, (runs c).steps=(st c).steps ∧ (runs c).z0=(st c).z0 ∧ (runs c).zn=(st c).zn ∧ (runs c).Pre) ∧
      ∃ parts tail, bs=header ++ bytes k (fun c => (st c).steps) parts ++ tail ∧
        runs=(fun c => run h8 seed B spans c (st c) (parts c)) ∧ verifyArgument runs tail=true := by
  obtain ⟨⟨parts,tail⟩,hp,accept⟩ := Option.bind_eq_some_iff.mp ok
  have split := parsed _ _ _ _ hp
  obtain ⟨rfl,valid⟩ := accepted _ runs (verifyArgument (fun c => run h8 seed B spans c (st c) (parts c)) tail) accept
  exact ⟨fun c => ⟨rfl,rfl,rfl,pre h8 seed B spans c _ _ (split.1 c)⟩,parts,tail,split.2,rfl,valid⟩

noncomputable def checkedBits (st : Fin k → Statement) (verifyArgument : Runs X → List UInt8 → Bool)
    (input : List Bool) : Option (Runs X) :=
  (AdaptiveFoldGame.readOctets input).bind (checked h8 seed B spans st verifyArgument)

/-- In DR-028 §7's miss event, the counted run statement is exactly the verifier caller's
step count and endpoints, after the aggregate callback accepts that reconstructed run. -/
theorem openingMiss_iff (st : Fin k → Statement) (verifyArgument : Runs X → List UInt8 → Bool)
    (c : Fin k) (input : List Bool) (res : Result X) :
    openingMiss h8 seed B spans (checkedBits h8 seed B spans st verifyArgument) c input res ↔
      (checkedBits h8 seed B spans st verifyArgument input).isSome ∧
      ¬ ∃ o, res=some (some o) ∧ (st c).steps=(o.1 c).steps ∧ (st c).z0=(o.1 c).z0 ∧ (st c).zn=(o.1 c).zn := by
  have same (runs : Runs X) (ok : checkedBits h8 seed B spans st verifyArgument input = some runs) :
      (runs c).steps=(st c).steps ∧ (runs c).z0=(st c).z0 ∧ (runs c).zn=(st c).zn ∧ (runs c).Pre := by
    obtain ⟨bs,_,accepted⟩ := Option.bind_eq_some_iff.mp ok
    exact (checked_statement h8 seed B spans st verifyArgument bs runs accepted).1 c
  constructor
  · rintro ⟨runs,ok,miss⟩
    obtain ⟨step,start,finish,_⟩ := same runs ok
    refine ⟨ok ▸ rfl,?_⟩
    rintro ⟨o,played,n,z0,zn⟩
    exact miss ⟨o,played,step.trans n,start.trans z0,finish.trans zn⟩
  · rintro ⟨accept,miss⟩
    obtain ⟨runs,ok⟩ := Option.isSome_iff_exists.mp accept
    obtain ⟨step,start,finish,_⟩ := same runs ok
    refine ⟨runs,ok,?_⟩
    rintro ⟨o,played,n,z0,zn⟩
    exact miss ⟨o,played,step.symm.trans n,start.symm.trans z0,finish.symm.trans zn⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedPrefix
