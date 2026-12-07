import ProtogaLattice.Proofs.History.Recovery.Base.Circuit

/-! # Completing a reached one-step prefix with its previously recovered suffix -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseSuffix
open Protocols.IVC AdaptiveFoldGame CheckpointBaseOpening
attribute [local instance] Circuit.fact_nonSquare_v1

def append {T : Types} (suffix : List T.Witness) : Extraction T → Extraction T
  | .history ws => .history (ws ++ suffix)
  | .collision x y => .collision x y
  | .broken b => .broken b

theorem run_append {T : Types} (S : Scheme T) (z : T.State) (ws suffix : List T.Witness)
    (valid : S.ValidRun z ws) (rest : S.ValidRun (ws.foldl S.step z) suffix) : S.ValidRun z (ws ++ suffix) := by
  induction ws generalizing z with
  | nil => exact rest
  | cons w ws ih => exact ⟨valid.1,ih _ valid.2 rest⟩

variable (a : Application) (seed : List UInt8)
local notation "T" => LaneIVC.types (a.lane seed)

def claim (z0 zi : (a.lane seed).types.State) (f : FoldClaim T) : Claim T (a.lane seed).types.RunningWitness :=
  ⟨1,z0,zi,some ⟨f.running,f.fresh,f.proof,f.witness⟩⟩

def finish (z0 zi : (a.lane seed).types.State) (suffix : List (a.lane seed).types.Witness) (f : FoldClaim T) :=
  (CheckpointBaseCircuit.read a seed (claim a seed z0 zi f)).map (append suffix)

theorem valid {P : Type} (original : Claim T P) (z0 zi : (a.lane seed).types.State) (suffix : List (a.lane seed).types.Witness)
    (f : FoldClaim T) (depth : ℕ)
    (good : (Pending.fold 1 z0 zi suffix f).Good (a.scheme seed) (a.relation seed) depth original)
    (result : Extraction T) (hit : finish a seed z0 zi suffix f = some result) :
    result.Valid (a.scheme seed) (a.relation seed) original ∧ counterSafe (.done result) := by
  obtain ⟨_,_,initial,_,_,hash,count,validSuffix,endpoint⟩ := good
  obtain ⟨e,read,rfl⟩ := Option.map_eq_some_iff.mp hit
  have bound (p) (hp : (claim a seed z0 zi f).proof = some p) :
      (a.scheme seed).out p.fresh = (a.scheme seed).hash ⟨(a.scheme seed).key,1,z0,zi,p.running⟩ := by
    cases Option.some.inj hp
    exact hash
  obtain ⟨first,safe⟩ := CheckpointBaseCircuit.checked_of_hash a seed _ bound e read
  cases e with
  | collision x y => exact ⟨first,safe⟩
  | broken b => exact ⟨first,safe⟩
  | history ws =>
    obtain ⟨len,transition,last⟩ := first
    change ws.length = 1 at len
    change ws.foldl (a.scheme seed).step z0 = zi at last
    subst z0
    refine ⟨⟨?_,run_append _ _ ws suffix transition (last.symm ▸ validSuffix),?_⟩,trivial⟩
    · simp only [List.length_append,len]; omega
    · rw [List.foldl_append,last,endpoint]

end ProtogaLattice.Exec.IVC.CheckpointBaseSuffix
