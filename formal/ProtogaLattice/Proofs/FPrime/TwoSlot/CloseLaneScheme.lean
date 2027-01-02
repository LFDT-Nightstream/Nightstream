import ProtogaLattice.Proofs.FPrime.TwoSlot.CloseLane

/-!
# The closing lane's predicates in the hashes of variant R

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
closing lane's predicates (`Proofs.FPrime.TwoSlot.CloseLane`) are stated on DR-008's sponge
under the tags of `RConsts`. At the constants `rConsts` of a variant `rVariant` they are that
variant's own hashes: `VariantR.stateHash`, `chainDigest` of `VariantR.pendHash`, and
`VariantR.accHash`. These are the three openings that `VariantR.Final.Opens` and the scheme's
verifier ask of a final proof.

* `stateOpens_stateHash`: **the lane's hash is the variant's state hash** of the running
  instance and the side state that the lane's inputs hold.
* `pendOpens_chainDigest`, `pendOpens_of_chainDigest`: **a pending digest opens in the lane
  exactly when it is the variant's chain digest of at most `cap` public inputs.**
* `accOpens_iff_accHash`: **an accumulator digest opens in the lane exactly when, if present,
  it is the variant's accumulator hash of the instance.**
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.HashTree

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8

/-- **The lane's hash is the variant's state hash.** When the state hash's opening holds, the
lane's hash is `VariantR.stateHash` of the keys, the step count, the two states, the running
instance and the side state that the lane's inputs hold. -/
theorem stateOpens_stateHash (hX : X.sponge = Duplex.v1) {T : SpongeTree (ZMod Q) 4}
    {cap pw m' κ' ν' h tq' : ℕ} (I : CloseIn 𝐁 T cap pw m' κ' ν' h tq') (env : Env Q)
    (opens : I.StateOpens 𝐓 env) :
    𝐑.stateHash ⟨⟨fun j => (I.keys.light j).eval env, fun j => (I.keys.refresh j).eval env⟩,
      (I.iter.eval env).val, fun j => (I.z0 j).eval env, fun j => (I.zi j).eval env,
      (⟨⟨kindOf (I.prev.eval env),
          ⟨(I.depths.light.eval env).val, (I.depths.refresh.eval env).val⟩⟩,
        ⟨laneAccEval r I.accs.light env, laneAccEval r I.accs.refresh env⟩⟩,
        sideState (fun j => (I.sides.light j).eval env)
          (fun j => (I.sides.refresh j).eval env))⟩ = fun j => (I.hash j).eval env := by
  rw [r_stateHash G Ms lays words Z S hold hX, ← opens.2.2.2]
  unfold stateVal
  rw [map_sideElems, sideElems_eq opens.1 opens.2.1]
  rfl

/-- **A pending digest that opens in the lane is the variant's chain digest of at most `cap`
public inputs.** -/
theorem pendOpens_chainDigest (hX : X.sponge = Duplex.v1) {cap : ℕ} {side : Fin 13 → Fin Q}
    {live : Fin cap → Fin Q} {pubs : Fin cap → Fin (4 + 4) → Fin Q}
    (opens : PendOpens 𝐓 side live pubs) :
    ∃ inputs : List (Pub (rStepIVC X h8 G 𝐓 Ms lays words)),
      inputs.length ≤ cap ∧ chainDigest 𝐑.pendHash inputs = sidePend side := by
  obtain ⟨members, short, wide, chain⟩ := opens.chain
  refine ⟨members.map fun member c => toZ (member.getD c.val 0), by rwa [List.length_map], ?_⟩
  rw [r_chain G Ms lays words Z S hold hX, List.map_map, ← chain]
  refine congrArg (chainVal 𝐓.pend 𝐓.pnone) ?_
  conv_rhs => rw [← List.map_id members]
  refine List.map_congr_left fun member hm => ?_
  show (List.ofFn fun c : Fin (4 + 4) => ofZ (toZ (member.getD c.val 0))) = member
  refine List.ext_getElem (by rw [List.length_ofFn, wide member hm]) fun i h₁ h₂ => ?_
  rw [List.getElem_ofFn, ofZ_toZ, List.getD_eq_getElem _ _ h₂]

/-- **The variant's chain digest of at most `cap` public inputs opens in the lane**, with the
bit `1` and the public input on the first places and the bit `0` after. -/
theorem pendOpens_of_chainDigest (hX : X.sponge = Duplex.v1) {cap : ℕ} {side : Fin 13 → Fin Q}
    (inputs : List (Pub (rStepIVC X h8 G 𝐓 Ms lays words))) (short : inputs.length ≤ cap)
    (opens : chainDigest 𝐑.pendHash inputs = sidePend side) :
    PendOpens 𝐓 side (fun j : Fin cap => if j.val < inputs.length then 1 else 0)
      fun j => (inputs.map fun x (c : Fin (4 + 4)) => ofZ (x c)).getD j.val fun _ => 0 := by
  have places := PendOpens.of_chain (cap := cap) (C := 𝐓) (side := side)
    (inputs.map fun x (c : Fin (4 + 4)) => ofZ (x c)) (by rw [List.length_map]; exact short) (by
      rw [List.map_map, ← opens, r_chain G Ms lays words Z S hold hX]
      rfl)
  rwa [List.length_map] at places

/-- **An accumulator digest opens in the lane exactly when, if the side state has one, it is
the variant's accumulator hash of the instance that the lane's forms name.** -/
theorem accOpens_iff_accHash (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z)
    (kind : CircuitKind) (side : Fin 13 → Fin Q)
    (a : AccInstForms Z.acc.digest (ℓ₀ + ℓ₁) (4 + 4) ν) (env : Env Q) :
    AccOpens 𝐓 side ((List.ofFn a.root ++ a.claim.enc).map (·.eval env)) ↔
      ∀ digest, haccVal side = some digest → 𝐑.accHash kind (a.read env) = digest := by
  have hash := r_accHash G Ms lays words Z S hold hX kind (a.read env)
  rw [AccOpens, accInst_map_eval hc, hash]
  unfold haccVal
  constructor
  · intro opens digest present
    by_cases h0 : sideFlag side = 0
    · rw [ite_eq_left h0] at present
      exact absurd present (by simp)
    · rw [ite_eq_right h0] at present
      exact (opens.resolve_left h0).trans (Option.some.inj present)
  · intro opens
    by_cases h0 : sideFlag side = 0
    · exact Or.inl h0
    · exact Or.inr (opens _ (ite_eq_right h0))

end ProtogaLattice.Exec.Circuit.TwoSlotStep
