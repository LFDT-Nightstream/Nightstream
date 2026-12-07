import Mathlib.Data.Nat.Basic

/-!
# The augmented transition for a single application function

HyperNova, Section 6.3, Construction 2, steps 2–5, as specialized by DR-018.
Adapted from SuperNeo's `NightstreamFPrime/Spec/HyperNova/Construction2/Paper.lean`
(nightstream-fprime at `9e59fd5`, Apache-2.0; see `NOTICE`).
-/

namespace ProtogaLattice.Protocols.IVC

/-- The types of an IVC scheme: the verifier key, the hash's digests, the application's states and
witnesses, the running and fresh instances, the fold proofs, the running and fresh witnesses, and
what breaks an assumption. -/
structure Types where
  Key : Type
  Digest : Type
  State : Type
  Witness : Type
  Running : Type
  Fresh : Type
  Proof : Type
  RunningWitness : Type
  FreshWitness : Type
  Break : Type

variable (T : Types)

/-- What the state hash covers (Construction 2, steps 4(b) and 5): `(vk, i, z_0, z_i, U_i)`. -/
structure HashInput where
  key : T.Key
  iteration : ℕ
  z0 : T.State
  current : T.State
  running : T.Running

/-- An IVC scheme for one function. `verify vk k U u π` is `NIFS.V` on a running instance `U` that
has taken `k` folds. `step z ω` is the application's next state and `valid z ω` says that `ω` is a
witness of a step from `z`. `out u` is what the fresh instance `u` carries for the next step to
check. `decEq` decides equality of hash inputs, which the reverse extraction compares. -/
structure Scheme where
  key : T.Key
  verify : T.Key → ℕ → T.Running → T.Fresh → T.Proof → Option T.Running
  default : T.Running
  step : T.State → T.Witness → T.State
  valid : T.State → T.Witness → Prop
  hash : HashInput T → T.Digest
  out : T.Fresh → T.Digest
  decEq : DecidableEq (HashInput T)

/-- `F'`'s advice at step `i`: the key `vk`, `i`, `z_0`, `z_i`, `U_i`, `u_i`, the application's
witness `ω_i` and the fold proof `π_i`. The key is advice, as in Construction 2: in v1, `pp` hashes
`F'`'s CCS, so `F'` cannot hold it as a constant. -/
structure Input where
  key : T.Key
  iteration : ℕ
  z0 : T.State
  zi : T.State
  running : T.Running
  fresh : T.Fresh
  witness : T.Witness
  proof : T.Proof

/-- `F'`'s results at step `i`: `z_{i+1}`, `U_{i+1}` and its output `x`. -/
structure Output where
  zNext : T.State
  runningNext : T.Running
  x : T.Digest

variable {T}

/-- `h_i`'s preimage at `F'`'s input: `(vk, i, z_0, z_i, U_i)`. -/
def Input.prior (inp : Input T) : HashInput T :=
  ⟨inp.key, inp.iteration, inp.z0, inp.zi, inp.running⟩

/-- `x`'s preimage at `F'`'s output: `(vk, i + 1, z_0, z_{i+1}, U_{i+1})`. -/
def Input.next (inp : Input T) (out : Output T) : HashInput T :=
  ⟨inp.key, inp.iteration + 1, inp.z0, out.zNext, out.runningNext⟩

namespace Scheme

variable (S : Scheme T)

/-- What `F'` checks at step `i` (Construction 2 for one function), with the key `vk` from its
advice: `ω_i` valid at `z_i`, `z_{i+1} = F(z_i, ω_i)` and
`x = hash(vk, i + 1, z_0, z_{i+1}, U_{i+1})`; then either `i = 0`, `z_i = z_0` and `U_1 = u_⊥`, or
`i > 0`, `u_i` carries `hash(vk, i, z_0, z_i, U_i)`, and `NIFS.V` under `vk` folds `u_i` into `U_i`,
which has taken `i − 1` folds, to `U_{i+1}`. Only the hash ties `vk` to the scheme's key: the
reverse extraction finds the key in the preimage it matches. -/
def Transition (inp : Input T) (out : Output T) : Prop :=
  S.valid inp.zi inp.witness ∧ out.zNext = S.step inp.zi inp.witness ∧
    out.x = S.hash (inp.next out) ∧
    ((inp.iteration = 0 ∧ inp.zi = inp.z0 ∧ out.runningNext = S.default) ∨
      (0 < inp.iteration ∧ S.out inp.fresh = S.hash inp.prior ∧
        S.verify inp.key (inp.iteration - 1) inp.running inp.fresh inp.proof = some out.runningNext))

end Scheme

end ProtogaLattice.Protocols.IVC
