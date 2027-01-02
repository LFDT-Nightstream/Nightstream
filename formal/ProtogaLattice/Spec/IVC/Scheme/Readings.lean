import ProtogaLattice.Spec.IVC.Scheme.Construction2

/-!
# Extraction from a reading of every step

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Security argument", the sketch
for variant L: every step has a satisfying assignment at its public input, each assignment
contains the previous state and its hash, and chaining them gives the run or a collision.
HyperNova (Kothapalli and Setty), Appendix H.3, Lemma 18, whose reverse extraction
(`Pending.advance`) this follows with the fresh witness of every step given at once.

Lemma 17's stages extract one fold at a time, and each needs a witness of the running instance
before it. When every step's witness is known, as from certificates over the steps' public
inputs, the walk needs no running witness and no fold.

* `Scheme.walk wit i z0 zi U ws`: with `wit j` the reading, as `F'`'s input and output, of the
  step that produced the fresh instance `u_j`, walk from step `i` down. At step `i` the output's
  preimage must be `(vk, i, z_0, z_i, U_i)`; if it is not, the two preimages end the walk. If it
  is, `ω_{i−1}` joins the witnesses and the walk goes on at `i − 1` from the input's `z_{i−1}`
  and `U_{i−1}`. At `0` the witnesses are the result.
* `Extraction.ValidWith S Col c`: the result is the witnesses of a valid run of the claim's
  length from `z_0` to `z_n`, or two hash inputs that `Col` relates. It is never a break.
-/

namespace ProtogaLattice.Protocols.IVC

variable {T : Types}

/-- The walk from step `i` down through the readings `wit`, with `ws` the witnesses
`ω_i, …, ω_{n−1}` found so far, the claimed state `zi` and the running instance `U` at step
`i`. -/
def Scheme.walk (S : Scheme T) (wit : ℕ → Input T × Output T) :
    ℕ → T.State → T.State → T.Running → List T.Witness → Extraction T
  | 0, _, _, _, ws => .history ws
  | i + 1, z0, zi, U, ws =>
    haveI := S.decEq
    if (wit (i + 1)).1.next (wit (i + 1)).2 = ⟨S.key, i + 1, z0, zi, U⟩ then
      S.walk wit i z0 (wit (i + 1)).1.zi (wit (i + 1)).1.running ((wit (i + 1)).1.witness :: ws)
    else .collision ⟨S.key, i + 1, z0, zi, U⟩ ((wit (i + 1)).1.next (wit (i + 1)).2)

/-- A result is valid for a claim with the collisions `Col` when it is the witnesses of a valid
run of the claim's length from `z_0` to `z_n`, or two hash inputs that `Col` relates. A break is
not valid. With `Col a b` implying `a ≠ b` and `S.hash a = S.hash b`, it implies
`Extraction.Valid` for every `Relations`. -/
def Extraction.ValidWith {P : Type} (S : Scheme T) (Col : HashInput T → HashInput T → Prop)
    (c : Claim T P) : Extraction T → Prop
  | .history ws => ws.length = c.steps ∧ S.ValidRun c.z0 ws ∧ ws.foldl S.step c.z0 = c.zn
  | .collision a b => Col a b
  | .broken _ => False

end ProtogaLattice.Protocols.IVC
