import ProtogaLattice.Foundations.Norms.WholeWitnessL2
import ProtogaLattice.Implementation.Circuits.Stack.Transcript

/-!
# Challenge sampling from a transcript request and auxiliary witness columns

DR-023 reads five field words per ring challenge. The circuit receives the squeezed forms and
the functional sampler receives the corresponding forty little-endian bytes.
The caller supplies auxiliary columns below the gadget's start and proves honesty for completeness.
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Math

local notation "Q" => Params.v1Modulus

def drawBytes (words : List (Fin Q)) : List UInt8 :=
  Duplex.bytesOfElems (List.ofFn fun k : Fin 5 => words.getD k 0)

structure SamplerContract where
  auxWidth : ℕ
  gadget : List (Lin Q) → (Fin auxWidth → Lin Q) → FormalCircuit Q (RLin Q 64)
  sample : List UInt8 → (Fin auxWidth → Fin Q) → RqC Q 64
  honest : List UInt8 → (Fin auxWidth → Fin Q) → Prop
  challenges : ChallengeSet exactL2NormModel
  sound : ∀ ys aux m env, (gadget ys aux).Spec m env →
    let c := ((gadget ys aux).main.output m).eval env
    c = sample (drawBytes (ys.map (·.eval env))) (fun j => (aux j).eval env) ∧
      RqC.toRq c ∈ challenges.C
  dependencies : ∀ ys aux m, (∀ y ∈ ys, y.DependsBelow m) → (∀ j, (aux j).DependsBelow m) →
    (gadget ys aux).Assumptions m ∧
      ((gadget ys aux).main.output m).DependsBelow ((gadget ys aux).main.next m)
  pre : ∀ ys aux m env, honest (drawBytes (ys.map (·.eval env))) (fun j => (aux j).eval env) →
    (gadget ys aux).Pre m env

namespace SamplerContract

variable (S : SamplerContract)

def opNormBound : ℕ := S.challenges.T

theorem isUnit_sub {a b : NegaQ Q 64} (ha : a ∈ S.challenges.C) (hb : b ∈ S.challenges.C)
    (hne : a ≠ b) : IsUnit (a - b) :=
  S.challenges.isUnit_sub _ ha _ hb hne

theorem sound_bound (ys : List (Lin Q)) (aux : Fin S.auxWidth → Lin Q) (m : ℕ) (env : Env Q)
    (h : (S.gadget ys aux).Spec m env) :
    let c := ((S.gadget ys aux).main.output m).eval env
    c = S.sample (drawBytes (ys.map (·.eval env))) (fun j => (aux j).eval env) ∧
      exactL2OpNorm (RqC.toRq c) ≤ S.opNormBound :=
  ⟨(S.sound ys aux m env h).1, S.challenges.opNorm_le _ (S.sound ys aux m env h).2⟩

theorem complete (ys : List (Lin Q)) (aux : Fin S.auxWidth → Lin Q) (m : ℕ) (env : Env Q)
    (hy : ∀ y ∈ ys, y.DependsBelow m) (ha : ∀ j, (aux j).DependsBelow m)
    (hh : S.honest (drawBytes (ys.map (·.eval env))) (fun j => (aux j).eval env)) :
    let ops := (S.gadget ys aux).main.ops m
    AgreesOutside env (fill ops env) m (width ops) ∧ RowsHold (fill ops env) (rows ops) :=
  (S.gadget ys aux).complete m env (S.dependencies ys aux m hy ha).1 (S.pre ys aux m env hh)

end SamplerContract
end ProtogaLattice.Exec.Circuit
