import W24SparseCouplingStage
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageReadings

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
noncomputable section
open scoped BigOperators

open Replayer

def count : Fin 7 → ℕ := ![1, 2, 1, 1, 1, 1, 1]

instance (j : Fin 7) : NeZero (count j) := ⟨by fin_cases j <;> decide⟩

def group : (j : Fin 7) → Fin (count j) → FoldGroup
  | 0 => group₀
  | 1 => group₁
  | 2 => fun _ => group₂
  | 3 => fun _ => group₃
  | 4 => fun _ => group₄
  | 5 => fun _ => group₅
  | 6 => fun _ => groupL

def drawBytes : (j : Fin 7) → (draws j).Input → (g : Fin (count j)) → Bytes (group j g).messageBytes
  | 0 => fun u => u
  | 1 => fun u => u
  | 2 => fun u _ => u
  | 3 => fun u _ => u
  | 4 => fun u _ => u
  | 5 => fun u _ => u
  | 6 => fun u _ => u

def samples : (j : Fin 7) → (Fin (count j) → List Sparse) → (draws j).Output
  | 0 => fun cs => cs
  | 1 => fun cs => cs
  | 2 => fun cs => cs 0
  | 3 => fun cs => cs 0
  | 4 => fun cs => cs 0
  | 5 => fun cs => cs 0
  | 6 => fun cs => cs 0

theorem sampled (j : Fin 7) (u : (draws j).Input) (cs : Fin (count j) → List Sparse)
    (ok : ∀ g, sample (group j g) (Bytes.array (drawBytes j u g)) = some (cs g)) :
    (draws j).sampled u (samples j cs) := by
  fin_cases j <;> first | exact ok | exact ok 0

private def workAt (j : Fin 7) : Op → Bool
  | .work site level _ => decide (site = .foldChallengeWork j ∧ level = j)
  | _ => false

private def squeezeAt (j : Fin 7) (g : Fin (count j)) : Op → Bool
  | .squeeze level num G => decide (level = j ∧ num = g ∧ G = group j g)
  | _ => false

private theorem works (j : Fin 7) :
    ((skeleton (layout24 0 0))[Work.index (Work.start j)]?).any (workAt j) = true := by
  fin_cases j <;> decide +kernel

private theorem squeezes (j : Fin 7) (g : Fin (count j)) :
    ((skeleton (layout24 0 0))[Work.index (Work.start j) + 1 + g.val]?).any (squeezeAt j g) = true := by
  fin_cases j <;> fin_cases g <;> decide +kernel

variable {pub : Public} {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)

include layout scripted in
theorem workOp (j : Fin 7) :
    pub.ops[Work.index (Work.start j)]? =
      some (.work (.foldChallengeWork j) j (Work.bits (Work.start j))) := by
  have lo : 75 ≤ Work.start j := by fin_cases j <;> decide
  have hi : Work.start j < 568 := by fin_cases j <;> decide
  obtain ⟨_, _, site, level, found⟩ := Work.workOp layout scripted _ lo hi
  have erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have check := works j
  rw [← erased, List.getElem?_map, Array.getElem?_toList, found] at check
  have eq : site = .foldChallengeWork j ∧ level = j := of_decide_eq_true check
  rw [found, eq.1, eq.2]

include layout scripted in
theorem squeezeOp (j : Fin 7) (g : Fin (count j)) :
    pub.ops[Work.index (Work.start j) + 1 + g.val]? = some (.squeeze j g (group j g)) := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have check := squeezes j g
  rw [← erased, List.getElem?_map, Array.getElem?_toList] at check
  cases found : pub.ops[Work.index (Work.start j) + 1 + g.val]? with
  | none => rw [found] at check; cases check
  | some op =>
    rw [found] at check
    cases op <;> try cases check
    rename_i level num G
    have eq : level = j ∧ num = g ∧ G = group j g := of_decide_eq_true check
    rw [eq.1, eq.2.1, eq.2.2]

variable {proof : ByteArray} {messages : Array Message}

def SameDraws (pub : Public) (proof : ByteArray) (messages : Array Message)
    (j : Fin 7) (u : (draws j).Input) : Prop :=
  ∀ g : Fin (count j),
    let s := Work.state pub proof messages (Work.index (Work.start j) + 1 + g.val)
    (s.sponge.squeeze (group j g).messageBytes).1 = Bytes.array (drawBytes j u g)

def Recorded (pub : Public) (proof : ByteArray) (messages : Array Message)
    (j : Fin 7) (cs : Fin (count j) → List Sparse) : Prop :=
  ∀ g : Fin (count j),
    let i := Work.index (Work.start j) + 1 + g.val
    let s := Work.state pub proof messages i
    (((step pub proof messages i (.squeeze j g (group j g))).run).run s).2.derived.drawn =
      s.derived.drawn.push (j, g, (cs g).map (ambient (group j g)))

include layout scripted in
theorem recorded_of_replay (ran : (replay pub pub.ops proof messages).1 = none)
    {j : Fin 7} {u : (draws j).Input} (same : SameDraws pub proof messages j u) :
    ∃ cs, (draws j).sampled u (samples j cs) ∧ Recorded pub proof messages j cs := by
  have each (g : Fin (count j)) :
      ∃ cs, sample (group j g) (Bytes.array (drawBytes j u g)) = some cs ∧
        let i := Work.index (Work.start j) + 1 + g.val
        let s := Work.state pub proof messages i
        (((step pub proof messages i (.squeeze j g (group j g))).run).run s).2.derived.drawn =
          s.derived.drawn.push (j, g, cs.map (ambient (group j g))) := by
    have stepOk := (replay_step_ok pub proof messages ran (squeezeOp layout scripted j g)).2
    obtain ⟨drawn, result, recorded⟩ := step_squeeze_values pub proof messages _ _ _ _ _ stepOk
    have squeeze := same g
    unfold Work.state at squeeze
    rw [foldChallenges, squeeze] at result
    obtain ⟨cs, ok, rfl⟩ := Option.map_eq_some_iff.mp result
    exact ⟨cs, ok, recorded⟩
  choose cs ok pushed using each
  exact ⟨cs, sampled j u cs ok, pushed⟩

include layout scripted in
theorem decoded_of_replay {E : Type} [Fintype E] [Nonempty E] {j : Fin 7}
    {reply : Reply (CodeSlot E)} {u : BytesFor j}
    (ran : (replay pub pub.ops proof messages).1 = none)
    (workedAt : worked (Bytes.array (emit E j (reply, u)).1) (Work.bits (Work.start j)) = true)
    (same : SameDraws pub proof messages j (emit E j (reply, u)).2) :
    reply none ∈ workZeros (CodeSlot E) (Work.bits (Work.start j)) ∧
      ∃ cs, (draws j).decoded reply (samples j cs) ∧ Recorded pub proof messages j cs := by
  obtain ⟨cs, ok, pushed⟩ := recorded_of_replay layout scripted ran same
  obtain ⟨paid, decoded⟩ := reads E j reply u _ workedAt ok
  exact ⟨paid, cs, decoded, pushed⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.recorded_of_replay
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.decoded_of_replay
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.sampled
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.workOp
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling.squeezeOp

end
end ProtogaLattice.Akita.Fresh24.W24Link.SparseCoupling
