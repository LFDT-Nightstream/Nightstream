import W22SparseCoupling
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageReadings

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.W22.Native.Sparse

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
noncomputable section

open Replayer

open Fresh24.W24Link (Reply)
open Fresh24.W24Link.Work (state)

def drawBytes : (j : Fin 7) → (draws j).Input → (g : Fin (count j)) → Bytes (group j g).messageBytes
  | 0 => fun u _ => u
  | 1 => fun u _ => u
  | 2 => fun u _ => u
  | 3 => fun u _ => u
  | 4 => fun u _ => u
  | 5 => fun u _ => u
  | 6 => fun u _ => u

def samples : (j : Fin 7) → (Fin (count j) → List Replay.Sparse) → (draws j).Output
  | 0 => fun cs => cs 0
  | 1 => fun cs => cs 0
  | 2 => fun cs => cs 0
  | 3 => fun cs => cs 0
  | 4 => fun cs => cs 0
  | 5 => fun cs => cs 0
  | 6 => fun cs => cs 0

theorem sampled (j : Fin 7) (u : (draws j).Input) (cs : Fin (count j) → List Replay.Sparse)
    (ok : ∀ g, sample (group j g) (Bytes.array (drawBytes j u g)) = some (cs g)) :
    (draws j).sampled u (samples j cs) := by
  fin_cases j <;> exact ok 0

private def workAt (j : Fin 7) : Op → Bool
  | .work site level _ => decide (site = .foldChallengeWork j ∧ level = j)
  | _ => false

private def squeezeAt (j : Fin 7) (g : Fin (count j)) : Op → Bool
  | .squeeze level num G => decide (level = j ∧ num = g ∧ G = group j g)
  | _ => false

private theorem works (j : Fin 7) :
    ((skeleton (layout22 0 0))[index (start j)]?).any (workAt j) = true := by
  fin_cases j <;> decide +kernel

private theorem squeezes (j : Fin 7) (g : Fin (count j)) :
    ((skeleton (layout22 0 0))[index (start j) + 1 + g.val]?).any (squeezeAt j g) = true := by
  fin_cases j <;> fin_cases g <;> decide +kernel

variable {pub : Public} (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)

include layout scripted in
theorem workOp (j : Fin 7) :
    pub.ops[index (start j)]? =
      some (.work (.foldChallengeWork j) j (Work.bits (start j))) := by
  have lo : 71 ≤ start j := by fin_cases j <;> decide
  have hi : start j < 507 := by fin_cases j <;> decide
  obtain ⟨_, _, site, level, found⟩ := Work.workOp layout scripted _ lo hi
  have erased : pub.ops.toList.map Op.erase = skeleton (layout22 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have check := works j
  rw [← erased, List.getElem?_map, Array.getElem?_toList, found] at check
  have eq : site = .foldChallengeWork j ∧ level = j := of_decide_eq_true check
  rw [found, eq.1, eq.2]

include layout scripted in
theorem squeezeOp (j : Fin 7) (g : Fin (count j)) :
    pub.ops[index (start j) + 1 + g.val]? = some (.squeeze j g (group j g)) := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout22 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have check := squeezes j g
  rw [← erased, List.getElem?_map, Array.getElem?_toList] at check
  cases found : pub.ops[index (start j) + 1 + g.val]? with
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
    let s := state pub proof messages (index (start j) + 1 + g.val)
    (s.sponge.squeeze (group j g).messageBytes).1 = Bytes.array (drawBytes j u g)

def Recorded (pub : Public) (proof : ByteArray) (messages : Array Message)
    (j : Fin 7) (cs : Fin (count j) → List Replay.Sparse) : Prop :=
  ∀ g : Fin (count j),
    let i := index (start j) + 1 + g.val
    let s := state pub proof messages i
    (((step pub proof messages i (.squeeze j g (group j g))).run).run s).2.derived.drawn =
      s.derived.drawn.push (j, g, (cs g).map (ambient (group j g)))

include layout scripted in
theorem recorded_of_replay (ran : (replay pub pub.ops proof messages).1 = none)
    {j : Fin 7} {u : (draws j).Input} (same : SameDraws pub proof messages j u) :
    ∃ cs, (draws j).sampled u (samples j cs) ∧ Recorded pub proof messages j cs := by
  have each (g : Fin (count j)) :
      ∃ cs, sample (group j g) (Bytes.array (drawBytes j u g)) = some cs ∧
        let i := index (start j) + 1 + g.val
        let s := state pub proof messages i
        (((step pub proof messages i (.squeeze j g (group j g))).run).run s).2.derived.drawn =
          s.derived.drawn.push (j, g, cs.map (ambient (group j g))) := by
    have stepOk := (replay_step_ok pub proof messages ran (squeezeOp layout scripted j g)).2
    obtain ⟨drawn, result, recorded⟩ := step_squeeze_values pub proof messages _ _ _ _ _ stepOk
    have squeeze := same g
    unfold state at squeeze
    rw [foldChallenges, squeeze] at result
    obtain ⟨cs, ok, rfl⟩ := Option.map_eq_some_iff.mp result
    exact ⟨cs, ok, recorded⟩
  choose cs ok pushed using each
  exact ⟨cs, sampled j u cs ok, pushed⟩

include layout scripted in
theorem decoded_of_replay {E : Type} [Fintype E] [Nonempty E] {j : Fin 7}
    {reply : Reply (CodeSlot E)} {u : BytesFor j}
    (ran : (replay pub pub.ops proof messages).1 = none)
    (workedAt : worked (Bytes.array (emit E j (reply, u)).1) (Work.bits (start j)) = true)
    (same : SameDraws pub proof messages j (emit E j (reply, u)).2) :
    reply none ∈ workZeros (CodeSlot E) (Work.bits (start j)) ∧
      ∃ cs, (draws j).decoded reply (samples j cs) ∧ Recorded pub proof messages j cs := by
  obtain ⟨cs, ok, pushed⟩ := recorded_of_replay layout scripted ran same
  obtain ⟨paid, decoded⟩ := reads E j reply u _ workedAt ok
  exact ⟨paid, cs, decoded, pushed⟩

#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.recorded_of_replay
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.decoded_of_replay
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.sampled
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.workOp
#audit_axioms ProtogaLattice.Akita.W22.Native.Sparse.squeezeOp

end
end ProtogaLattice.Akita.W22.Native.Sparse
