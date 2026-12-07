import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Grinding
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Window

/-!
# Terminal group reader parameterized by its permutation step

Akita d50f700 `fold/challenges.rs`. Both interpretations use the same byte layout
across 38 rate blocks for the work byte and the five challenges.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolReplay

open AkitaTerminalPool AkitaTerminalPoolFields AkitaTerminalPoolOrbit AkitaTerminalPoolGrinding
  AkitaRecursiveFold AkitaRecursiveGroups AkitaTerminalNonceSupport RoK.PermutationWalk

def checkBytes (first : Option UInt8) (message : List UInt8) : Option (Vector AkitaTerminalCheck.Ring 5) :=
  if first.map (fun b => b.toNat % 8) = some 0 then
    (group.decodePool AkitaTerminalPool.count message).map (Vector.map AkitaTerminalCheck.denseChallenge)
  else none

def reader {S : Type*} (step : S → S) (rate : S → List UInt8) (x : S) :=
  let bytes := (walk step x 38).flatMap rate
  checkBytes bytes.head? ((bytes.drop 8).take 5112)

attribute [local irreducible] Group.decodePool AkitaTerminalCheck.denseChallenge

set_option maxRecDepth 8192 in
theorem ideal_tape (p : World) (x : State) :
    (walk p x 38).flatMap (fun s => List.ofFn s.1) = (tape p x).toList := by
  rw [observed p x,trace,List.flatMap_def,List.map_ofFn]
  let v := tape p x
  let w := work v
  let m := message v
  let u := unused v
  change (List.ofFn fun i => List.ofFn (rates w m u i)).flatten = v.toList
  exact (List.ofFn_mul (m := 38) (n := 136) (packed w m u).get).symm.trans
    ((AkitaSharedPoolCost.words_of_get _).trans (congrArg Vector.toList (fields_pack v)))

set_option maxRecDepth 8192 in
theorem ideal (p : World) (x : State) :
    reader p (fun s => List.ofFn s.1) x =
      if (work (tape p x))[0].toNat % 8 = 0 then decodeRing (message (tape p x)) else none := by
  rw [reader,ideal_tape]
  let v := tape p x
  have first : v.toList.head? = some (work v)[0] := by
    have h : (work v).toList.head? = some (work v)[0] := by
      rw [List.head?_eq_getElem?,List.getElem?_eq_getElem (by simp)]
      simp only [Vector.getElem_toList]
    simpa only [work,Vector.toList_take,List.head?_take,show 8 ≠ 0 by decide,ite_false] using h
  have bytes : (v.toList.drop 8).take 5112 = (message v).toList := by
    simp only [message,cast_list,Vector.toList_take,Vector.toList_drop]
  change checkBytes v.toList.head? ((v.toList.drop 8).take 5112) = _
  rw [first,bytes]
  simp only [checkBytes,Option.map_some,Option.some.injEq,decodeRing,v]

theorem single_draw (s : AkitaFoldResponse.Stream) :
    (do let (draws,_) ← drawGroups (single 3 .selective64 5 64).groups s; interpret draws) =
      ((group.decodePool AkitaTerminalPool.count (s.take 5112).1).map
        (fun out => (out.map AkitaTerminalCheck.denseChallenge).get)) := by
  simp only [single,drawGroups,Group.draw,dimensions.1,dimensions.2.2,Option.bind_eq_bind,Option.bind_some]
  cases eqn : group.decodePool AkitaTerminalPool.count (s.take 5112).1 with
  | none => rfl
  | some out =>
    change some (fun i : Fin 5 => AkitaTerminalCheck.denseChallenge (out.get i)) = some (out.map AkitaTerminalCheck.denseChallenge).get
    congr 1
    funext i
    exact (Vector.getElem_map ..).symm

set_option maxRecDepth 8192 in
theorem native (start : AkitaOrdinaryChild.Cursor) (n : Nonces) :
    let x := ((start.word n.1.val.toUInt64).word n.2.val.toUInt64).state
    (reader Keccak.keccakF (Keccak.rateBytes 136) x).map Vector.get = sample start n := by
  let x := ((start.word n.1.val.toUInt64).word n.2.val.toUInt64).state
  let s := Keccak.keccakF x
  let stream : AkitaFoldResponse.Stream := ⟨s,8⟩
  let bytes := (walk Keccak.keccakF x 38).flatMap (Keccak.rateBytes 136)
  have window : (stream.take 5112).1 = (bytes.drop 8).take 5112 :=
    (AkitaTerminalPoolWindow.physical_window start n.1 n.2).1
  have first : bytes.head? = some ((Keccak.rateBytes 136 s)[0]'(by simp [Keccak.rateBytes])) := by
    change ((walk Keccak.keccakF x (37+1)).flatMap _).head? = _
    rw [walk,List.flatMap_cons,List.head?_append]
    have head : (Keccak.rateBytes 136 s).head? = some ((Keccak.rateBytes 136 s)[0]'(by simp [Keccak.rateBytes])) := by
      rw [List.head?_eq_getElem?,List.getElem?_eq_getElem (by simp [Keccak.rateBytes])]
    change ((Keccak.rateBytes 136 s).head?.or _) = _
    rw [head]; rfl
  have sd : sample start n =
      if AkitaRingSwitch.workPasses 3 s then
        (group.decodePool AkitaTerminalPool.count (stream.take 5112).1).map
          (fun out => (out.map AkitaTerminalCheck.denseChallenge).get) else none := by
    change (do guard (AkitaRingSwitch.workPasses 3 s); let (ds,_) ← drawGroups _ stream; interpret ds) = _
    cases ok : AkitaRingSwitch.workPasses 3 s with
    | false => rfl
    | true =>
      simp only [guard,ite_true,pure,Option.bind_eq_bind,Option.bind_some]
      exact single_draw stream
  rw [sd,AkitaTerminalPoolWindow.work_byte]
  unfold reader
  change (checkBytes bytes.head? ((bytes.drop 8).take 5112)).map Vector.get = _
  rw [first,← window]
  simp only [checkBytes,Option.map_some,Option.some.injEq,decide_eq_true_eq]
  split <;> simp only [Option.map_none,Option.map_map]
  rfl

theorem hit_iff (h : History) (x : State) (targets : Finset Tuple) (q : World) :
    Hit h x targets q ↔ RoK.Agrees q h ∧
      ∃ t ∈ targets, reader q (fun s => List.ofFn s.1) x = some (t.map ring) := by
  rw [ideal]
  by_cases checked : AkitaTerminalPoolUniform.workPasses (work (tape q x))
  · have pass := checked
    unfold AkitaTerminalPoolUniform.workPasses at pass
    simp only [Hit,checked,true_and,ite_eq_left pass]
  · have fail := checked
    unfold AkitaTerminalPoolUniform.workPasses at fail
    simp [Hit,checked,ite_eq_right fail]

theorem transport (h : History) (start : AkitaOrdinaryChild.Cursor) (n : Nonces) (targets : Finset Tuple) :
    let x := ((start.word n.1.val.toUInt64).word n.2.val.toUInt64).state
    (reader Keccak.keccakF (Keccak.rateBytes 136) x).map Vector.get = sample start n ∧
      ∀ q : World, Hit h (input start n) targets q ↔ RoK.Agrees q h ∧
        ∃ t ∈ targets, reader q (fun s => List.ofFn s.1) (input start n) = some (t.map ring) :=
  ⟨native start n,fun q => hit_iff h (input start n) targets q⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPoolReplay
