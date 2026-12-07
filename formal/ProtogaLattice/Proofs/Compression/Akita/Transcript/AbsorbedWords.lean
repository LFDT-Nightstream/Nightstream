import ProtogaLattice.Implementation.Compression.Akita.Terminal.Nonce.Inputs

/-!
# Binding a word sequence overwritten into the native terminal Keccak cursor

Akita d50f700 absorbs one word per rate lane and permutes when the 17-word rate is full.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaAbsorbedWords

open AkitaOrdinaryChild

def Shape (c : Cursor) := c.state.size = 25 ∧ c.lane ≤ 17

def CapacityEq (a b : Array UInt64) := ∀ i, 17 ≤ i → i < 25 → a[i]! = b[i]!

def Visible (a b : Cursor) := CapacityEq a.state b.state ∧ ∀ i, i < a.lane → a.state[i]! = b.state[i]!

structure Trace where
  cursor : Cursor
  inputs : List (Array UInt64)

def step (t : Trace) (v : UInt64) : Trace :=
  ⟨t.cursor.word v, if t.cursor.lane = 17 then t.cursor.state :: t.inputs else t.inputs⟩

def Collides (a b : Trace) := ∃ u ∈ a.inputs, ∃ v ∈ b.inputs,
  u.size=25 ∧ v.size=25 ∧ u ≠ v ∧ CapacityEq (Keccak.keccakF u) (Keccak.keccakF v)

theorem lookup_set (s : Array UInt64) (n i : ℕ) (v : UInt64) (hi : i < s.size) :
    (s.set! n v)[i]! = if n=i then v else s[i]! := by
  rw [getElem!_pos (s.set! n v) i (by simpa [Array.set!] using hi),getElem!_pos s i hi]
  exact Array.getElem_setIfInBounds hi

theorem word_shape (c : Cursor) (w : UInt64) (ok : Shape c) : Shape (c.word w) := by
  obtain ⟨size,lane,_⟩ := AkitaTerminalNonceInputs.wrote c ok.1 ok.2 w
  exact ⟨size,lane⟩

theorem lane_step (a b : Cursor) (u v : UInt64) (eqn : a.lane=b.lane) : (a.word u).lane = (b.word v).lane := by
  simp only [Cursor.word,eqn]
  split <;> rfl

theorem write_back (a b : Array UInt64) (n : ℕ) (u v : UInt64) (ha : a.size=25) (hb : b.size=25) (inside : n<17)
    (seen : Visible ⟨a.set! n u,n+1⟩ ⟨b.set! n v,n+1⟩) :
    u=v ∧ Visible ⟨a,n⟩ ⟨b,n⟩ := by
  have slot := seen.2 n (Nat.lt_succ_self n)
  simp only [lookup_set _ _ _ _ (by omega : n<a.size),
    lookup_set _ _ _ _ (by omega : n<b.size),ite_true] at slot
  refine ⟨slot,?_,?_⟩
  · intro i low high
    have eqn := seen.1 i low high
    simpa only [lookup_set _ _ _ _ (by omega : i<a.size),
      lookup_set _ _ _ _ (by omega : i<b.size),ite_eq_right (by omega : n≠i)] using eqn
  · intro i low
    have below : i<n := low
    have eqn := seen.2 i (by change i<n+1; omega)
    simpa only [lookup_set _ _ _ _ (by omega : i<a.size),
      lookup_set _ _ _ _ (by omega : i<b.size),ite_eq_right (by omega : n≠i)] using eqn

theorem step_back (a b : Trace) (u v : UInt64) (ha : Shape a.cursor) (hb : Shape b.cursor)
    (aligned : a.cursor.lane=b.cursor.lane) (seen : Visible (step a u).cursor (step b v).cursor) :
    Collides (step a u) (step b v) ∨ (u=v ∧ Visible a.cursor b.cursor) := by
  by_cases full : a.cursor.lane=17
  · have bf : b.cursor.lane=17 := aligned ▸ full
    have view := seen
    simp only [step,Cursor.word,full,bf,ite_true] at view
    have back := write_back _ _ 0 u v (LaneCost.KeyTagKeccak.keccak_size _ ha.1) (LaneCost.KeyTagKeccak.keccak_size _ hb.1) (by decide) view
    by_cases same : a.cursor.state=b.cursor.state
    · exact Or.inr ⟨back.1,fun _ _ _ => by rw [same],fun _ _ => by rw [same]⟩
    · exact Or.inl ⟨a.cursor.state,by simp [step,full],b.cursor.state,by simp [step,bf],ha.1,hb.1,same,back.2.1⟩
  · have bound : a.cursor.lane < 17 := Nat.lt_of_le_of_ne ha.2 full
    have view := seen
    simp only [step,Cursor.word,full,ite_false,← aligned] at view
    exact Or.inr (write_back _ _ a.cursor.lane u v ha.1 hb.1 bound view)

theorem byte_injective {u v : UInt64} (same : ∀ j, LaneCost.KeccakMachine.laneByte u j = LaneCost.KeccakMachine.laneByte v j) : u=v := by
  rw [← UInt64.toBitVec_inj,BitVec.eq_of_getLsbD_eq_iff]
  intro i hi
  let k : Fin 8 := ⟨i/8,by omega⟩
  let j : Fin 8 := ⟨i%8,by omega⟩
  have eqn := congrArg (fun b : UInt8 => b.toBitVec.getLsbD j.val) (same k)
  simp only [LaneCost.KeccakMachine.lane_bit] at eqn
  rwa [show 8*k.val+j.val=i by dsimp [k,j]; omega] at eqn

theorem bytes_word (s : Array UInt64) (i : Fin 25) (j : Fin 8) :
    (Keccak.rateBytes 200 s)[8*i.val+j.val]'(by simp [Keccak.rateBytes]; omega) = LaneCost.KeccakMachine.laneByte s[i.val]! j := by
  simp only [Keccak.rateBytes,List.getElem_map,List.getElem_range,LaneCost.KeccakMachine.laneByte]
  rw [show (8*i.val+j.val)/8=i.val by omega,show (8*i.val+j.val)%8=j.val by omega]

theorem same_word (a b : Array UInt64) (state : AkitaTerminalPoolGrinding.stateBytes a = AkitaTerminalPoolGrinding.stateBytes b)
    (i : ℕ) (hi : i<25) : a[i]! = b[i]! := by
  apply byte_injective
  intro j
  rw [← bytes_word a ⟨i,hi⟩ j,← bytes_word b ⟨i,hi⟩ j]
  by_cases rate : 8*i+j.val<136
  · exact congrArg (fun s : AkitaTerminalPoolOrbit.State => s.1 ⟨8*i+j.val,rate⟩) state
  · let v : Fin 64 := ⟨8*i+j.val-136,by omega⟩
    have eqn := congrArg (fun s : AkitaTerminalPoolOrbit.State => s.2 v) state
    change (Keccak.rateBytes 200 a)[136+v.val]'_ = (Keccak.rateBytes 200 b)[136+v.val]'_ at eqn
    simpa only [show 136+v.val=8*i+j.val by dsimp [v]; omega] using eqn

theorem persists (a b : Trace) (u v : UInt64) (bad : Collides a b) : Collides (step a u) (step b v) := by
  obtain ⟨x,hx,y,hy,same⟩ := bad
  exact ⟨x,by simp [step]; split <;> simp_all,y,by simp [step]; split <;> simp_all,same⟩

def absorb (c : Cursor) (words : List UInt64) := words.foldl step ⟨c,[]⟩

theorem aligned_trace (a b : Cursor) (left right : List UInt64) (ha : Shape a) (hb : Shape b)
    (lane : a.lane=b.lane) (len : left.length=right.length) :
    Shape (absorb a left).cursor ∧ Shape (absorb b right).cursor ∧ (absorb a left).cursor.lane=(absorb b right).cursor.lane ∧
    (Visible (absorb a left).cursor (absorb b right).cursor → Collides (absorb a left) (absorb b right) ∨ left=right) := by
  induction left using List.reverseRecOn generalizing right with
  | nil =>
    have emp : right=[] := List.length_eq_zero_iff.mp len.symm
    subst right
    exact ⟨ha,hb,lane,fun _ => Or.inr rfl⟩
  | append_singleton left u ih =>
    cases right using List.reverseRecOn with
    | nil => simp at len
    | append_singleton right v =>
      have prior := ih right (by simpa using len)
      simp only [absorb,List.foldl_append,List.foldl_cons,List.foldl_nil]
      refine ⟨word_shape _ _ prior.1,word_shape _ _ prior.2.1,lane_step _ _ _ _ prior.2.2.1,fun seen => ?_⟩
      rcases step_back _ _ u v prior.1 prior.2.1 prior.2.2.1 seen with bad | ⟨eqn,old⟩
      · exact Or.inl bad
      · exact (prior.2.2.2 old).elim (fun bad => Or.inl (persists _ _ u v bad)) (fun same => Or.inr (by rw [same,eqn]))

def consumed (t : Trace) := 17*t.inputs.length + t.cursor.lane

theorem consumed_step (t : Trace) (w : UInt64) : consumed (step t w) = consumed t+1 := by
  unfold consumed step Cursor.word
  split <;> simp_all [Nat.mul_add,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm]

theorem consumed_fold (t : Trace) (words : List UInt64) : consumed (words.foldl step t) = consumed t+words.length := by
  induction words generalizing t with
  | nil => simp
  | cons u words ih =>
    rw [List.foldl_cons,ih,consumed_step,List.length_cons]
    omega

theorem cursor_fold (t : Trace) (words : List UInt64) :
    (words.foldl step t).cursor = words.foldl Cursor.word t.cursor := by
  induction words generalizing t with
  | nil => rfl
  | cons u tail ih => exact ih (step t u)

theorem same_transcript (a b : Cursor) (left right : List UInt64) (ha : Shape a) (hb : Shape b)
    (lane : a.lane=b.lane) (len : left.length=right.length)
    (state : AkitaTerminalPoolGrinding.stateBytes (left.foldl Cursor.word a).state =
      AkitaTerminalPoolGrinding.stateBytes (right.foldl Cursor.word b).state) :
    Collides (absorb a left) (absorb b right) ∨ left=right := by
  have all := aligned_trace a b left right ha hb lane len
  have eqn : AkitaTerminalPoolGrinding.stateBytes (absorb a left).cursor.state =
      AkitaTerminalPoolGrinding.stateBytes (absorb b right).cursor.state := by
    simpa only [absorb,cursor_fold] using state
  exact all.2.2.2 ⟨fun i _ hi => same_word _ _ eqn i hi,fun i hi =>
    same_word _ _ eqn i (Nat.lt_of_lt_of_le hi (all.1.2.trans (by decide : 17 ≤ 25)))⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaAbsorbedWords
