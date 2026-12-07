import ProtogaLattice.Implementation.Compression.Akita.Pool.Count
import ProtogaLattice.Spec.Compression.Akita.RingSwitch.Protocol
import ProtogaLattice.Proofs.Transcript.Duplex.PermOracle

/-! # Four-word extension challenges after the work check
Akita d50f700, `akita-transcript/src/proof_stream.rs` and
Jolt 25d87ba, `jolt-transcript/src/challenge.rs::decode_pool`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaExtensionSampler

open CompressedArgument Finset AkitaPoolCount
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Pool := Fin 4 → Word
abbrev State := (Word × Pool) × (Fin 20 → Word)

def decode (t : Pool) : Option E :=
  match AkitaPoolCount.accepted t with
  | a :: b :: _ => some ⟨a,b⟩
  | _ => none

theorem decode_iff (t : Pool) (x : E) : decode t = some x ↔ [x.re,x.im] <+: AkitaPoolCount.accepted t := by
  unfold decode
  generalize AkitaPoolCount.accepted t = ws
  rcases ws with _|⟨a,_|⟨b,tail⟩⟩ <;> cases x <;> simp
  exact and_congr eq_comm eq_comm

def copies : Nat := (2^64)^2 + 2*59*2^64 + 3*59^2

theorem fiber (x : E) : (univ.filter fun t : Pool => decode t = some x).card = copies := by
  simp only [decode_iff]
  rw [prefix_count]
  change ways 4 2 = copies
  norm_num [ways,copies]

def observe (s : Array UInt64) : State :=
  let get := fun i : Nat => (⟨s[i]!.toNat,UInt64.toNat_lt _⟩ : Word)
  ((get 0,fun i => get (i+1)),fun j => get (j+5))

theorem alpha_eq (s : Array UInt64) : AkitaSuccessor.alphaAt s = decode (observe s).1.2 := by
  unfold AkitaSuccessor.alphaAt decode
  have eqn : AkitaPoolCount.accepted (observe s).1.2 = (List.range 4).filterMap (fun i =>
      let x := s[i+1]!.toNat
      if h : x < Params.v1Modulus then some (⟨x,h⟩ : Fin Params.v1Modulus) else none) := by
    unfold AkitaPoolCount.accepted
    rw [List.ofFn_succ,List.ofFn_succ,List.ofFn_succ,List.ofFn_succ,List.ofFn_zero]
    rfl
  rw [← eqn]
  generalize AkitaPoolCount.accepted (observe s).1.2 = ws
  rcases ws with _|⟨_,_|⟨_,_⟩⟩ <;> rfl

def work (bits : Nat) : Finset Word := univ.filter fun w => w.val % 2^bits = 0

theorem work_count (bits : Nat) (fits : bits ≤ 64) : (work bits).card = 2^(64-bits) := by
  have period : 2^bits * 2^(64-bits) = (2:Nat)^64 := by rw [← pow_add]; congr 1; omega
  have pos : 0 < (2:Nat)^bits := by positivity
  let embed : Fin (2^(64-bits)) ↪ Word :=
    ⟨fun i => ⟨2^bits*i.val,(Nat.mul_lt_mul_of_pos_left i.isLt pos).trans_eq period⟩,
      fun x y eq => Fin.ext (Nat.eq_of_mul_eq_mul_left pos (congrArg Fin.val eq))⟩
  have eqn : work bits = univ.map embed := by
    ext w
    simp only [work,mem_filter,mem_univ,true_and,mem_map]
    constructor
    · intro mod
      have small : w.val / 2^bits < 2^(64-bits) := (Nat.div_lt_iff_lt_mul pos).mpr (by
        rw [Nat.mul_comm,period]
        exact w.isLt)
      refine ⟨⟨_,small⟩,Fin.ext ?_⟩
      exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero mod)
    · rintro ⟨i,rfl⟩
      exact Nat.mul_mod_right _ _
  rw [eqn,card_map,card_univ,Fintype.card_fin]

noncomputable def outputs (bits : Nat) (targets : Finset E) : Finset State :=
  (work bits ×ˢ preimage decode targets) ×ˢ univ

theorem counted (bits : Nat) (fits : bits ≤ 64) (targets : Finset E) :
    (outputs bits targets).card = (2^(64-bits) * (targets.card*copies)) * (2^64)^20 := by
  have allWords : Fintype.card (Fin 20 → Word) = (2^64)^20 := by
    simp only [Word,Fintype.card_fun,Fintype.card_fin]
    rfl
  calc
    _ = ((work bits).card * (preimage decode targets).card) * Fintype.card (Fin 20 → Word) := by
      simp only [outputs,card_product,card_univ]
    _ = _ := by rw [work_count bits fits,preimage_card decode targets copies fiber,allWords]

theorem native (s : Array UInt64) (bits : Nat) (targets : Finset E) :
    observe s ∈ outputs bits targets ↔ AkitaRingSwitch.workPasses bits s = true ∧
      ∃ x ∈ targets, AkitaSuccessor.alphaAt s = some x := by
  classical
  simp only [outputs,mem_product,mem_univ,and_true,AkitaPoolCount.preimage,mem_filter,true_and,work,alpha_eq]
  simp [observe,AkitaRingSwitch.workPasses]

def lane (s : State) (j : Fin 25) : Word :=
  if j.val = 0 then s.1.1 else if h : j.val ≤ 4 then s.1.2 ⟨j.val-1,by omega⟩
  else s.2 ⟨j.val-5,by have := j.isLt; omega⟩

def array (s : State) := Array.ofFn fun j : Fin 25 => (lane s j).val.toUInt64

theorem word_at (s : State) (j : Nat) (within : j < 25) :
    (array s)[j]!.toNat = (lane s ⟨j,within⟩).val := by
  rw [getElem!_pos _ _ (by simpa [array] using within)]
  simp only [array,Array.getElem_ofFn,UInt64.toNat_ofNat']
  exact Nat.mod_eq_of_lt (lane s ⟨j,within⟩).isLt

attribute [local irreducible] array in
theorem observe_array (s : State) : observe (array s) = s := by
  simp only [observe]
  apply Prod.ext
  · apply Prod.ext
    · apply Fin.ext
      change (array s)[0]!.toNat = _
      rw [word_at s 0 (by decide)]
      simp [lane]
    · funext i
      apply Fin.ext
      change (array s)[i.val+1]!.toNat = _
      rw [word_at s (i.val+1) (by have := i.isLt; omega)]
      simp [lane,show i.val+1 ≤ 4 by omega]
  · funext j
    apply Fin.ext
    change (array s)[j.val+5]!.toNat = _
    rw [word_at s (j.val+5) (by have := j.isLt; omega)]
    simp [lane]

theorem array_observe (s : Array UInt64) (size : s.size = 25) : array (observe s) = s := by
  apply Array.ext (by simp [array,size])
  intro i _ hi
  simp only [array,Array.getElem_ofFn,lane,observe]
  split
  · rename_i zero
    simp [zero,getElem!_pos s 0 (by omega : 0 < s.size)]
  · split
    · rename_i small
      have eqn : i-1+1 = i := by omega
      simp [eqn,getElem!_pos s i hi]
    · have eqn : i-5+5 = i := by omega
      simp [eqn,getElem!_pos s i hi]

open RoK RoK.PermQuery in
noncomputable def escape (bits : Nat) (predict : List (State × State) → State → Finset E) (h : List (State × State)) :
    PermQuery State → Finset State
  | .inl x => outputs bits (predict h x)
  | .inr _ => ∅

theorem state_size : Fintype.card State = 2^1600 := by
  simp only [State,Pool,Word,Fintype.card_prod,Fintype.card_fun,Fintype.card_fin]
  change (2^64 * (2^64)^4) * (2^64)^20 = (2:Nat)^1600
  rw [← pow_mul,← pow_add,← pow_mul,← pow_add]

def hitCount (bits targetCount : Nat) := 2^(64-bits) * (targetCount*copies) * (2^64)^20

open RoK RoK.PermQuery in
theorem fresh_queries {α : Type} (bits targetCount : Nat) (fits : bits ≤ 64)
    (predict : List (State × State) → State → Finset E)
    (limit : ∀ h x, (predict h x).card ≤ targetCount)
    (a : OracleComp (PermQuery State) State α) (h : List (State × State)) (Q : Nat) (budget : a.QueryBound Q) :
    (#{σ : Equiv.Perm State | Agrees σ h ∧ PermEscapes (escape bits predict) a h σ} : ℚ) ≤
      permEscapeSum (fun _ => hitCount bits targetCount) (2^1600) (dom h).card Q *
        #{σ : Equiv.Perm State | Agrees σ h} := by
  rw [← state_size]
  apply card_permEscapes_le_of_agrees _ _ _ budget
  intro history query _
  cases query with
  | inl x =>
    rw [escape,counted bits fits]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (limit history x)))
  | inr => simp [escape]

theorem constant_fraction (bound used Q : Nat) (room : used+Q ≤ 2^1600) :
    RoK.permEscapeSum (fun _ => bound) (2^1600) used Q ≤
      (Q : ℚ) * bound / ((2^1600-used-Q+1 : Nat) : ℚ) := by
  let M : Nat := 2^1600
  change (∑ j ∈ range Q, (bound : ℚ) / ((M-used-j : Nat) : ℚ)) ≤ _
  let denom := M-used-Q+1
  have room' : used+Q ≤ M := room
  calc
    _ ≤ ∑ _ ∈ range Q, (bound : ℚ) / (denom : ℚ) := by
      apply sum_le_sum
      intro j member
      have lt := mem_range.mp member
      have den : denom ≤ M-used-j := by dsimp [denom]; omega
      exact div_le_div_of_nonneg_left (Nat.cast_nonneg _) (by dsimp [denom]; positivity) (by exact_mod_cast den)
    _ = _ := by simp only [sum_const,card_range,nsmul_eq_mul]; ring

theorem fraction (bits targetCount used Q : Nat) (room : used+Q ≤ 2^1600) :
    RoK.permEscapeSum (fun _ => hitCount bits targetCount) (2^1600) used Q ≤
      (Q : ℚ) * hitCount bits targetCount / ((2^1600-used-Q+1 : Nat) : ℚ) :=
  constant_fraction _ used Q room

open RoK RoK.PermQuery in
theorem adaptive (bits targetCount : Nat) (fits : bits ≤ 64) {α : Type}
    (predict : List (State × State) → State → Finset E) (limit : ∀ h x, (predict h x).card ≤ targetCount)
    (a : OracleComp (PermQuery State) State α) (h : List (State × State)) (Q : Nat) (budget : a.QueryBound Q)
    (room : (dom h).card + Q ≤ 2^1600) :
    (#{σ : Equiv.Perm State | Agrees σ h ∧ PermEscapes (escape bits predict) a h σ} : ℚ) ≤
      ((Q : ℚ) * hitCount bits targetCount / ((2^1600-(dom h).card-Q+1 : Nat) : ℚ)) *
        #{σ : Equiv.Perm State | Agrees σ h} :=
  (fresh_queries bits targetCount fits predict limit a h Q budget).trans
    (mul_le_mul_of_nonneg_right (fraction bits targetCount _ Q room) (Nat.cast_nonneg _))

theorem output_count (s : Array UInt64) (bits : Nat) (fits : bits ≤ 64) (targets : Finset E) :
    (observe s ∈ outputs bits targets ↔ AkitaRingSwitch.workPasses bits s = true ∧
      ∃ x ∈ targets, AkitaSuccessor.alphaAt s = some x) ∧
    (outputs bits targets).card = hitCount bits targets.card :=
  ⟨native s bits targets,counted bits fits targets⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaExtensionSampler
