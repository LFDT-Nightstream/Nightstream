import CompressionDraws
import PermutationReplay
import SourceResult
import NightstreamFPrime.Lifecycle.Transcript

open Aeneas Aeneas.Std Result ControlFlow Error nightstream
open CompressionTrace (returned)
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle
open neo_transcript.poseidon2 neo_math.field

namespace Nightstream.SpongeAbsorb

theorem add_wide_value (x y out : U64) (success : Fq.add_wide x y = .ok out) :
    out.val = (x.val + y.val) % fieldModulus := by
  unfold Fq.add_wide at success
  simp only [lift, bind_ok] at success
  rw [Nightstream.PoseidonReplay.reduce_value _ _ success, U128.wrapping_add_val_eq,
    U64.cast_U128_val_eq, U64.cast_U128_val_eq]
  have bound : x.val + y.val < UScalar.size .U128 :=
    lt_of_le_of_lt (Nat.add_le_add (U64.le_max x) (U64.le_max y)) (by rw [UScalar.size_def]; decide)
  rw [Nat.mod_eq_of_lt bound]

theorem add_wide_agrees (x y wide ordinary : U64) (hx : x.val < fieldModulus)
    (hy : y.val < fieldModulus) (a : Fq.add_wide x y = .ok wide)
    (b : Fq.Insts.CoreOpsArithAddFqFq.add x y = .ok ordinary) : wide = ordinary :=
  UScalar.eq_of_val_eq ((add_wide_value _ _ _ a).trans (Nightstream.PoseidonReplay.add_value _ _ _ hx hy b).symm)

private theorem absorb_cons_block (st : Poseidon2.State) (xs : List F)
    (nonempty : xs ≠ []) :
    Transcript.absorb st xs = Transcript.absorb
      (Poseidon2.absorbBlock st (xs.take 12)) (xs.drop 12) := by
  have positive := List.length_pos_iff.mpr nonempty
  have count : (xs.length + 12 - 1) / 12 =
      (((xs.drop 12).length + 12 - 1) / 12) + 1 := by simp; omega
  simp only [Transcript.absorb, Poseidon2.rate]
  rw [count, List.range_succ_eq_map]
  simp [List.map_map, Function.comp_def, List.drop_drop, Nat.add_mul, Nat.add_comm]

def Canonical (xs : List U64) : Prop := ∀ x ∈ xs, x.val < fieldModulus

def decode (xs : List U64) : List F := xs.map fun x => Poseidon2.ofNat x.val

private theorem map_self {α : Type} {xs : List α} {f : α → α} (fixed : ∀ x ∈ xs, f x = x) :
    xs.map f = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.cons.injEq]
    exact ⟨fixed x (by simp), ih (fun a h => fixed a (by simp [h]))⟩

private theorem permutation_correct (a b : Aeneas.Std.Array U64 16#usize) (ha : Canonical a.val)
    (h : neo_ccs.crypto.poseidon2.permute_state a = .ok b) :
    Canonical b.val ∧ decode b.val = Poseidon2.permute (decode a.val) := by
  let s := decode a.val
  have len : s.length = 16 := by simp [s, decode]
  have first : Nightstream.PoseidonReplay.encode s len = a := by
    apply Aeneas.Std.Array.ext
    simp only [Nightstream.PoseidonReplay.encode, Aeneas.Std.Array.make_val, s, decode, List.map_map]
    apply map_self
    intro x member
    apply UScalar.eq_of_val_eq
    exact Nat.mod_eq_of_lt (ha x member)
  have p := Nightstream.PoseidonReplay.permute s len
  rw [first, h, Result.ok.injEq] at p
  subst b
  constructor
  · intro x member
    simp only [Nightstream.PoseidonReplay.encode, Aeneas.Std.Array.make_val, List.mem_map] at member
    obtain ⟨v, _, rfl⟩ := member
    exact v.isLt
  · simp only [Nightstream.PoseidonReplay.encode, decode, Aeneas.Std.Array.make_val, List.map_map]
    apply map_self
    intro v _
    apply Fin.ext
    exact Nat.mod_eq_of_lt v.isLt

def zero : Poseidon2Transcript := ⟨Aeneas.Std.Array.repeat 16#usize 0#u64, 0#usize, .First⟩

theorem new_zero : Poseidon2Transcript.new_v1_2 = .ok zero := by
  unfold Poseidon2Transcript.new_v1_2 Poseidon2Transcript.from_state_and_absorbed Fq.new
  unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q neo_params.poseidon2.RATE
  simp [show ¬ 0#u64 ≥ core.num.U64.wrapping_sub 0#u64 59#u64 by decide, massert, UScalar.le_equiv, zero]

theorem zero_denotes_initial : decode zero.st.val = Transcript.initialState := by
  simp [zero, decode, Transcript.initialState, Poseidon2.zeroState, Poseidon2.width]
  rfl

theorem zero_canonical : Canonical zero.st.val := by
  intro x hx
  simp [zero] at hx
  subst x
  decide

private def Mixed (base now : Aeneas.Std.Array U64 16#usize) (words : Slice U64) (n : Nat) : Prop :=
  ∀ i, i < 16 → now.val[i]!.val =
    if i < n then (base.val[i]!.val + words.val[i]!.val) % fieldModulus else base.val[i]!.val

private theorem canonical_at {xs : List U64} (c : Canonical xs) {i : Nat} (h : i < xs.length) :
    xs[i]!.val < fieldModulus := by
  rw [getElem!_pos xs i h]
  exact c _ (List.getElem_mem ..)

private theorem mix_loop (base : Aeneas.Std.Array U64 16#usize) (st final : Poseidon2Transcript)
    (chunk : Slice U64) (lane : Usize)
    (short : chunk.val.length ≤ 12)
    (bound : lane.val ≤ chunk.val.length) (inv : Mixed base st.st chunk lane.val)
    (h : st.absorb_block_loop chunk lane = .ok final) :
    Mixed base final.st chunk chunk.val.length := by
  unfold Poseidon2Transcript.absorb_block_loop at h
  unfold loop at h
  obtain ⟨step, body, tail⟩ := returned h
  change Poseidon2Transcript.absorb_block_loop.body chunk st lane = .ok step at body
  unfold Poseidon2Transcript.absorb_block_loop.body at body
  dsimp only at body
  split at body
  next inside =>
    change lane.val < chunk.val.length at inside
    have inState : lane.val < st.st.val.length := by simpa using (show lane.val < 16 by omega)
    obtain ⟨x, ix, body⟩ := returned body
    obtain ⟨y, iy, body⟩ := returned body
    have xx : x = st.st.val[lane.val]! := by
      simpa [Aeneas.Std.Array.index_usize, getElem?_pos st.st.val lane.val inState, getElem!_pos st.st.val lane.val inState] using (Eq.symm ix)
    have yy : y = chunk.val[lane.val]! := by
      simpa [Slice.index_usize, inside, getElem!_pos] using (Eq.symm iy)
    subst x y
    obtain ⟨v, sum, body⟩ := returned body
    obtain ⟨a, update, body⟩ := returned body
    have set := Aeneas.Std.Array.update_spec st.st lane v inState
    rw [update] at set
    have aEq : a = st.st.set lane v := by simpa using set
    subst a
    have room : 16 < UScalar.size .Usize := by
      rw [UScalar.size_def, UScalarTy.Usize_numBits_eq]
      rcases System.Platform.numBits_eq with h | h <;> rw [h] <;> decide
    have next : (Usize.wrapping_add lane 1#usize).val = lane.val + 1 := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt (by change lane.val + 1 < _; omega)]
      rfl
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    have xeq := inv lane.val (by omega)
    simp only [Nat.lt_irrefl, ite_false] at xeq
    have hv := add_wide_value _ _ v sum
    rw [xeq] at hv
    refine mix_loop base _ final chunk _ short (by rw [next]; omega) ?_ tail
    intro j hj
    simp only [Aeneas.Std.Array.set_val_eq, next]
    by_cases same : lane.val = j
    · subst j
      rw [List.set_getElem!_eq _ _ _ _ ⟨inState, rfl⟩, ite_eq_left (Nat.lt_succ_self _)]
      exact hv
    · rw [List.set_getElem!_ne st.st.val lane.val j v (by omega)]
      simpa only [show (j < lane.val + 1) = (j < lane.val) by apply propext; omega] using inv j hj
  next stop =>
    change ¬lane.val < chunk.val.length at stop
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    simpa only [show lane.val = chunk.val.length by omega] using inv
termination_by chunk.val.length - lane.val
decreasing_by rw [next]; omega

private theorem mixed_input {base mixed : Aeneas.Std.Array U64 16#usize} {chunk : Slice U64}
    (hc : Canonical base.val)
    (inv : Mixed base mixed chunk chunk.val.length) :
    Canonical mixed.val ∧ decode mixed.val =
      (List.range Poseidon2.width).map (fun i =>
        (decode base.val).getD i 0 + (decode chunk.val).getD i 0) := by
  constructor
  · intro x hx
    obtain ⟨i,hi,he⟩ := List.getElem_of_mem hx
    have h := inv i (by simpa using hi)
    rw [getElem!_pos mixed.val i hi, he] at h
    rw [h]
    split
    · exact Nat.mod_lt _ (by decide)
    · exact canonical_at hc (by simpa using hi)
  · apply List.ext_getElem (by simp [decode, Poseidon2.width])
    intro i hi _
    have ib : i < base.val.length := by simpa [decode] using hi
    have im : i < mixed.val.length := by simpa [decode] using hi
    have hm := inv i (by simpa using im)
    rw [getElem!_pos mixed.val i im, getElem!_pos base.val i ib] at hm
    apply Fin.ext
    simp only [List.getElem_map, List.getElem_range, decode, List.getD_eq_getElem?_getD,
      List.getElem?_map, List.getElem?_eq_getElem ib, Option.map_some, Option.getD_some,
      Poseidon2.ofNat, Fin.val_add]
    by_cases within : i < chunk.val.length
    · rw [ite_eq_left within, getElem!_pos chunk.val i within] at hm
      simp [List.getElem?_eq_getElem within, hm, Nat.add_mod_mod, Nat.mod_add_mod]
    · rw [ite_eq_right within] at hm
      simp [List.getElem?_eq_none (Nat.le_of_not_lt within), hm]

theorem block (st final : Poseidon2Transcript)
    (chunk : Slice U64) (hs : Canonical st.st.val)
    (short : chunk.val.length ≤ 12) (h : st.absorb_block chunk = .ok final) :
    Canonical final.st.val ∧ decode final.st.val = Poseidon2.absorbBlock (decode st.st.val) (decode chunk.val)
      ∧ final.absorbed = 0#usize ∧ final.coin_slot = .First := by
  unfold Poseidon2Transcript.absorb_block at h
  obtain ⟨mixed,loopEq,h⟩ := returned h
  have inv := mix_loop st.st st mixed chunk 0#usize short (Nat.zero_le _)
    (fun _ _ => by simp) loopEq
  obtain ⟨cm,dm⟩ := mixed_input hs inv
  unfold Poseidon2Transcript.permute at h
  obtain ⟨next,permuted,h⟩ := returned h
  cases Result.ok.injEq.mp h
  obtain ⟨cn,dn⟩ := permutation_correct _ _ cm permuted
  exact ⟨cn, dn.trans (congrArg Poseidon2.permute dm), rfl, rfl⟩

private theorem absorb_loop (st final : Poseidon2Transcript)
    (words : Slice U64) (hs : Canonical st.st.val)
    (h : st.absorb_v1_2_loop words = .ok final) :
    Canonical final.st.val ∧ decode final.st.val = Transcript.absorb (decode st.st.val) (decode words.val) ∧
    final.absorbed = (if words.val.isEmpty then st.absorbed else 0#usize) ∧
    final.coin_slot = (if words.val.isEmpty then st.coin_slot else .First) := by
  unfold Poseidon2Transcript.absorb_v1_2_loop at h
  unfold loop at h
  obtain ⟨step, body, tail⟩ := returned h
  change Poseidon2Transcript.absorb_v1_2_loop.body st words = .ok step at body
  unfold Poseidon2Transcript.absorb_v1_2_loop.body at body
  simp only [core.slice.Slice.is_empty, bind_ok, decide_eq_true_eq, lift] at body
  split at body
  next empty =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    have emp := List.length_eq_zero_iff.mp empty
    simp [emp, decode, Transcript.absorb, Poseidon2.rate]
    exact hs
  next active =>
    change words.val.length ≠ 0 at active
    let part := core.cmp.impls.OrdUsize.min words.len neo_params.poseidon2.RATE
    have size : part.val = min words.val.length 12 := by
      simp [part, core.cmp.impls.OrdUsize.min, neo_params.poseidon2.RATE]
      split <;> simp_all
      omega
    have le : part.val ≤ words.val.length := by omega
    obtain ⟨⟨chunk, rest⟩, splitAt, body⟩ := returned body
    have slices := core.slice.Slice.split_at.spec words part le
    rw [splitAt] at slices
    obtain ⟨len, restLen, chunks, rests⟩ := (by simpa using slices :
      chunk.val.length = part.val ∧ rest.val.length = words.val.length - part.val ∧
      chunk.val = words.val.take part.val ∧ rest.val = words.val.drop part.val)
    have ch : chunk.val = words.val.take 12 := by rw [chunks, size]; simp [Nat.min_comm]
    have rh : rest.val = words.val.drop 12 := by rw [rests, size]; simp [Nat.min_comm]
    obtain ⟨next, hb, body⟩ := returned body
    cases Result.ok.injEq.mp body
    obtain ⟨cn, dn, an, sn⟩ := block st next chunk hs (by omega) hb
    obtain ⟨cf, df, af, sf⟩ := absorb_loop next final rest cn tail
    have active' : words.val.isEmpty = false := by simpa using (fun (eq : words.val = []) => active (eq ▸ rfl))
    refine ⟨cf, ?_, ?_, ?_⟩
    · have nonempty : decode words.val ≠ [] := by
        intro nil
        apply active
        simpa [decode] using congrArg List.length nil
      rw [absorb_cons_block _ _ nonempty, df, dn]
      simp [decode, ch, rh]
    · simp [active', an, af]
    · simp [active', sn, sf]
termination_by words.val.length
decreasing_by rw [restLen, size]; omega

theorem absorb (st final : Poseidon2Transcript)
    (words : Slice U64) (hs : Canonical st.st.val)
    (h : st.absorb_v1_2 words = .ok final) :
    st.absorbed = 0#usize ∧ Canonical final.st.val ∧
    decode final.st.val = Transcript.absorb (decode st.st.val) (decode words.val) ∧
    final.absorbed = 0#usize ∧ final.coin_slot = (if words.val.isEmpty then st.coin_slot else .First) := by
  unfold Poseidon2Transcript.absorb_v1_2 at h
  split at h
  next guard =>
    obtain ⟨cf,df,af,sf⟩ := absorb_loop st final words hs h
    exact ⟨guard, cf, df, by simpa [guard] using af, sf⟩
  next =>
    obtain ⟨_, _, impossible⟩ := returned h
    simp at impossible


private theorem refresh (s : Poseidon2.State) (fixed : s.length = Poseidon2.width) :
    Transcript.absorb s Transcript.zeroChunk = Poseidon2.permute s := by
  rw [RandomOracle.Sponge.absorb_eq_run, RandomOracle.Sponge.absorbCalls_zeroChunk,
    RandomOracle.Sponge.run_cons, RandomOracle.Sponge.run_nil, RandomOracle.Sponge.step]
  change Poseidon2.absorbBlock s (List.ofFn RandomOracle.Sponge.squeeze) = Poseidon2.permute s
  apply Poseidon2.absorbBlock_zero s fixed
  intro i
  by_cases h : i < Poseidon2.rate <;> simp [RandomOracle.Sponge.squeeze, List.getD_eq_getElem?_getD, h]

open Nightstream.ReadCoin

theorem read (st final : Poseidon2Transcript) (coin : FoldCoin)
    (hs : Canonical st.st.val) (h : st.read_coin_v1_2 = .ok (coin, final)) :
    let slot := position st.coin_slot
    let expected := Transcript.squeezeAt (decode st.st.val) slot
    st.absorbed = 0#usize ∧ final.absorbed = 0#usize ∧
    position final.coin_slot = (slot + 1) % 6 ∧ Canonical final.st.val ∧
    decode coin.value.val = serializeK expected.1 ∧ decode final.st.val = expected.2 := by
  obtain ⟨guard, _, _, cursor, advance, phase⟩ := read_coin_at_cursor st coin final h
  have pair := returned_coin_eq_readK st coin final h
  have bound := position_bound st.coin_slot
  have idx : position st.coin_slot % Transcript.coinsPerChunk = position st.coin_slot :=
    Nat.mod_eq_of_lt bound
  have represents : decode coin.value.val = serializeK
      (Transcript.squeezeAt (decode st.st.val) (position st.coin_slot)).1 := pair
  by_cases last : position st.coin_slot = 5
  · rw [ite_eq_left last] at phase
    obtain ⟨cf,eq⟩ := permutation_correct _ _ hs phase
    refine ⟨guard, cursor, advance, cf, represents, ?_⟩
    change decode final.st.val = if position st.coin_slot % Transcript.coinsPerChunk = 5 then _ else _
    rw [idx, ite_eq_left last]
    rw [refresh _ (by simp [decode, Poseidon2.width])]
    exact eq
  · rw [ite_eq_right last] at phase
    refine ⟨guard, cursor, advance, phase ▸ hs, represents, ?_⟩
    change decode final.st.val = if position st.coin_slot % Transcript.coinsPerChunk = 5 then _ else _
    rw [idx, ite_eq_right last, phase]

open Lean Elab Command in
run_cmd do
  for n in [``add_wide_value, ``add_wide_agrees, ``new_zero, ``zero_denotes_initial, ``zero_canonical, ``absorb, ``read] do
    let axioms ← liftCoreM <| collectAxioms n
    let allowed := [``propext, ``Classical.choice, ``Quot.sound]
    let extra := axioms.toList.filter fun a => !allowed.contains a
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {n}: {extra}"

end Nightstream.SpongeAbsorb
