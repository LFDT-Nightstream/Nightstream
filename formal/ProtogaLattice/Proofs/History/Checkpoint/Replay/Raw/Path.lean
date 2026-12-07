import ProtogaLattice.Proofs.History.Checkpoint.Replay.JointOracle
import ProtogaLattice.Proofs.History.Extraction.Fork.WordTapes

/-! # Full five-word ring replies in the byte-oracle history experiment -/

namespace ProtogaLattice.Exec.IVC.HistoryRawPath

open Protocols AdaptiveFoldGame HistoryFoldFork HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame HistoryChallengeSchedule HistoryAddressResume HistoryPathFeed OracleComp OracleSpec

local notation "Q" => Params.v1Modulus
abbrev Front := StackPath (Fq2 Q 2) 6 25 3
abbrev RingTape := Fin 4 → Words

def encode (words : Words) := Duplex.bytesOfElems (List.ofFn words)

def rows (front : Front) (t : RingTape) :=
  fieldsAndRings front (encode (t 0)) (encode (t 1)) (encode (t 2)) (encode (t 3))

noncomputable def path (front : Front) (t : RingTape) : Path :=
  let ring := fun i => RqC.toRq (challengeOfDraw (N := 64) (t i))
  ((front,ring 0),ring 1,ring 2,ring 3)

variable (a : Application) (seed : List UInt8) (f : File a seed) (front : Front) (t : RingTape)
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 5000

theorem decoded :
    stackTuple (feed (run (a.lane seed).xof (fileStatement a seed f) f.proof) (rows front t)).1 = path front t := by
  simp only [rows,read_fields_and_rings,encode,Duplex.bytesOfElems,sampleChallenge_elems (by decide : Q ≤ 2^64),path]

theorem widths : (rows front t).map List.length = (HistoryFileSchedule.reads a seed f).map Prod.snd := by
  rw [HistoryFileSchedule.reads,chart_sizes]
  simp only [rows,fieldsAndRings,List.map_append,List.map_cons,List.map_nil,List.map_map,Function.comp_def,
    fieldLength,List.length_ofFn,length_encodeFq2,encode,Circuit.length_bytesOfElems,List.map_const']

noncomputable def reply (i : Fin (HistoryFileSchedule.reads a seed f).length) :=
  (rows front t).getD i.val []

attribute [local irreducible] rows HistoryFileSchedule.reads in
theorem reply_width (i : Fin (HistoryFileSchedule.reads a seed f).length) :
    (reply a seed f front t i).length = ((HistoryFileSchedule.reads a seed f).get i).2 := by
  have eq := congrArg (fun l => l[i.val]?) (widths a seed f front t)
  have len : (rows front t).length = (HistoryFileSchedule.reads a seed f).length := by
    simpa using congrArg List.length (widths a seed f front t)
  have hi : i.val < (rows front t).length := by rw [len]; exact i.isLt
  simpa only [reply,List.getD_eq_getElem _ _ hi,List.getElem?_map,List.getElem?_eq_getElem hi,
    List.getElem?_eq_getElem i.isLt,Option.map_some,Option.some.injEq,List.get_eq_getElem] using eq

theorem reply_rows : List.ofFn (reply a seed f front t) = rows front t := by
  apply List.ext_getElem
  · simpa using congrArg List.length (widths a seed f front t).symm
  · intro i _ hi
    rw [List.getElem_ofFn,reply,List.getD_eq_getElem _ _ hi]

noncomputable def oracle :=
  patch (a.lane seed).xof.toFS.oracle (HistoryFileSchedule.reads a seed f) (reply a seed f front t)

theorem realized :
    let X := LaneReplyFork.withOracle (a.lane seed).xof (oracle a seed f front t)
    stackTuple (laneChallenges X (fileStatement a seed f) f.proof) = path front t ∧
      (runLog (answer (oracle a seed f front t))
        (run (a.lane seed).xof (fileStatement a seed f) f.proof)).map (fun e => e.2) = rows front t := by
  let A := run (a.lane seed).xof (fileStatement a seed f) f.proof
  let H := oracle a seed f front t
  obtain ⟨eq,log⟩ := patched_challenges (a.lane seed).xof (fileStatement a seed f) f.proof rfl
    (a.lane seed).xof.toFS.oracle (reply a seed f front t) (reply_width a seed f front t)
  have bytes := log.trans (reply_rows a seed f front t)
  have same := feed_output H A (rows front t) bytes
  exact ⟨(congrArg stackTuple (same.trans eq)).symm.trans (decoded a seed f front t),bytes⟩

noncomputable def view {α : Type} (A : HistoryByteSubmission.Program α) :=
  let H := answer (oracle a seed f front t)
  (evalWithAnswerFn H A,runLog H A)

theorem view_gap {α : Type} (A : HistoryByteSubmission.Program α)
    (event : α × QueryLog HistoryAddressResume.Spec → Prop) :
    |frequency (fun t : RingTape => event (view a seed f front t A)) -
      frequency (fun bs : Fin 4 → Block × Index => event (view a seed f front (completeTape 4 bs) A))| < 1/2^169 := by
  have gap := tape_bias 4 (fun t => event (view a seed f front t A))
  apply lt_of_le_of_lt gap
  norm_num [Params.v1Modulus]

abbrev FrontSample := ↥(stackPaths fieldChallenges 6 25 3)
abbrev Blocks := Fin 4 → Block

attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet

theorem parts (y : Path) (inside : y ∈ paths) :
    y.1.1 ∈ stackPaths fieldChallenges 6 25 3 ∧ y.1.2 ∈ Params.nega64ChallengeSet.C ∧
      y.2.1 ∈ Params.nega64ChallengeSet.C ∧ y.2.2.1 ∈ Params.nega64ChallengeSet.C ∧
      y.2.2.2 ∈ Params.nega64ChallengeSet.C := by
  rw [PathIndex.path_set] at inside
  simp only [stepTuples,Finset.mem_product] at inside
  exact ⟨inside.1.1,inside.1.2,inside.2⟩

def frontOf (y : ↥paths) : FrontSample := ⟨y.val.1.1,(parts y.val y.property).1⟩

noncomputable def ringsOf (y : Path) : Fin 4 → Math.NegaQ Q 64 := ![y.1.2,y.2.1,y.2.2.1,y.2.2.2]

noncomputable def liftWords (b : Blocks) (y : Path) : RingTape :=
  fun i => wordEquiv (.inl (b i,finFunctionFinEquiv (PathIndex.digits (ringsOf y i))))

theorem coefficient_readback (c : Math.NegaQ Q 64) (inside : c ∈ Params.nega64ChallengeSet.C) :
    challengeOfDigits (PathIndex.digits c) = c := by
  obtain ⟨i,h⟩ := Cycle.enumeration.surjective ⟨c,inside⟩
  have eq : (Cycle.challenge i).val = c := congrArg Subtype.val h
  rw [← eq]
  simp only [Cycle.challenge,PathIndex.digits_readback]

theorem lift_path (b : Blocks) (y : ↥paths) : path (frontOf y).val (liftWords b y.val) = y.val := by
  obtain ⟨_,h1,h2,h3,h4⟩ := parts y.val y.property
  simp only [path,liftWords,block_decodes,Equiv.symm_apply_apply]
  change ((y.val.1.1,challengeOfDigits (PathIndex.digits y.val.1.2)),challengeOfDigits (PathIndex.digits y.val.2.1),
    challengeOfDigits (PathIndex.digits y.val.2.2.1),challengeOfDigits (PathIndex.digits y.val.2.2.2)) = y.val
  rw [coefficient_readback _ h1,coefficient_readback _ h2,coefficient_readback _ h3,coefficient_readback _ h4]

noncomputable def tapeEmbedding : (Blocks × ↥paths) ↪ (FrontSample × RingTape) where
  toFun z := (frontOf z.2,liftWords z.1 z.2.val)
  inj' := by
    rintro ⟨b,y⟩ ⟨c,z⟩ eq
    have pathEq := congrArg (fun p : FrontSample × RingTape => path p.1.val p.2) eq
    change path (frontOf y).val (liftWords b y.val) = path (frontOf z).val (liftWords c z.val) at pathEq
    rw [lift_path,lift_path] at pathEq
    have words := congrArg Prod.snd eq
    refine Prod.ext (funext fun i => ?_) (Subtype.ext pathEq)
    exact congrArg Prod.fst (Sum.inl.inj (wordEquiv.injective (congrFun words i)))

theorem path_card : Fintype.card ↥paths = Fintype.card FrontSample * (5^64)^4 := by
  have shape (m k : ℕ) : (m*k)*(k*(k*k)) = m*k^4 := by ring
  simp only [FrontSample,Fintype.card_coe]
  refine (congrArg Finset.card PathIndex.path_set).trans ?_
  simp only [stepTuples,Finset.card_product,Cycle.count]
  exact shape _ _

theorem tape_ratio (k : ℕ) (pos : 0 < k) :
    1 - (((Q^5 / 5^64)^4 * (k*(5^64)^4) : ℕ) : ℚ) / ((k*(Q^5)^4 : ℕ) : ℚ) < 1/2^169 := by
  have cancel (u v m : ℚ) (hm : m ≠ 0) : (u * (m * v)) / (m * ((Q : ℚ)^5)^4) = u*v/((Q : ℚ)^5)^4 := by
    rw [mul_left_comm, mul_div_mul_left _ _ hm]
  push_cast
  rw [cancel _ _ _ (by exact_mod_cast Nat.ne_of_gt pos)]
  norm_num [Params.v1Modulus]

theorem raw_gap (event : FrontSample × RingTape → Prop) :
    |frequency event - frequency (event ∘ tapeEmbedding)| < 1/2^169 := by
  let : Nonempty ↥paths := paths_nonempty.to_subtype
  let : Nonempty Block := ⟨⟨0,by decide⟩⟩
  let : Nonempty FrontSample := Nonempty.map frontOf inferInstance
  have gap := frequency_gap tapeEmbedding event
  refine gap.trans_lt ?_
  rw [Fintype.card_prod,Fintype.card_prod,path_card]
  simp only [Blocks,RingTape,Words,Block,Fintype.card_fun,Fintype.card_fin]
  exact tape_ratio _ Fintype.card_pos

theorem full_view_gap {α : Type} (A : HistoryByteSubmission.Program α)
    (event : α × QueryLog HistoryAddressResume.Spec → Prop) :
    |frequency (fun z : FrontSample × RingTape => event (view a seed f z.1.val z.2 A)) -
      frequency (fun z : Blocks × ↥paths => event (view a seed f (frontOf z.2).val (liftWords z.1 z.2.val) A))| < 1/2^169 :=
  raw_gap _

open Finset Fintype
open scoped BigOperators

def blockCount := (Q^5 / 5^64)^4

noncomputable def enumerate : Fin (blockCount * paths.card) ≃ (Blocks × ↥paths) :=
  finProdFinEquiv.symm.trans (finFunctionFinEquiv.symm.prodCongr PathIndex.unrank)

abbrev Bits (slack : ℕ) := Fin (sampleWidth (blockCount * paths.card) slack) → Bool

theorem count_pos : 0 < blockCount * paths.card :=
  Nat.mul_pos (by decide : 0 < blockCount) (Finset.card_pos.mpr paths_nonempty)

noncomputable def bitTape (slack : ℕ) (bits : Bits slack) : FrontSample × RingTape :=
  tapeEmbedding (enumerate (modSample count_pos _ bits))

open Classical in
theorem bit_gap (slack : ℕ) (event : FrontSample × RingTape → Prop) :
    |(frequency event : ℝ) - (frequency (fun bits : Bits slack => event (bitTape slack bits)) : ℝ)| <
      1/2^169 + 1/2^slack := by
  classical
  let test (i : Fin (blockCount * paths.card)) : ℝ := if event (tapeEmbedding (enumerate i)) then 1 else 0
  have bias := modSample_bias count_pos slack test
    (fun i => by dsimp [test]; split <;> norm_num) (fun i => by dsimp [test]; split <;> norm_num)
  let standard (y : Blocks × ↥paths) : ℝ := if event (tapeEmbedding y) then 1 else 0
  have total : (∑ i, test i) = ∑ y, standard y := Equiv.sum_comp enumerate standard
  rw [total] at bias
  have freq {T : Type} [Fintype T] (p : T → Prop) : (frequency p : ℝ) = (∑ x, if p x then (1:ℝ) else 0) / Fintype.card T := by
    simp only [frequency,Rat.cast_div,Rat.cast_natCast,sum_boole]
  have card := Fintype.card_congr enumerate
  rw [Fintype.card_fin] at card
  have sampled : |(frequency (event ∘ tapeEmbedding) : ℝ) - (frequency (fun bits : Bits slack => event (bitTape slack bits)) : ℝ)| ≤ 1/2^slack := by
    rw [abs_sub_comm,freq,freq,← card]
    simp only [test,standard,bitTape,Bits,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Nat.cast_pow,Nat.cast_ofNat,
      Function.comp_apply] at bias ⊢
    convert! bias using 4
  have ideal : |(frequency event : ℝ) - (frequency (event ∘ tapeEmbedding) : ℝ)| < 1/2^169 := by
    have h := (Rat.cast_lt (K := ℝ)).2 (raw_gap event)
    simpa only [Rat.cast_abs,Rat.cast_sub,Rat.cast_div,Rat.cast_pow,Rat.cast_one,Rat.cast_ofNat] using h
  exact (abs_sub_le _ _ _).trans_lt (add_lt_add_of_lt_of_le ideal sampled)

theorem bit_view_gap {α : Type} (A : HistoryByteSubmission.Program α) (slack : ℕ)
    (event : α × QueryLog HistoryAddressResume.Spec → Prop) :
    |(frequency (fun z : FrontSample × RingTape => event (view a seed f z.1.val z.2 A)) : ℝ) -
      (frequency (fun bits : Bits slack => let z := bitTape slack bits; event (view a seed f z.1.val z.2 A)) : ℝ)| <
      1/2^169 + 1/2^slack :=
  bit_gap slack _

end ProtogaLattice.Exec.IVC.HistoryRawPath
