import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.VectorOutput
import ProtogaLattice.Spec.Security.ModuleSIS.Wire

/-! # Conversion from v1 coefficient words to Paper 2 indexed integer answers -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitnessWriter

open AdaptiveFoldGame Params.ModuleSISWire

private abbrev Buffer := List UInt8 × List Bool

private def emit (bits : List Bool) (s : Buffer) : Buffer := (s.1,bits.reverseAux s.2)

private def word (s : Buffer) : Option Buffer := do
  let a ← decodeCoeff Params.v1Modulus (s.1.take 8)
  return emit (integer (centre a)) (s.1.drop 8,s.2)

private def table {n : ℕ} (item : Buffer → Option Buffer) : List (Fin n) → Buffer → Option Buffer
  | [],s => some (s.1,false :: s.2)
  | i::is,s => do
    let next ← item (emit (true :: true :: natural i.val) s)
    table item is next

def convert (m d : ℕ) (input : List UInt8) : Option (List Bool) := do
  let (rest,rev) ← table (table word (List.finRange d)) (List.finRange m) (input,[])
  if rest.isEmpty then return rev.reverse else none

private theorem emit_bits (bits : List Bool) (input : List UInt8) (rev : List Bool) :
    emit bits (input,rev) = (input,bits.reverse ++ rev) := by simp [emit,List.reverseAux_eq]

private theorem table_run {n : ℕ} (item : Buffer → Option Buffer) (source : Fin n → List UInt8)
    (code : Fin n → List Bool)
    (one : ∀ i tail rev, item (source i ++ tail,rev) = some (tail,(code i).reverse ++ rev))
    (is : List (Fin n)) (tail : List UInt8) (rev : List Bool) :
    table item is (is.flatMap source ++ tail,rev) = some (tail,
      (records is (fun i => true :: (natural i.val ++ code i))).reverse ++ rev) := by
  induction is generalizing rev with
  | nil => rfl
  | cons i is ih =>
    simp only [List.flatMap_cons,List.append_assoc,table,emit_bits,one,Option.bind_eq_bind,Option.bind_some,ih,records,
      List.reverse_append,List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append]

private theorem word_run (a : Fin Params.v1Modulus) (tail : List UInt8) (rev : List Bool) :
    word (wordBytes 8 a.val ++ tail,rev) = some (tail,(integer (centre a)).reverse ++ rev) := by
  have len := length_wordBytes 8 a.val
  have take_ := List.take_left (l₁ := wordBytes 8 a.val) (l₂ := tail)
  have drop_ := List.drop_left (l₁ := wordBytes 8 a.val) (l₂ := tail)
  rw [len] at take_ drop_
  simp only [word,take_,drop_,(decodeCoeff_eq_some (by decide) _ a).mpr rfl,Option.bind_eq_bind,Option.bind_some,emit_bits,pure]

theorem canonical {m d : ℕ} (v : Fin m → RqC Params.v1Modulus d) :
    convert m d (RqC.encodeVec v) = some (witness (fun i j => centre ((v i).coeff j))) := by
  have row (i : Fin m) tail rev :
      table word (List.finRange d) (RqC.encode (v i) ++ tail,rev) = some (tail,
        (indexed fun j => integer (centre ((v i).coeff j))).reverse ++ rev) := by
    have scan := table_run word (fun j => wordBytes 8 ((v i).coeff j).val)
      (fun j => integer (centre ((v i).coeff j))) (fun j => word_run _) (List.finRange d) tail rev
    simpa only [RqC.encode,encodeFn,List.ofFn_eq_map,← List.flatMap_def,indexed] using scan
  have scan := table_run (table word (List.finRange d)) (fun i => RqC.encode (v i))
    (fun i => indexed fun j => integer (centre ((v i).coeff j))) row (List.finRange m) [] []
  simp only [List.append_nil] at scan
  unfold convert
  simp only [RqC.encodeVec,encodeFn,List.ofFn_eq_map,← List.flatMap_def,scan,Option.bind_eq_bind,Option.bind_some,List.isEmpty_nil,
    ↓reduceIte,List.reverse_reverse,pure,witness,indexed]

def report (out : List Bool) : Option (List Bool) :=
  (readOctets (KeyOracleVectorOutput.vector out)).bind (convert (2^19) 64)

theorem writes (app : Encoding Application) (out : List Bool) (z : ModuleSISOracle.Witness)
    (read : KeyOracleWitness.read app out = some z) :
    report out = some (witness z) ∧ (KeyOracleVectorOutput.vector out).length = 2^31 ∧
      (witness z).length = witnessWidth z ∧ witnessWidth z ≤ widthBound 63 ∧
      ((∀ i j, (z i j).natAbs ≤ 2^24) → witnessWidth z ≤ widthBound 25) := by
  have parsed := KeyOracleVectorOutput.preservation app out z read
  change (((readOctets (KeyOracleVectorOutput.vector out)).bind (RqC.decodeVec (2^19))).map
    KeyOracleWitness.coefficients) = some z at parsed
  obtain ⟨v,raw,rfl⟩ := Option.map_eq_some_iff.mp parsed
  obtain ⟨bytes,octets,decoded⟩ := Option.bind_eq_some_iff.mp raw
  have eqBytes := (RqC.decodeVec_eq_some_iff (by decide) _ _).mp decoded
  subst bytes
  refine ⟨?_,?_,witness_exact _,?_,?_⟩
  · rw [report,octets,Option.bind_some]
    exact canonical v
  · rw [← seedBits_readOctets octets,seedBits_length,RqC.length_encodeVec]
    decide
  · rw [← witness_exact]
    apply witness_length
    intro i j
    change (centre _).natAbs < _
    rw [centre_eq_valMinAbs]
    exact (ZMod.natAbs_valMinAbs_le _).trans_lt (by decide)
  · intro short
    rw [← witness_exact]
    exact witness_length _ _ fun i j => (short i j).trans_lt (by decide)

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleWitnessWriter
