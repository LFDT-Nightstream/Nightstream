import ProtogaLattice.Implementation.Export.Parameters.Vectors
import ProtogaLattice.Proofs.Parameters.Adps16Gate

/-! # Parameter vectors for the rank-16 radix-7 profile -/

namespace ProtogaLattice.Export.ParamsVectors

open Lean ProtogaLattice.Params ProtogaLattice.RoK

def key28File : Json :=
  let p := v2Key28
  let rounds := p.laneRoundList p.logM
  let lookup := ((p.m * p.N + 2 * p.gammaInf + 1 : ℕ) : ℚ) / p.q
  let errors := 128 * lookup ^ 4 + ((127 + p.κ + 1 + 4 + 63 + 2 + 31 + 3 + 2 + 2 : ℕ) : ℚ) / p.q ^ 2
  Json.mkObj [
    ("schema", toJson "pgl-vectors/params/v2_key28/v1"), ("words", toJson (p.words.map toString)),
    ("radix", toJson (2 * p.B + 1)), ("field_digits", toJson 23), ("nc_b", toJson p.bNC),
    ("gamma_inf", toJson p.gammaInf), ("T_op", toJson p.T), ("nonce_bits", toJson 8),
    ("msis", Json.mkObj [("radix7_key28", instJson p.wholeL2MSIS),
      ("ternary_key28", instJson v2Key28Ternary.wholeL2MSIS)]),
    ("adps16_ceiling", nat adps16Ceiling),
    ("knowledge_errors", Json.mkObj [("step", frac (knowledgeError rounds)),
      ("step_tree_size", nat (treeSize rounds))]),
    ("compress_error_128_ok", toJson (decide (errors ≤ 1 / 2 ^ 120))),
    ("sizes", Json.mkObj [("proof_bytes", nat (p.laneProofBits / 8)), ("acc_elems", nat p.laneAccElems)]),
    ("theorems", toJson ["ProtogaLattice.Params.v2Key28_parameters",
      "ProtogaLattice.Params.v2Key28_step_knowledgeError_lt",
      "ProtogaLattice.Params.v2Key28_bounds_below_ceiling",
      "ProtogaLattice.Exec.Compress.Lane.v2Key28_compress_error_128"])]

end ProtogaLattice.Export.ParamsVectors
