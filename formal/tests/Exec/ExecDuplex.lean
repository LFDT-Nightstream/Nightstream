import ProtogaLattice.Implementation.Transcript.FiatShamir.Duplex
import ProtogaLattice.Spec.Parameters.V1

/-!
# DR-008's duplex against the Python reference

`paper/checks/poseidon2_params.py` implements DR-008's sponge independently and pins its outputs
on fixed inputs: v1's step on the lane cube (DR-030), its pattern at `2^19` and `κ = 17` under v1's
parameter words, with the absorbed elements `0, 1, 2, …` in order, and the accumulator digest of
`0, …, 1977`. Each `#guard` below recomputes one of them with `Implementation.Transcript.FiatShamir.Duplex`: both tags,
the first elements of `sum/alpha`, the challenge `fold/delta`, and the digest, also computed as a
transcript. Every number here is the script's, not Lean's own: the tags, `sum/alpha` and the digest
are its pins (DR-022, DR-026, DR-030, `PIN`), and `fold/delta` and the step's calls are its duplex
with a request of `C` reading five elements, decoded by a Python transcription of DR-023's decoder.
The last two count the permutation calls on those runs: 177 for the step, whose pattern has no
public state, and 165 for the digest. The sponge goes through `Poseidon2Fast`'s `@[csimp]` word path, so
these also check it.
-/

namespace ProtogaLattice.Tests.ExecDuplex

open ProtogaLattice.Exec Duplex

instance : NeZero Poseidon2.modulus := ⟨by decide⟩

/-- v1's modulus. -/
abbrev Q : Nat := Poseidon2.modulus

/-- DR-008's step pattern at v1's sizes, the step on the lane cube's (DR-027, section 7, at
`kl = kh`): `κ N = 1088`, the sum-check's `α` (`ℓ = 25`), `β_lo` (`ℓ_lo = 6`) and `γ`, its `25`
rounds of `8` elements of `E`, the `6` values of `E` of each instance, `λ⃗` of `3` elements of `E`,
the claims `Ŷ_1` and `Ŷ_0` of `ν = 2` ring elements of `N = 64` coefficients each, then `σ`, `δ`,
`F` (`t = 1` ring element), `α_f` and `c`. -/
def stepPattern : List Op :=
  [absorbPattern "pgl/pp" 4, absorbPattern "pgl/index" 1, absorbPattern "acc/digest" 4,
    absorbPattern "fresh/cm" 1088, squeezePattern "sum/alpha" kindE 25,
    squeezePattern "sum/beta" kindE 6, squeezePattern "sum/gamma" kindE 1] ++
  (List.range 25).flatMap (fun _ => [absorbPattern "sum/round" 16, squeezePattern "sum/r" kindE 1]) ++
  [absorbPattern "sum/values" 24, squeezePattern "sum/lambda" kindE 3,
    absorbPattern "sum/claims" 256, squeezePattern "fold/sigma" kindC 1,
    squeezePattern "fold/delta" kindC 1, absorbPattern "fold/F" 64,
    squeezePattern "fold/alpha" kindC 1, squeezePattern "fold/c" kindC 1]

/-- The accumulator digest's pattern on the lane cube: `(κ + ν + t + 2) N + 2(ℓ_lo + ℓ_hi) +
2(ℓ₂ + 1) + 2 s N = 1978` elements, the accumulator `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`. -/
def accPattern : List Op :=
  [absorbPattern "acc/instance" 1978, squeezePattern "acc/digest" kindF 4]

/-- DR-007's parameter words `q, N, κ, m, n, d, k, ν, L, B, B_C, T` of `Params.v1`. -/
def v1Params : List Nat := Params.v1.words

def stepTag : Fin Q × Fin Q := tag "ProtogaLattice/v1/step/poseidon2" v1Params stepPattern

def accTag : Fin Q × Fin Q := tag "ProtogaLattice/v1/acc/poseidon2" v1Params accPattern

/-- The pattern with the absorbed elements `n, n + 1, …` in order. -/
def counting : List Op → Nat → List Op
  | [], _ => []
  | o :: os, n =>
    match o.kind with
    | .absorb =>
      let k := wordValue o.payload
      ⟨.absorb, o.label, (List.range k).flatMap fun i => wordBytes 8 (n + i)⟩ :: counting os (n + k)
    | .squeeze => o :: counting os n

/-- The centred coefficients of the challenge that `challengeOfDraw` reads from five elements. -/
def challengeCoeffs (xs : List (Fin Q)) : List Int :=
  let c : RqC Q 64 := challengeOfDraw fun k : Fin 5 => xs.getD k 0
  List.ofFn fun h => let v := (c.coeff h).val; if v ≤ 2 then (v : Int) else (v : Int) - Q

#guard stepPattern.length == 65

#guard (stepTag.1.val, stepTag.2.val) == (5053108406132448126, 9194861601340991460)
#guard (accTag.1.val, accTag.2.val) == (5608227817609446834, 8882037263987475139)

#guard ((run v1 stepTag ((counting stepPattern 0).take 5)).2.take 2).map Fin.val ==
  [2247064057505215749, 17793747620096481018]

#guard ((run v1 stepTag ((counting stepPattern 0).take 62)).2.map Fin.val) ==
  [13138834850322436944, 3548201317530346223, 10232089186362682221, 3978704730656757091,
    3744192562658971270]

#guard challengeCoeffs (run v1 stepTag ((counting stepPattern 0).take 62)).2 ==
  [0, 1, -2, 1, -2, -2, -2, -2, -1, 2, 0, 0, 0, -1, -2, -1, 0, 1, 2, -2, -1, -2, 2, -2, 2, 2, 2, 0,
    -1, 1, 2, -1, 1, 0, -2, 1, 0, -1, -1, 2, -2, 2, -1, 0, 0, 0, 0, -2, 0, 0, -2, 1, 2, -2, 1, 1, 1,
    -1, 2, -1, -2, -1, 0, 0]

#guard (hash v1 accTag ((List.range 1978).map (Fin.ofNat Q)) 4).map Fin.val ==
  [4517205746244921480, 18330830910656546910, 12212659890605826228, 12682059493473013913]

#guard (run v1 accTag (counting accPattern 0)).2 ==
  hash v1 accTag ((List.range 1978).map (Fin.ofNat Q)) 4

#guard (RoK.OracleComp.runCount (RoK.Duplex.run (rootOf stepTag) ((counting stepPattern 0).map opOf))
  (v1 (q := Q)).permute).2 == 177

#guard (RoK.OracleComp.runCount (RoK.Duplex.hash (rootOf accTag) ((List.range 1978).map (Fin.ofNat Q)) 4)
  (v1 (q := Q)).permute).2 == 165

end ProtogaLattice.Tests.ExecDuplex
