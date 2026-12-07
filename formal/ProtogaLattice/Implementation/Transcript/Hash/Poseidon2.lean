/-!
# Poseidon2 over a prime field, executable

The Poseidon2 permutation (Grassi, Khovratovich and Schofnegger, ePrint 2023/323) as ordinary
executable functions over `Fin q`. It uses only Lean core: no Mathlib, Std or Batteries. DR-008
(`paper/decisions/DR-008-recursion-transcript.md`) makes it v1's transcript hash, and
`paper/checks/poseidon2_params.py` derives v1's parameters.

* `Params`: a width that is a multiple of 4, the S-box degree `α`, `R_F` full and `R_P` partial
  rounds, the round constants (one row per round: `width` entries for a full round, one for a
  partial round) and the internal diagonal `d`.
* `permute`: `M_E`, then `R_F / 2` full rounds, `R_P` partial rounds and `R_F / 2` full rounds. A
  full round adds its constants, applies `x^α` to every element and then `M_E`. A partial round
  adds its constant to element 0, applies `x^α` to element 0 and then `M_I`, which maps `x` to
  `y_i = Σ_j x_j + d_i x_i`. `M_E` is `circ(2 M_4, M_4, …, M_4)` with Plonky3's
  `M_4 = circ(2, 3, 1, 1)` (`MDSMat4`).
* `grainConstants`: the reference's round constants from its Grain LFSR, as in HorizenLabs'
  `poseidon2_rust_params.sage` (field type `1`, S-box type `0`).
* `v1`: DR-008's instance over `q = 2^64 − 59` (DR-022, DR-026), the one SuperNeo uses: width
  16, `x^7`, 8 full and 22 partial rounds, the Grain constants for `(8, 22)` and SuperNeo's
  small-integer diagonal, as `paper/checks/poseidon2_params.py` derives and checks them.

`tests/Exec/ExecPoseidon2.lean` checks that `grainConstants` gives `v1`'s constants, and checks
the permutation of `(0, …, 15)` against `vectors/poseidon2/v1.json`.

The layout of `permute` follows SuperNeo's `NightstreamFPrime/Spec/Poseidon2.lean`
(Apache-2.0), with parameters as data. The external matrix's `M_4` is Plonky3's (MIT or
Apache-2.0).
-/

namespace ProtogaLattice.Exec

namespace Poseidon2

/-- A Poseidon2 instance over `Fin q`. -/
structure Params where
  width : Nat
  alpha : Nat
  fullRounds : Nat
  partialRounds : Nat
  /-- One row per round, `width` entries for a full round and one for a partial round. -/
  roundConstants : List (List Nat)
  /-- The internal layer's diagonal: `M_I = J + diag(d)`. -/
  diagonal : List Nat

variable {q : Nat} [NeZero q]

/-- `x^n` by squaring. -/
def pow (x : Fin q) : Nat → Fin q
  | 0 => 1
  | n + 1 =>
    let y := pow (x * x) ((n + 1) / 2)
    if (n + 1) % 2 = 0 then y else y * x
termination_by n => n
decreasing_by omega

/-- Plonky3's `M_4 = circ(2, 3, 1, 1)` on one block. -/
def m4 : List (Fin q) → List (Fin q)
  | [x0, x1, x2, x3] =>
    [2 * x0 + 3 * x1 + x2 + x3, x0 + 2 * x1 + 3 * x2 + x3,
      x0 + x1 + 2 * x2 + 3 * x3, 3 * x0 + x1 + x2 + 2 * x3]
  | other => other

/-- The sum of a list. -/
def sum (xs : List (Fin q)) : Fin q :=
  xs.foldl (· + ·) 0

/-- `M_E = circ(2 M_4, M_4, …, M_4)`: `M_4` on each block of four, then each element adds the sum,
over the blocks, of the elements at its position in the block. -/
def external (s : List (Fin q)) : List (Fin q) :=
  let blocks := (List.range (s.length / 4)).map fun b => m4 ((s.drop (4 * b)).take 4)
  let sums := (List.range 4).map fun i => sum (blocks.map fun blk => blk.getD i 0)
  blocks.flatMap fun blk => (List.range 4).map fun i => blk.getD i 0 + sums.getD i 0

/-- `M_I = J + diag(d)`: `y_i = Σ_j x_j + d_i x_i`. -/
def internal (diagonal : List Nat) (s : List (Fin q)) : List (Fin q) :=
  let total := sum s
  (List.range s.length).map fun i => total + Fin.ofNat q (diagonal.getD i 0) * s.getD i 0

/-- Round `r` of `permute`. -/
def round (P : Params) (r : Nat) (s : List (Fin q)) : List (Fin q) :=
  let consts := P.roundConstants.getD r []
  if r < P.fullRounds / 2 ∨ P.fullRounds / 2 + P.partialRounds ≤ r then
    external ((List.range s.length).map fun i =>
      pow (s.getD i 0 + Fin.ofNat q (consts.getD i 0)) P.alpha)
  else
    internal P.diagonal ((List.range s.length).map fun i =>
      if i = 0 then pow (s.getD 0 0 + Fin.ofNat q (consts.getD 0 0)) P.alpha else s.getD i 0)

/-- The Poseidon2 permutation of a state of `P.width` elements. -/
def permute (P : Params) (s : List (Fin q)) : List (Fin q) :=
  (List.range (P.fullRounds + P.partialRounds)).foldl (fun s r => round P r s) (external s)

/-! ## The reference's round constants -/

/-- The bits of `v`, most significant first, `n` of them. -/
def bitsBE (n v : Nat) : List Bool :=
  (List.range n).reverse.map fun i => v.testBit i

/-- The Grain LFSR's 80 initial bits: field type, S-box type, field size, width, `R_F`, `R_P`,
then 30 ones. -/
def grainInit (n t fullRounds partialRounds : Nat) : List Bool :=
  bitsBE 2 1 ++ bitsBE 4 0 ++ bitsBE 12 n ++ bitsBE 12 t ++ bitsBE 10 fullRounds ++
    bitsBE 10 partialRounds ++ List.replicate 30 true

/-- One step of the LFSR: the new bit `b_62 ⊕ b_51 ⊕ b_38 ⊕ b_23 ⊕ b_13 ⊕ b_0`, shifted in. -/
def grainStep (s : List Bool) : Bool × List Bool :=
  let b := s.getD 62 false ^^ s.getD 51 false ^^ s.getD 38 false ^^ s.getD 23 false ^^
    s.getD 13 false ^^ s.getD 0 false
  (b, s.drop 1 ++ [b])

/-- `count` output bits of the self-shrinking generator: of each pair of LFSR bits, the second if
the first is `1`. `fuel` bounds the LFSR steps. -/
def grainBits : Nat → Nat → List Bool → List Bool × List Bool
  | 0, _, s => ([], s)
  | _, 0, s => ([], s)
  | count + 1, fuel + 1, s =>
    let (b₁, s₁) := grainStep s
    let (b₂, s₂) := grainStep s₁
    if b₁ then
      let (rest, s₃) := grainBits count fuel s₂
      (b₂ :: rest, s₃)
    else grainBits (count + 1) fuel s₂

/-- An `n`-bit word from the stream, most significant bit first, and the state after it. -/
def grainWord (n : Nat) (s : List Bool) : Nat × List Bool :=
  let (bits, s') := grainBits n (64 * n) s
  (bits.foldl (fun acc b => 2 * acc + if b then 1 else 0) 0, s')

/-- `count` field elements: `n`-bit words, each redrawn when not below `q`, and the state after
them. -/
def grainElements (n : Nat) : Nat → Nat → List Bool → List Nat × List Bool
  | 0, _, s => ([], s)
  | _, 0, s => ([], s)
  | count + 1, fuel + 1, s =>
    let (v, s') := grainWord n s
    if v < q then
      let (rest, s'') := grainElements n count fuel s'
      (v :: rest, s'')
    else grainElements n (count + 1) fuel s'

/-- The LFSR after its 160 discarded bits. -/
def grainStart (n t fullRounds partialRounds : Nat) : List Bool :=
  (List.range 160).foldl (fun s _ => (grainStep s).2) (grainInit n t fullRounds partialRounds)

/-- The round constants as one list, in round order. -/
def grainFlat (n t fullRounds partialRounds : Nat) : List Nat :=
  (grainElements (q := q) n (t * fullRounds + partialRounds)
    (2 * (t * fullRounds + partialRounds) + 64) (grainStart n t fullRounds partialRounds)).1

/-- The reference's round constants: `t` per full round and one per partial round, in round
order. -/
def grainConstants (n t fullRounds partialRounds : Nat) : List (List Nat) :=
  let rec rows : Nat → List Nat → List (List Nat)
    | 0, _ => []
    | r + 1, xs =>
      let k := if (fullRounds + partialRounds - (r + 1)) < fullRounds / 2 ∨
        fullRounds / 2 + partialRounds ≤ fullRounds + partialRounds - (r + 1) then t else 1
      xs.take k :: rows r (xs.drop k)
  rows (fullRounds + partialRounds) (grainFlat (q := q) n t fullRounds partialRounds)

/-! ## v1's instance (DR-008, DR-022, DR-026) -/

/-- v1's modulus, `2^64 − 59`. -/
def modulus : Nat := 18446744073709551557

/-- v1's 150 round constants, `grainConstants 64 16 8 22` over `2^64 − 59`
(`tests/Exec/ExecPoseidon2.lean`). They equal `vectors/poseidon2/v1.json`, which
`poseidon2_params.py` writes. -/
def v1RoundConstants : List (List Nat) := [
  [1579613653969377219, 15509510893087893340, 10090715174060125222, 5625716564419252202,
   3006005019077469174, 18314693207014427912, 10170571510627764565, 2027625550790675754,
   3983470257916202094, 3423470109396435354, 3450488264035752368, 3151070045406026687,
   13462781804006123550, 13288575772684627216, 13745549378090937523, 7780139165529418388],
  [11699769881923825909, 4349260652212695338, 8228348357294662898, 12037145371429260559,
   7743383997471469184, 7842006993218978420, 18369471830829996810, 10157815501749214163,
   11128005290408113568, 12272917402811871099, 106820976709770637, 6178857985076893256,
   14036787039817180193, 1659458828486927362, 15938183887757779615, 10060334973073197601],
  [12437259172286625042, 3143835545170851304, 14361575850007152549, 11810209965918630788,
   17667700303515849362, 13451932870729425780, 17496644301504593329, 1778669202480014256,
   11124488067381312952, 14273583775934080755, 13257379154210125715, 15182093233826554989,
   5343815959848316783, 5696193414571279556, 6089787229781325813, 3717595218375990594],
  [12355842859741995537, 14160921043125059199, 13682913322779819091, 12343504462597575239,
   14249643564311509087, 15849758561085927402, 12186564686511703262, 690520822232718983,
   684200944081655198, 6008958449718781068, 3098079696536837500, 12083506578988585239,
   6489163969976034646, 1186411428667285248, 11192474480021157091, 17095617549195818058],
  [2949845317987848448],
  [6935557324168256069],
  [2055390472619727748],
  [12399309956582731760],
  [3088058410657255303],
  [8790959064194804235],
  [4582664136559626757],
  [14821962908959377092],
  [2002685046256118388],
  [15689593639089632368],
  [10512046881800463697],
  [11973738501993105496],
  [13009070935614847359],
  [12908033183314664096],
  [9530849385991780809],
  [17528314872631229800],
  [17869527288639567155],
  [7829055113315023688],
  [3256047469251174543],
  [3015723851705964382],
  [5177282273995529875],
  [16035152896984012190],
  [15766898731627159621, 6714370142978148338, 5906664861467821209, 2197120128337974909,
   9400421283898153864, 16740473708727660723, 7287335615015370599, 12399217337488717232,
   12655834778591227242, 7516917516498792203, 17291898461659961460, 3483661079725019706,
   18038566855851505564, 6166154478921479976, 8824538844032254328, 17138720803294251067],
  [4158286797471309733, 1589482450994236426, 4836112672767737407, 6108317238076822824,
   11174425919404088598, 2755155124184744585, 13202523778257173956, 6643835433125335951,
   2748965361441888477, 14297205492001640506, 12595977886586773319, 257624298448087449,
   2744326799038764281, 9097808034015176417, 5523099006222423939, 7256201493271212720],
  [9738621014989498753, 237412858668409460, 6405904454922718574, 16343835012250148340,
   9342245617122491936, 824922755340087111, 5398764608665671277, 16030622638137836774,
   4921899302518525668, 10676667276121395674, 16304445044992359788, 587812931475326787,
   7627897473303434798, 2633542348821978290, 5714662808802647771, 15665352327749112015],
  [8041781683128153420, 13172746155287932121, 6611413049825339003, 9076340683484238287,
   12295614633782496176, 11414162089917699064, 13658053783093222498, 16216654076620539925,
   17782598995085730495, 18362903988365127450, 11596821426909532371, 13499421621575350806,
   15256312875610823807, 1558929959921731273, 17567284148478398281, 4615393526180652407]]

/-- v1's internal diagonal (DR-025), SuperNeo's `[1, 2, −2, 3, −3, 4, −4, −5, 6, −6, 7, −7, 8,
−8, 9, −9]` as elements of `F_q`. That it meets the reference's conditions (the minimal polynomial
of `M_I^k` is irreducible of degree 16 for every `k ≤ 32`, the subspace-trail checks, and distinct
entries of `d + 1` outside `{0, 1}`) is checked in `paper/checks/poseidon2_params.py`, not here. -/
def v1Diagonal : List Nat :=
  [1, 2, 18446744073709551555, 3,
    18446744073709551554, 4, 18446744073709551553, 18446744073709551552,
    6, 18446744073709551551, 7, 18446744073709551550,
    8, 18446744073709551549, 9, 18446744073709551548]

/-- DR-008's instance under DR-026, the one SuperNeo uses: width 16, `x^7`, 8 full and 22
partial rounds. -/
def v1 : Params where
  width := 16
  alpha := 7
  fullRounds := 8
  partialRounds := 22
  roundConstants := v1RoundConstants
  diagonal := v1Diagonal

end Poseidon2

end ProtogaLattice.Exec
