import scripts.Create.JointRows

namespace CreateHistory.JointCircuit

structure Switch where
  first : ℕ
  second : ℕ
  left : ℕ
  rightLive : Bool

structure Routing where
  switches : Array Switch
  outputs : Array ℕ

private structure Wire where
  index : ℕ
  word : ℕ
  dest : ℕ
  deriving Inhabited

private def pairOrder (words : Array ℕ) : Array ℕ :=
  (Array.range words.size).qsort fun i j =>
    words[i]! < words[j]! || (words[i]! == words[j]! && i < j)

-- A. Waksman, A Permutation Network (1968). Colour input and output pairs oppositely.
private def banks (wires : Array Wire) (source : Array ℕ) : Array ℕ := Id.run do
  let n := wires.size
  let mut side := Array.replicate n 2
  let fixed := source[(n - 1) / 2 * 2]!
  for start in #[fixed] ++ Array.range n do
    if side[start]! != 2 then continue
    let mut pending := #[(start, 0)]
    for _ in [:2*n+1] do
      if pending.isEmpty then break
      let (i, b) := pending.back!
      pending := pending.pop
      if side[i]! != 2 then continue
      side := side.set! i b
      if i ^^^ 1 < n then pending := pending.push (i ^^^ 1, b ^^^ 1)
      let other := wires[i]!.dest ^^^ 1
      if other < n then pending := pending.push (source[other]!, b ^^^ 1)
  return side

private def gate (base : ℕ) (switches : Array Switch) (a b : Wire) (swap live : Bool) :
    Array Switch × Wire × Wire :=
  let (l, r) := if swap then (b, a) else (a, b)
  let i := base + 2 * switches.size
  (switches.push ⟨a.index, b.index, l.word, live⟩,
    {l with index := i}, {r with index := i + 1})

-- DR-038, Waksman.select. Only the final ROM wires are omitted.
private def route (base : ℕ) (wires : Array Wire) (keep : Array Bool)
    (switches : Array Switch) : ℕ → Array Switch × Array Wire
  | 0 => (switches, wires)
  | depth + 1 => Id.run do
    let n := wires.size
    if n < 2 || !keep.any id then return (switches, wires)
    let mut source := Array.replicate n 0
    for w in wires, i in [:n] do source := source.set! w.dest i
    let side := banks wires source
    let merges := (n - 1) / 2
    let pairs := (Array.range merges).map fun i => keep[2*i]! || keep[2*i+1]!
    let topMask := pairs.push keep[2*merges]!
    let bottomMask := if n % 2 == 0 then pairs.push keep[n-1]! else pairs
    let live := bottomMask.any id
    let mut sw := switches
    let mut top := #[]
    let mut bottom := #[]
    for i in [:n/2] do
      let (s, x, y) := gate base sw wires[2*i]! wires[2*i+1]! (side[2*i]! == 1) live
      sw := s
      top := top.push {x with dest := x.dest / 2}
      bottom := bottom.push {y with dest := y.dest / 2}
    if n % 2 == 1 then top := top.push {wires.back! with dest := wires.back!.dest / 2}
    let (s, xs) := route base top topMask sw depth
    let (s, ys) := route base bottom bottomMask s depth
    sw := s
    let mut outputs := #[]
    for i in [:merges] do
      if pairs[i]! then
        let (s', x, y) := gate base sw xs[i]! ys[i]! (side[source[2*i]!]! == 1) keep[2*i+1]!
        sw := s'
        outputs := (outputs.push x).push y
      else
        outputs := (outputs.push xs[i]!).push ys[i]!
    outputs := outputs.push xs[merges]!
    if n % 2 == 0 then outputs := outputs.push ys[merges]!
    return (sw, outputs)

def routing (slots rom : ℕ) (sources targets : Array ℕ) : IO Routing := do
  let n := sources.size
  unless n == targets.size do throw (IO.userError "unequal memory record counts")
  let mut destination := Array.replicate n 0
  for src in pairOrder sources, dst in pairOrder targets do
    unless sources[src]! == targets[dst]! do throw (IO.userError "unmatched memory record")
    destination := destination.set! src dst
  let wires := (Array.range n).map fun i => (⟨i, sources[i]!, destination[i]!⟩ : Wire)
  let keep := (Array.range n).map fun i => decide (i < slots ∨ slots + rom ≤ i)
  let (switches, outputs) := route n wires keep #[] n
  let mut retained := #[]
  for w in outputs, i in [:n] do
    if keep[i]! then
      unless w.word == targets[i]! do throw (IO.userError "incorrect memory routing")
      retained := retained.push w.index
  return ⟨switches, retained⟩

def routingPlan (slots rom ram : ℕ) : Routing := Id.run do
  let n := slots + rom + ram
  let wires := (Array.range n).map fun i => (⟨i, 0, i⟩ : Wire)
  let keep := (Array.range n).map fun i => decide (i < slots ∨ slots + rom ≤ i)
  let (switches, outputs) := route n wires keep #[] n
  let mut retained := #[]
  for w in outputs, i in [:n] do
    if keep[i]! then retained := retained.push w.index
  return ⟨switches, retained⟩

end CreateHistory.JointCircuit
