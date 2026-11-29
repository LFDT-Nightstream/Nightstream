import CompressionDraws
import NightstreamFPrime.Export.BoundedDepth.CompressionSponge

open Aeneas Aeneas.Std Result nightstream
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle
open NightstreamFPrime.Export.BoundedDepth.CompressionSponge
open neo_transcript.poseidon2

namespace Nightstream.TranscriptEvents

abbrev State := Poseidon2Transcript
abbrev Event := Operation K

def fields (xs : List U64) := xs.map Nightstream.ReadCoin.fieldLane

inductive Steps : State → List Event → State → Prop where
  | nil (s) : Steps s [] s
  | absorb {s after finish : State} {xs : Slice U64} {events : List Event} (call : s.absorb_v1_2 xs = .ok after)
      (tail : Steps after events finish) : Steps s (.absorb (fields xs.val) :: events) finish
  | draw {s after finish : State} {coin : FoldCoin} {value : K} {events : List Event} (call : s.read_coin_v1_2 = .ok (coin, after))
      (lanes : fields coin.value.val = serializeK value)
      (tail : Steps after events finish) : Steps s (.draw value :: events) finish

theorem append {s mid finish : State} {xs ys : List Event} (left : Steps s xs mid) (right : Steps mid ys finish) :
    Steps s (xs ++ ys) finish := by
  induction left with
  | nil => exact right
  | absorb call _ ih => exact .absorb call (ih right)
  | draw call lanes _ ih => exact .draw call lanes (ih right)

def erase : Event → Operation Unit
  | .absorb xs => .absorb xs
  | .draw _ => .draw ()

end Nightstream.TranscriptEvents
