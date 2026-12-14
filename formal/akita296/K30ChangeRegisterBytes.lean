import K30ChangeLedger
import W24CreateTypes
import VCVio.Algorithms.Sha2

/-! # DR-039. Canonical detached Coin transactions and their SHA-256 outpoints -/

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.K30.Change.Register

open Exec Exec.IVC.Lane.Change
open Fresh24.Transaction (Method)
open VCVio.Algorithms.Sha2 (sha256)
open VCVio.Algorithms.Encoding (natToBytesBE)

abbrev Bytes := List UInt8

def contract : ByteArray :=
  ⟨#[27, 192, 61, 24, 140, 110, 94, 74, 149, 61, 190, 108, 210, 42, 89, 225,
    110, 45, 24, 183, 211, 96, 43, 123, 38, 40, 54, 93, 31, 69, 96, 168]⟩

private def words (digest : ByteArray) : Method := fun i =>
  let pos := 4 * i.val
  UInt32.ofNat ((digest.extract pos (pos + 4)).data.foldr (fun b n => b.toNat + 256 * n) 0)

def debit := words (sha256 "debit".toUTF8)

-- Starstream dd77197, coordinator_abi::identity for the spend export with one by-value Coin.
def script : Method :=
  let payload := "starstream:coordinator:v1".toUTF8.data.toList ++ [0] ++ contract.data.toList ++
    (natToBytesBE 5 8).reverse ++ "spend".toUTF8.data.toList ++
    (natToBytesBE 1 8).reverse ++ [0xff, 0]
  words (sha256 ⟨payload.toArray⟩)

private def multihash (digest : ByteArray) : Bytes :=
  let alphabet := "abcdefghijklmnopqrstuvwxyz234567".toUTF8
  let n := digest.data.foldl (fun n b => 256 * n + b.toNat) 0x1220
  let digits := (List.range 55).map fun i => alphabet[((n <<< 3) >>> (5 * (54 - i))) % 32]!
  [0x78, 56, 'b'.toUInt8] ++ digits

private def smallUint (x : UInt8) : Bytes :=
  if x < 24 then [x] else [0x18, x]

private def signedLEB (x : UInt8) : Bytes :=
  if x < 64 then [x] else [x + 128, 0]

private def coinHeader : Bytes :=
  let pairs := List.ofFn fun i : Fin 4 =>
    (debit ⟨2 * i.val, by omega⟩).toNat + 2^32 * (debit ⟨2 * i.val + 1, by omega⟩).toNat
  [0x85] ++ multihash contract ++ [0x64] ++ "coin".toUTF8.data.toList ++
    [0x81, 0x84] ++ pairs.flatMap fun x => 0x1b :: natToBytesBE x 8

def coinBytes (amount initial : UInt8) : Bytes :=
  let fields := [1, amount, 1, initial, 2]
  let storage := fields.flatMap signedLEB
  let globals := ([1] ++ fields).zipIdx.flatMap fun (x, i) =>
    [0x82, if i == 2 || i == 4 then 1 else 0, 0x81] ++ smallUint x
  let memory := fields.zipIdx.flatMap fun (x, i) =>
    [0x83, 0] ++ smallUint (8 * (i + 1)).toUInt8 ++ [0x41, x]
  coinHeader ++ [0x40 + storage.length.toUInt8] ++ storage ++
    [0x81, 0x83, 0x81, 1, 0x86] ++ globals ++ [0x85] ++ memory

def issue : Bytes := [0x84, 0x80, 0x81] ++ coinBytes 100 100 ++ [0x80, 0x40]

def child (parent : Bytes) (amount : UInt8) : Bytes :=
  [0x84, 0x81, 0x82] ++ multihash (sha256 ⟨parent.toArray⟩) ++ [0, 0x82] ++
    coinBytes amount 100 ++ coinBytes 10 10 ++ [0x80, 0x40]

def first := child issue 90
def second := child first 80
def third := child second 70
def transactions : List Bytes := [issue, first, second, third]

def idOf (wire : Bytes) : Id :=
  let digest := words (sha256 ⟨wire.toArray⟩)
  fun i => Memory.natWord (digest i).toNat

def issued : Coin := ⟨idOf issue, 0, coinBytes 100 100, 100⟩
def a : Spend := ⟨issued, ⟨idOf first, 0, coinBytes 90 100, 90⟩, 10⟩
def b : Spend := ⟨a.change, ⟨idOf second, 0, coinBytes 80 100, 80⟩, 10⟩
def c : Spend := ⟨b.change, ⟨idOf third, 0, coinBytes 70 100, 70⟩, 10⟩

def authentic (wasm : ByteArray) (wires : List Bytes) : Bool :=
  decide (sha256 wasm = contract ∧ wires = transactions)

theorem authentic_iff (wasm : ByteArray) (wires : List Bytes) :
    authentic wasm wires = true ↔ sha256 wasm = contract ∧ wires = [issue, first, second, third] :=
  decide_eq_true_iff

end ProtogaLattice.Akita.K30.Change.Register

#audit_axioms ProtogaLattice.Akita.K30.Change.Register.authentic_iff
