use akita_transcript::{ExtensionAtom, FieldAtom};
use jolt_field::{Ext2, Prime64Offset59};
use spongefish::NargReader;

pub type F = Prime64Offset59;
pub type E = Ext2<F>;
#[unsafe(no_mangle)]
pub fn field_atom(r: &mut NargReader) -> Option<F> {
    Some(
        <FieldAtom<F> as spongefish::FromNarg>::from_narg(r)
            .ok()?
            .into_inner(),
    )
}
#[unsafe(no_mangle)]
pub fn extension_atom(r: &mut NargReader) -> Option<E> {
    Some(
        <ExtensionAtom<F, E> as spongefish::FromNarg>::from_narg(r)
            .ok()?
            .into_inner(),
    )
}
#[unsafe(no_mangle)]
pub fn field_encode(value: F, output: &mut [u8; 8]) {
    use spongefish::Encoding;
    output.copy_from_slice(FieldAtom::new(value).encode().as_ref())
}
#[unsafe(no_mangle)]
pub fn ext_encode(value: E, output: &mut [u8; 16]) {
    use spongefish::Encoding;
    output.copy_from_slice(ExtensionAtom::<F, E>::new(value).encode().as_ref())
}
