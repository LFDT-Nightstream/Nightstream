mod atoms;
use akita_transcript::{
    ProtocolSiteId, VerifierChannel, exchange_extension_group, receive_field_group,
};
use jolt_field::{Ext2, Prime64Offset59 as F};
pub fn fields(state: &mut VerifierChannel<'_>, site: ProtocolSiteId, n: usize) -> Option<Vec<F>> {
    receive_field_group::<F>(state, site, n).ok()
}
pub fn extensions(
    state: &mut VerifierChannel<'_>,
    site: ProtocolSiteId,
    v: &mut [Ext2<F>],
) -> bool {
    exchange_extension_group::<F, Ext2<F>, _>(state, site, v).is_ok()
}
