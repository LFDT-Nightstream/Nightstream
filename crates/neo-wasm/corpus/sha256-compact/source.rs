#![no_std]

use sha2::{Digest, Sha256};

#[repr(align(4))]
struct Output([u8; 32]);

static mut OUTPUT: Output = Output([0; 32]);

#[no_mangle]
pub extern "C" fn sha256(a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u32) -> *const u8 {
    let mut input = [0u8; 32];
    for (bytes, word) in input.chunks_exact_mut(4).zip([a, b, c, d, e, f, g, h]) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    let digest = Sha256::digest(input);
    unsafe {
        core::ptr::addr_of_mut!(OUTPUT.0).write(digest.into());
    }
    core::ptr::addr_of!(OUTPUT).cast()
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

#[no_mangle]
pub unsafe extern "C" fn memcpy(dst: *mut u8, src: *const u8, len: usize) -> *mut u8 {
    for i in 0..len {
        dst.add(i).write_volatile(src.add(i).read_volatile());
    }
    dst
}

#[no_mangle]
pub unsafe extern "C" fn memset(dst: *mut u8, value: i32, len: usize) -> *mut u8 {
    for i in 0..len {
        dst.add(i).write_volatile(value as u8);
    }
    dst
}
