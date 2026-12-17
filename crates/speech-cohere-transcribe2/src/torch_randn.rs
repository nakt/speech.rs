//! Re-implementation of the CPU `torch.randn` procedure (float32, length >= 16).
//!
//! The procedure is mt19937 -> 24 bit uniform values -> Box-Muller in blocks of 16.
//! Bit-exact agreement with PyTorch is not a goal: `ln`, `cos` and `sin` come from
//! the Rust standard library.

use thiserror::Error;

/// Errors from [`torch_randn`].
#[derive(Debug, Error)]
pub enum RandnError {
    /// PyTorch uses a different procedure below 16 elements, which is not implemented.
    #[error("torch_randn needs at least 16 elements, got {0}")]
    TooShort(usize),
}

const N: usize = 624;
const M: usize = 397;

/// The 32 bit Mersenne Twister (MT19937) with the standard `init_genrand` seeding.
pub struct Mt19937 {
    state: [u32; N],
    index: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; N];
        state[0] = seed;
        for i in 1..N {
            let prev = state[i - 1];
            state[i] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: N }
    }

    fn regenerate(&mut self) {
        for i in 0..N {
            let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % N] & 0x7fff_ffff);
            let mut next = self.state[(i + M) % N] ^ (y >> 1);
            if y & 1 != 0 {
                next ^= 0x9908_b0df;
            }
            self.state[i] = next;
        }
        self.index = 0;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            self.regenerate();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }
}

fn fill_uniform(rng: &mut Mt19937, out: &mut [f32]) {
    for v in out {
        *v = (rng.next_u32() & ((1 << 24) - 1)) as f32 * (1.0 / (1u32 << 24) as f32);
    }
}

fn box_muller(data: &mut [f32]) {
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    for block in data.as_chunks_mut::<16>().0 {
        for j in 0..8 {
            let u1 = 1.0 - block[j];
            let u2 = block[j + 8];
            let radius = (-2.0f32 * u1.ln()).sqrt();
            let theta = two_pi * u2;
            block[j] = radius * theta.cos();
            // Optimized builds may merge `cos` and `sin` of the same argument into one
            // `sincos` call (`__sincosf_stret` on macOS), which can differ by 1 ulp and made
            // the mel features depend on the build profile. `black_box` keeps the calls apart.
            block[j + 8] = radius * std::hint::black_box(theta).sin();
        }
    }
}

/// Returns `len` normal random values for `torch.manual_seed(seed); torch.randn(len)`.
///
/// Only the low 32 bits of `seed` are used. Fails when `len < 16`.
pub fn torch_randn(seed: u64, len: usize) -> Result<Vec<f32>, RandnError> {
    if len < 16 {
        return Err(RandnError::TooShort(len));
    }
    let mut rng = Mt19937::new(seed as u32);
    let mut data = vec![0.0f32; len];
    fill_uniform(&mut rng, &mut data);
    box_muller(&mut data);
    if !len.is_multiple_of(16) {
        let mut tail = [0.0f32; 16];
        fill_uniform(&mut rng, &mut tail);
        box_muller(&mut tail);
        data[len - 16..].copy_from_slice(&tail);
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_reference_outputs() {
        let mut rng = Mt19937::new(5489);
        assert_eq!(rng.next_u32(), 3499211612);
        for _ in 1..9999 {
            rng.next_u32();
        }
        assert_eq!(rng.next_u32(), 4123659995);
    }

    #[test]
    fn rejects_short_lengths() {
        assert!(matches!(torch_randn(1, 15), Err(RandnError::TooShort(15))));
        assert!(torch_randn(1, 16).is_ok());
    }
}
