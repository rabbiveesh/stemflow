//! Between the device's rate and the pipeline's 44.1 kHz (macOS and Windows; PulseAudio
//! does its own).

use anyhow::{anyhow, Result};
use audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};

/// Synchronous resampling of interleaved stereo, any chunk size in.
pub struct Rs {
    r: Fft<f32>,
    pending: Vec<f32>,
    out: Vec<f32>,
}

impl Rs {
    pub fn new(from: u32, to: u32) -> Result<Option<Self>> {
        if from == to {
            return Ok(None);
        }
        let chunk = from as usize / 50;
        let r = Fft::<f32>::new(from as usize, to as usize, chunk, 1, 2, FixedSync::Input)
            .map_err(|e| anyhow!("resampler {from} -> {to} Hz: {e:?}"))?;
        Ok(Some(Rs {
            r,
            pending: Vec::new(),
            out: Vec::new(),
        }))
    }

    pub fn push(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        self.pending.extend_from_slice(x);
        let mut res = Vec::new();
        loop {
            let need = self.r.input_frames_next();
            if self.pending.len() < 2 * need {
                return Ok(res);
            }
            let n_out = self.r.output_frames_next();
            self.out.resize(2 * n_out, 0.0);
            let inb = InterleavedSlice::new(&self.pending[..2 * need], 2, need)
                .map_err(|e| anyhow!("{e:?}"))?;
            let mut outb =
                InterleavedSlice::new_mut(&mut self.out, 2, n_out).map_err(|e| anyhow!("{e:?}"))?;
            let (used, wrote) = self
                .r
                .process_into_buffer(&inb, &mut outb, None)
                .map_err(|e| anyhow!("resampling: {e:?}"))?;
            self.pending.drain(..2 * used);
            res.extend_from_slice(&self.out[..2 * wrote]);
        }
    }
}
