pub use rusty_opus::Application;
use rusty_opus::{OpusDecoder as RawDecoder, OpusEncoder as RawEncoder};

/// Maximum RFC 6716 Opus frame duration at 48 kHz (120 ms = 5,760 samples/channel).
/// Pre-allocating this once in `new()` guarantees zero heap allocations on audio threads.
pub const OPUS_MAX_FRAME_SAMPLES: usize = 5_760;
pub const DEFAULT_VOIP_BITRATE_BPS: i32 = 64_000;

/// Pure-Rust Opus encoder (zero C FFI, zero external libopus dependency, zero hot-path allocations).
pub struct OpusEncoder {
    inner: RawEncoder,
    channels: usize,
    pcm_f32: Vec<f32>,
}

impl OpusEncoder {
    pub fn new(
        sample_rate: i32,
        channels: usize,
        application: Application,
        bitrate_bps: i32,
    ) -> Result<Self, String> {
        if channels == 0 || channels > 2 {
            return Err(format!("Unsupported channel count: {channels} (expected 1 or 2)"));
        }
        let mut inner = RawEncoder::new(sample_rate, channels, application)
            .map_err(|e| format!("OpusEncoder init failed: {e:?}"))?;
        inner.bitrate_bps = bitrate_bps;
        Ok(Self {
            inner,
            channels,
            pcm_f32: vec![0.0f32; OPUS_MAX_FRAME_SAMPLES * channels],
        })
    }

    pub fn encode(&mut self, pcm_i16: &[i16], frame_size: usize, out: &mut [u8]) -> Result<usize, String> {
        let expected = frame_size
            .checked_mul(self.channels)
            .ok_or_else(|| "Opus frame size overflow".to_string())?;
        if expected > self.pcm_f32.len() {
            return Err(format!(
                "Frame size {frame_size} exceeds preallocated limit ({OPUS_MAX_FRAME_SAMPLES})"
            ));
        }
        if pcm_i16.len() != expected {
            return Err(format!(
                "Expected exactly {expected} PCM samples ({frame_size} x {}), got {}",
                self.channels,
                pcm_i16.len()
            ));
        }

        const INV_I16_SCALE: f32 = 1.0 / 32768.0;
        let f32_slice = &mut self.pcm_f32[..expected];
        for (dst, &src) in f32_slice.iter_mut().zip(pcm_i16.iter()) {
            *dst = f32::from(src) * INV_I16_SCALE;
        }
        self.inner
            .encode(f32_slice, frame_size, out)
            .map_err(|e| format!("Opus encode failed: {e:?}"))
    }
}

/// Pure-Rust Opus decoder (zero C FFI, zero external libopus dependency, zero hot-path allocations).
pub struct OpusDecoder {
    inner: RawDecoder,
    channels: usize,
    pcm_f32: Vec<f32>,
}

impl OpusDecoder {
    pub fn new(sample_rate: i32, channels: usize) -> Result<Self, String> {
        if channels == 0 || channels > 2 {
            return Err(format!("Unsupported channel count: {channels} (expected 1 or 2)"));
        }
        let inner = RawDecoder::new(sample_rate, channels)
            .map_err(|e| format!("OpusDecoder init failed: {e:?}"))?;
        Ok(Self {
            inner,
            channels,
            pcm_f32: vec![0.0f32; OPUS_MAX_FRAME_SAMPLES * channels],
        })
    }

    pub fn decode(&mut self, packet: &[u8], out_pcm: &mut [i16], frame_size: usize) -> Result<usize, String> {
        let expected = frame_size
            .checked_mul(self.channels)
            .ok_or_else(|| "Opus frame size overflow".to_string())?;
        if expected > self.pcm_f32.len() {
            return Err(format!(
                "Frame size {frame_size} exceeds preallocated limit ({OPUS_MAX_FRAME_SAMPLES})"
            ));
        }
        if out_pcm.len() < expected {
            return Err(format!(
                "Output PCM buffer too small: need at least {expected} samples, got {}",
                out_pcm.len()
            ));
        }

        let f32_slice = &mut self.pcm_f32[..expected];
        let samples = self
            .inner
            .decode(packet, frame_size, f32_slice)
            .map_err(|e| format!("Opus decode failed: {e:?}"))?;
        let total = (samples * self.channels).min(out_pcm.len());
        for (dst, &src) in out_pcm[..total].iter_mut().zip(f32_slice[..total].iter()) {
            *dst = (src * 32768.0).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        }
        Ok(samples)
    }
}
