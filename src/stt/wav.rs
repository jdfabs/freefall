//! Private temporary WAV files for the speech-to-text command.

use anyhow::{Context, Result};
use std::io::{BufWriter, Write};
use tempfile::NamedTempFile;

use super::vad::SAMPLE_RATE;

/// Write 16 kHz mono PCM16 into a new temp file (mode 0600, deleted on drop).
pub fn write_temp(samples: &[f32]) -> Result<NamedTempFile> {
    let file = tempfile::Builder::new()
        .prefix("freefall-stt-")
        .suffix(".wav")
        .tempfile()
        .context("creating temporary WAV file")?;
    let mut out = BufWriter::new(file.reopen().context("opening temporary WAV file")?);
    write_wav(&mut out, samples)?;
    out.flush()?;
    Ok(file)
}

pub fn write_wav<W: Write + std::io::Seek>(out: W, samples: &[f32]) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(out, spec)?;
    for s in samples {
        writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn header_is_16k_mono_pcm16() {
        let mut buf = Cursor::new(Vec::new());
        write_wav(&mut buf, &[0.0, 0.5, -0.5, 1.5]).unwrap();
        let bytes = buf.into_inner();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let reader = hound::WavReader::new(Cursor::new(bytes)).unwrap();
        let spec = reader.spec();
        assert_eq!(
            (spec.channels, spec.sample_rate, spec.bits_per_sample),
            (1, 16_000, 16)
        );
        let data: Vec<i16> = reader.into_samples().map(|s| s.unwrap()).collect();
        assert_eq!(data, vec![0, 16384, -16384, 32767]);
    }

    #[cfg(unix)]
    #[test]
    fn temp_file_is_private_and_removed() {
        use std::os::unix::fs::PermissionsExt;
        let file = write_temp(&[0.1; 160]).unwrap();
        let path = file.path().to_owned();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        assert_eq!(hound::WavReader::open(&path).unwrap().len(), 160);
        drop(file);
        assert!(!path.exists());
    }
}
