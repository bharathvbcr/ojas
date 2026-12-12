//! Directory-structured streaming image dataset (`root/<class>/<image>`).
//!
//! Only file paths and class indices are scanned at open time; pixel payloads
//! are decoded from disk on demand per sample. Built-in decoders are std-only
//! (`#![forbid(unsafe_code)]`, zero external decoder crates per decision E4 in
//! `docs/data-formats.md`) and support PPM (`P6`), PGM (`P5`), and uncompressed
//! BMP (8-bit, 24-bit, 32-bit). Callers can also supply a custom decoder hook.

use crate::dataset::{Dataset, IterableDataset, SamplePair};
use crate::error::DataError;
use crate::image::{Augment, Normalization, MAX_CHANNELS};
use crate::rng::{counter_stream, CounterRng};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Maximum decoded image payload accepted by the built-in decoders (64 MiB) to
/// guard against malformed headers.
const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;

/// Decoded `u8` image in CHW order (`[channels, height, width]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImage {
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    /// Pixel bytes in CHW layout (`channels * height * width` bytes).
    pub pixels_chw: Vec<u8>,
}

/// Optional custom image decoder callback.
pub type ImageDecoderFn = Arc<dyn Fn(&Path) -> Result<DecodedImage, DataError> + Send + Sync>;

/// Configuration for [`ImageFolderDataset`].
#[derive(Clone)]
pub struct ImageFolderConfig {
    /// Per-channel normalization applied when converting `u8` pixels to `f32`.
    /// When `None`, pixels are scaled to `[0.0, 1.0]` (`p / 255.0`).
    pub normalization: Option<Normalization>,
    /// Deterministic per-sample augmentation driven by the sample's [`CounterRng`].
    pub augment: Augment,
    /// Optional custom decoder replacing the built-in PPM/PGM/BMP decoder.
    pub custom_decoder: Option<ImageDecoderFn>,
}

impl std::fmt::Debug for ImageFolderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageFolderConfig")
            .field("normalization", &self.normalization)
            .field("augment", &self.augment)
            .field("has_custom_decoder", &self.custom_decoder.is_some())
            .finish()
    }
}

impl Default for ImageFolderConfig {
    fn default() -> Self {
        Self {
            normalization: None,
            augment: Augment::NONE,
            custom_decoder: None,
        }
    }
}

impl ImageFolderConfig {
    pub fn with_normalization(mut self, norm: Normalization) -> Self {
        self.normalization = Some(norm);
        self
    }

    pub fn with_augment(mut self, augment: Augment) -> Self {
        self.augment = augment;
        self
    }

    pub fn with_custom_decoder(mut self, decoder: ImageDecoderFn) -> Self {
        self.custom_decoder = Some(decoder);
        self
    }
}

/// Directory-structured streaming image dataset (`root/<class_name>/<file>`).
///
/// Class directories and files are sorted lexicographically for deterministic
/// class-to-index assignment across filesystems.
#[derive(Clone, Debug)]
pub struct ImageFolderDataset {
    classes: Arc<[String]>,
    entries: Arc<[(PathBuf, u32)]>,
    config: ImageFolderConfig,
}

impl ImageFolderDataset {
    /// Scan `root` for `<class_name>/<image_file>` entries without reading any
    /// image pixel data into memory.
    pub fn open(root: impl AsRef<Path>, config: ImageFolderConfig) -> Result<Self, DataError> {
        let root = root.as_ref();
        let read_dir = std::fs::read_dir(root)
            .map_err(|e| DataError::new(format!("image_folder {}: {e}", root.display())))?;

        let mut class_dirs: Vec<(String, PathBuf)> = Vec::new();
        for entry in read_dir {
            let entry = entry
                .map_err(|e| DataError::new(format!("image_folder {}: {e}", root.display())))?;
            let path = entry.path();
            if path.is_dir() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !name.starts_with('.') {
                    class_dirs.push((name, path));
                }
            }
        }
        class_dirs.sort_by(|a, b| a.0.cmp(&b.0));

        if class_dirs.is_empty() {
            return Err(DataError::new(format!(
                "image_folder {}: no class subdirectories found",
                root.display()
            )));
        }

        let mut classes = Vec::with_capacity(class_dirs.len());
        let mut entries = Vec::new();

        for (class_idx, (class_name, class_path)) in class_dirs.into_iter().enumerate() {
            let label = u32::try_from(class_idx)
                .map_err(|_| DataError::new("image_folder: class count exceeds u32::MAX"))?;
            classes.push(class_name);

            let mut files: Vec<PathBuf> = Vec::new();
            let sub = std::fs::read_dir(&class_path).map_err(|e| {
                DataError::new(format!("image_folder {}: {e}", class_path.display()))
            })?;
            for item in sub {
                let item = item.map_err(|e| {
                    DataError::new(format!("image_folder {}: {e}", class_path.display()))
                })?;
                let p = item.path();
                if p.is_file() {
                    let fname = item.file_name().to_string_lossy().into_owned();
                    if !fname.starts_with('.') {
                        files.push(p);
                    }
                }
            }
            files.sort();
            for f in files {
                entries.push((f, label));
            }
        }

        if entries.is_empty() {
            return Err(DataError::new(format!(
                "image_folder {}: no image files found under class subdirectories",
                root.display()
            )));
        }

        Ok(Self {
            classes: classes.into(),
            entries: entries.into(),
            config,
        })
    }

    /// Sorted class names; class `i` maps to label `i as u32`.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// Number of discovered classes.
    pub fn num_classes(&self) -> usize {
        self.classes.len()
    }

    /// Discovered `(path, label)` entries in deterministic order.
    pub fn entries(&self) -> &[(PathBuf, u32)] {
        &self.entries
    }

    fn decode_and_transform(
        &self,
        path: &Path,
        rng: &mut CounterRng,
    ) -> Result<(Vec<f32>, Vec<usize>), DataError> {
        let img = match &self.config.custom_decoder {
            Some(dec) => dec(path)?,
            None => decode_image_file(path)?,
        };
        if img.channels == 0 || img.height == 0 || img.width == 0 {
            return Err(DataError::new(format!(
                "image_folder {}: zero-sized image ({}x{}x{})",
                path.display(),
                img.channels,
                img.height,
                img.width
            )));
        }
        let expected = img
            .channels
            .checked_mul(img.height)
            .and_then(|v| v.checked_mul(img.width))
            .ok_or_else(|| {
                DataError::new(format!(
                    "image_folder {}: image dimensions overflow",
                    path.display()
                ))
            })?;
        if img.pixels_chw.len() != expected {
            return Err(DataError::new(format!(
                "image_folder {}: decoded {} bytes, expected {expected}",
                path.display(),
                img.pixels_chw.len()
            )));
        }

        // Build per-channel LUT.
        let mut lut = vec![[0.0f32; 256]; img.channels];
        if let Some(norm) = self.config.normalization {
            if img.channels != norm.channels() || img.channels > MAX_CHANNELS {
                return Err(DataError::new(format!(
                    "image_folder {}: normalization expects {} channels, image has {}",
                    path.display(),
                    norm.channels(),
                    img.channels
                )));
            }
            for (c, table) in lut.iter_mut().enumerate() {
                let (mean, std) = (norm.mean[c], norm.std[c]);
                for (p, v) in table.iter_mut().enumerate() {
                    *v = (p as f32 / 255.0 - mean) / std;
                }
            }
        } else {
            for table in &mut lut {
                for (p, v) in table.iter_mut().enumerate() {
                    *v = p as f32 / 255.0;
                }
            }
        }

        let (c_count, h, w) = (img.channels, img.height, img.width);
        let mut out = vec![0.0f32; expected];

        if self.config.augment.is_off() {
            for (c, table) in lut.iter().enumerate() {
                let plane = c * h * w..(c + 1) * h * w;
                for (o, &p) in out[plane.clone()].iter_mut().zip(&img.pixels_chw[plane]) {
                    *o = table[usize::from(p)];
                }
            }
        } else {
            let pad = self.config.augment.crop_pad as u64;
            let span = pad.saturating_mul(2).saturating_add(1);
            let r0 = rng.next_u64();
            let r1 = rng.next_u64();
            let r2 = rng.next_u64();
            let dy = if pad == 0 {
                0
            } else {
                ((u128::from(r0) * u128::from(span)) >> 64) as usize
            };
            let dx = if pad == 0 {
                0
            } else {
                ((u128::from(r1) * u128::from(span)) >> 64) as usize
            };
            let flip = self.config.augment.flip && (r2 & 1) == 1;
            let pad_i = self.config.augment.crop_pad as isize;

            for (c, table) in lut.iter().enumerate() {
                let zero = table[0];
                let plane = c * h * w;
                for y in 0..h {
                    let sy = y as isize + dy as isize - pad_i;
                    let row = &mut out[plane + y * w..plane + (y + 1) * w];
                    if sy < 0 || sy >= h as isize {
                        row.fill(zero);
                        continue;
                    }
                    let srow =
                        &img.pixels_chw[plane + sy as usize * w..plane + (sy as usize + 1) * w];
                    for (x, o) in row.iter_mut().enumerate() {
                        let fx = if flip { w - 1 - x } else { x };
                        let sx = fx as isize + dx as isize - pad_i;
                        *o = if sx < 0 || sx >= w as isize {
                            zero
                        } else {
                            table[usize::from(srow[sx as usize])]
                        };
                    }
                }
            }
        }

        Ok((out, vec![c_count, h, w]))
    }
}

impl Dataset for ImageFolderDataset {
    type Item = SamplePair;

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn get(&self, index: usize, rng: &mut CounterRng) -> Result<Self::Item, DataError> {
        let (path, label) = self.entries.get(index).ok_or_else(|| {
            DataError::new(format!(
                "image_folder: index {index} out of bounds for len {}",
                self.entries.len()
            ))
        })?;
        let (x, x_shape) = self.decode_and_transform(path, rng)?;
        Ok(SamplePair::classification(x, x_shape, *label))
    }
}

impl IterableDataset for ImageFolderDataset {
    type Item = SamplePair;

    fn iter_epoch(
        &self,
        epoch: u64,
        start_index: u64,
        seed: u64,
    ) -> Result<Box<dyn Iterator<Item = Result<Self::Item, DataError>> + Send>, DataError> {
        let ds = self.clone();
        let len = ds.entries.len();
        let start = usize::try_from(start_index).unwrap_or(len);
        Ok(Box::new((start..len).map(move |idx| {
            let mut rng = counter_stream(seed, epoch, idx as u64);
            ds.get(idx, &mut rng)
        })))
    }
}

/// Decode a PPM (`P6`), PGM (`P5`), or uncompressed BMP image file into CHW `u8`.
pub fn decode_image_file(path: &Path) -> Result<DecodedImage, DataError> {
    let mut file =
        File::open(path).map_err(|e| DataError::new(format!("image {}: {e}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|e| DataError::new(format!("image {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(DataError::new(format!(
            "image {}: not a regular file",
            path.display()
        )));
    }
    if meta.len() > MAX_IMAGE_BYTES as u64 + 4096 {
        return Err(DataError::new(format!(
            "image {}: file size {} exceeds limit",
            path.display(),
            meta.len()
        )));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(meta.len() as usize)
        .map_err(|_| DataError::new(format!("image {}: allocation refused", path.display())))?;
    file.read_to_end(&mut bytes)
        .map_err(|e| DataError::new(format!("image {}: read: {e}", path.display())))?;

    if bytes.len() >= 2 && &bytes[0..2] == b"BM" {
        decode_bmp(&bytes, path)
    } else if bytes.len() >= 2 && (bytes[0] == b'P' && (bytes[1] == b'5' || bytes[1] == b'6')) {
        decode_pnm(&bytes, path)
    } else {
        Err(DataError::new(format!(
            "image {}: unsupported image format (supported built-in formats: PPM P6, PGM P5, uncompressed BMP)",
            path.display()
        )))
    }
}

/// Decode binary Netpbm: PGM (`P5`, 1 channel) or PPM (`P6`, 3 channels).
fn decode_pnm(bytes: &[u8], path: &Path) -> Result<DecodedImage, DataError> {
    let channels = match bytes[1] {
        b'5' => 1usize,
        b'6' => 3usize,
        _ => unreachable!(),
    };
    let mut pos = 2usize;
    let next_token = |pos: &mut usize| -> Result<usize, DataError> {
        // Skip whitespace and `# ...` comments.
        while *pos < bytes.len() {
            let b = bytes[*pos];
            if b.is_ascii_whitespace() {
                *pos += 1;
            } else if b == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
            } else {
                break;
            }
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
            *pos += 1;
        }
        if start == *pos {
            return Err(DataError::new(format!(
                "image {}: truncated PNM header",
                path.display()
            )));
        }
        let s = std::str::from_utf8(&bytes[start..*pos]).map_err(|_| {
            DataError::new(format!(
                "image {}: non-UTF-8 token in PNM header",
                path.display()
            ))
        })?;
        s.parse::<usize>().map_err(|_| {
            DataError::new(format!(
                "image {}: invalid integer {s:?} in PNM header",
                path.display()
            ))
        })
    };

    let width = next_token(&mut pos)?;
    let height = next_token(&mut pos)?;
    let maxval = next_token(&mut pos)?;
    if maxval != 255 {
        return Err(DataError::new(format!(
            "image {}: PNM maxval {maxval} unsupported (expected 255)",
            path.display()
        )));
    }
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err(DataError::new(format!(
            "image {}: expected single whitespace byte after PNM maxval",
            path.display()
        )));
    }
    pos += 1;

    if width == 0 || height == 0 {
        return Err(DataError::new(format!(
            "image {}: zero-sized PNM ({width}x{height})",
            path.display()
        )));
    }
    let plane = width
        .checked_mul(height)
        .ok_or_else(|| DataError::new(format!("image {}: dimensions overflow", path.display())))?;
    let expected = plane.checked_mul(channels).ok_or_else(|| {
        DataError::new(format!("image {}: payload size overflows", path.display()))
    })?;
    if expected > MAX_IMAGE_BYTES {
        return Err(DataError::new(format!(
            "image {}: decoded size {expected} exceeds cap {MAX_IMAGE_BYTES}",
            path.display()
        )));
    }
    let payload = &bytes[pos..];
    if payload.len() != expected {
        return Err(DataError::new(format!(
            "image {}: PNM payload has {} bytes, expected {expected}",
            path.display(),
            payload.len()
        )));
    }

    let pixels_chw = if channels == 1 {
        payload.to_vec()
    } else {
        // Interleaved HWC RGB -> CHW RGB.
        let mut chw = vec![0u8; expected];
        for i in 0..plane {
            chw[i] = payload[i * 3];
            chw[plane + i] = payload[i * 3 + 1];
            chw[2 * plane + i] = payload[i * 3 + 2];
        }
        chw
    };

    Ok(DecodedImage {
        channels,
        height,
        width,
        pixels_chw,
    })
}

/// Decode an uncompressed (`BI_RGB`) 8-bit, 24-bit, or 32-bit BMP into CHW `u8`.
fn decode_bmp(bytes: &[u8], path: &Path) -> Result<DecodedImage, DataError> {
    if bytes.len() < 54 {
        return Err(DataError::new(format!(
            "image {}: truncated BMP header ({} bytes)",
            path.display(),
            bytes.len()
        )));
    }
    let le32 =
        |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let le16 = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let pixel_offset = le32(10) as usize;
    let dib_size = le32(14);
    if dib_size < 40 {
        return Err(DataError::new(format!(
            "image {}: unsupported BMP DIB header size {dib_size}",
            path.display()
        )));
    }
    let width_i = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let height_i = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let planes = le16(26);
    let bpp = le16(28);
    let compression = le32(30);

    if planes != 1 || compression != 0 {
        return Err(DataError::new(format!(
            "image {}: unsupported BMP (planes={planes}, compression={compression})",
            path.display()
        )));
    }
    if width_i <= 0 || height_i == 0 || height_i == i32::MIN {
        return Err(DataError::new(format!(
            "image {}: invalid BMP dimensions {width_i}x{height_i}",
            path.display()
        )));
    }
    let width = width_i as usize;
    let top_down = height_i < 0;
    let height = height_i.unsigned_abs() as usize;
    let (channels, bytes_per_pixel) = match bpp {
        8 => (1usize, 1usize),
        24 => (3usize, 3usize),
        32 => (3usize, 4usize),
        other => {
            return Err(DataError::new(format!(
                "image {}: unsupported BMP bit depth {other} (expected 8, 24, or 32)",
                path.display()
            )));
        }
    };

    let raw_row_bytes = width
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| DataError::new(format!("image {}: BMP row overflows", path.display())))?;
    let padded_row_bytes = raw_row_bytes
        .checked_add(3)
        .map(|v| v & !3)
        .ok_or_else(|| DataError::new(format!("image {}: BMP stride overflows", path.display())))?;
    let needed_src = padded_row_bytes
        .checked_mul(height)
        .and_then(|v| v.checked_add(pixel_offset))
        .ok_or_else(|| {
            DataError::new(format!("image {}: BMP payload overflows", path.display()))
        })?;
    if needed_src > bytes.len() {
        return Err(DataError::new(format!(
            "image {}: truncated BMP pixel data (need {needed_src} bytes, have {})",
            path.display(),
            bytes.len()
        )));
    }

    let plane = width
        .checked_mul(height)
        .ok_or_else(|| DataError::new(format!("image {}: dimensions overflow", path.display())))?;
    let out_bytes = plane.checked_mul(channels).ok_or_else(|| {
        DataError::new(format!("image {}: output size overflows", path.display()))
    })?;
    if out_bytes > MAX_IMAGE_BYTES {
        return Err(DataError::new(format!(
            "image {}: decoded size {out_bytes} exceeds cap {MAX_IMAGE_BYTES}",
            path.display()
        )));
    }

    let mut chw = vec![0u8; out_bytes];
    for row in 0..height {
        let src_row = if top_down { row } else { height - 1 - row };
        let src = &bytes[pixel_offset + src_row * padded_row_bytes..];
        let dst_row_off = row * width;
        if channels == 1 {
            chw[dst_row_off..dst_row_off + width].copy_from_slice(&src[..width]);
        } else {
            for x in 0..width {
                let b = src[x * bytes_per_pixel];
                let g = src[x * bytes_per_pixel + 1];
                let r = src[x * bytes_per_pixel + 2];
                chw[dst_row_off + x] = r;
                chw[plane + dst_row_off + x] = g;
                chw[2 * plane + dst_row_off + x] = b;
            }
        }
    }

    Ok(DecodedImage {
        channels,
        height,
        width,
        pixels_chw: chw,
    })
}

/// Write an RGB (`C = 3`, CHW layout) or grayscale (`C = 1`) image as binary
/// PPM (`P6`) or PGM (`P5`). Useful for tests and dataset generation.
pub fn write_pnm_chw(
    path: &Path,
    channels: usize,
    height: usize,
    width: usize,
    pixels_chw: &[u8],
) -> Result<(), DataError> {
    use std::io::Write;
    if channels != 1 && channels != 3 {
        return Err(DataError::new(format!(
            "write_pnm_chw: expected 1 or 3 channels, got {channels}"
        )));
    }
    let plane = height
        .checked_mul(width)
        .ok_or_else(|| DataError::new("write_pnm_chw: dimensions overflow"))?;
    let expected = plane
        .checked_mul(channels)
        .ok_or_else(|| DataError::new("write_pnm_chw: size overflows"))?;
    if pixels_chw.len() != expected {
        return Err(DataError::new(format!(
            "write_pnm_chw: expected {expected} bytes, got {}",
            pixels_chw.len()
        )));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| DataError::new(format!("mkdir {}: {e}", parent.display())))?;
    }
    let mut f = File::create(path)
        .map_err(|e| DataError::new(format!("create {}: {e}", path.display())))?;
    let magic = if channels == 1 { "P5" } else { "P6" };
    write!(f, "{magic}\n{width} {height}\n255\n")
        .map_err(|e| DataError::new(format!("write {}: {e}", path.display())))?;
    if channels == 1 {
        f.write_all(pixels_chw)
            .map_err(|e| DataError::new(format!("write {}: {e}", path.display())))?;
    } else {
        let mut hwc = Vec::with_capacity(expected);
        for i in 0..plane {
            hwc.push(pixels_chw[i]);
            hwc.push(pixels_chw[plane + i]);
            hwc.push(pixels_chw[2 * plane + i]);
        }
        f.write_all(&hwc)
            .map_err(|e| DataError::new(format!("write {}: {e}", path.display())))?;
    }
    Ok(())
}
