//! CPU encoder output is supplied by the local streaming client, in prompt order.
use super::{DIM, invalid};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read},
    path::PathBuf,
};

const IMAGE: u32 = 129264;

pub(super) type Rows = BTreeMap<usize, Vec<f32>>;

// IMAGE is the same placeholder for every patch. A causal checkpoint may
// include only rows with identical positions and bitwise identical inputs.
pub(super) fn reusable_until(previous: &Rows, next: &Rows) -> usize {
    let mut old = previous.iter();
    let mut new = next.iter();
    loop {
        match (old.next(), new.next()) {
            (Some((&i, a)), Some((&j, b))) => {
                if i != j
                    || !a
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(b.iter().map(|v| v.to_bits()))
                {
                    return i.min(j);
                }
            }
            (Some((&i, _)), None) | (None, Some((&i, _))) => return i,
            (None, None) => return usize::MAX,
        }
    }
}

pub(super) fn load(prompt: &[u32], files: &[PathBuf]) -> io::Result<Rows> {
    let mut positions = prompt
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == IMAGE).then_some(i));
    let mut rows = BTreeMap::new();
    for file in files {
        let mut input = io::BufReader::new(File::open(file)?);
        read_record(&mut input, &mut positions, &mut rows)?;
    }
    if positions.next().is_some() {
        return Err(invalid("missing image embeddings"));
    }
    Ok(rows)
}

fn read_record(
    input: &mut impl Read,
    positions: &mut impl Iterator<Item = usize>,
    rows: &mut BTreeMap<usize, Vec<f32>>,
) -> io::Result<()> {
    let mut header = [0u8; 20];
    input.read_exact(&mut header)?;
    let count = u32::from_le_bytes(header[4..8].try_into().unwrap());
    if &header[..4] != b"SVE1"
        || count == 0
        || u32::from_le_bytes(header[16..].try_into().unwrap()) != DIM as u32
    {
        return Err(invalid("unexpected image embedding geometry"));
    }
    let mut bytes = [0u8; DIM * 4];
    for _ in 0..count {
        let position = positions
            .next()
            .ok_or_else(|| invalid("too many image embeddings"))?;
        input.read_exact(&mut bytes)?;
        let row = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        if row.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid image embedding"));
        }
        rows.insert(position, row);
    }
    if input.read(&mut [0])? != 0 {
        return Err(invalid("trailing image data"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_prefix_requires_exact_rows_and_positions() {
        let a = Rows::from([(9, vec![1.]), (258, vec![0.])]);
        let b = Rows::from([(9, vec![1.]), (258, vec![-0.])]);
        let swapped = Rows::from([(9, vec![0.]), (258, vec![1.])]);
        let moved = Rows::from([(9, vec![1.]), (260, vec![0.])]);
        assert_eq!(reusable_until(&a, &a), usize::MAX);
        assert_eq!(reusable_until(&a, &b), 258);
        assert_eq!(reusable_until(&a, &swapped), 9);
        assert_eq!(reusable_until(&a, &moved), 258);
        assert_eq!(reusable_until(&a, &Rows::new()), 9);
        assert_eq!(reusable_until(&Rows::new(), &a), 9);
    }

    #[test]
    fn validates_image_rows_and_maps_by_position() {
        let mut bytes = vec![0u8; 20 + DIM * 4];
        bytes[..4].copy_from_slice(b"SVE1");
        bytes[4] = 1;
        bytes[16..20].copy_from_slice(&(DIM as u32).to_le_bytes());
        bytes[20..24].copy_from_slice(&3.25f32.to_le_bytes());
        let mut rows = BTreeMap::new();
        read_record(&mut bytes.as_slice(), &mut [9].into_iter(), &mut rows).unwrap();
        assert_eq!(rows[&9][0], 3.25);
        assert!(read_record(&mut bytes.as_slice(), &mut std::iter::empty(), &mut rows).is_err());
        assert!(read_record(&mut &bytes[..30], &mut [1].into_iter(), &mut rows).is_err());
        assert!(load(&[IMAGE], &[]).is_err());
    }
}
