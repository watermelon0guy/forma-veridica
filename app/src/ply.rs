//! Чтение облаков `frame_*.ply` пайплайна реконструкции:
//! ASCII PLY с полями `x y z [red green blue] [confidence] [sigma_3d_mm] [track_id]`
//! и комментариями `comment sample N`, `comment pts_micros T`.
//!
//! Битый или пустой файл — это ошибка кадра, а не повод падать всей программе.

use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Debug, Default, Clone)]
pub struct Frame {
    pub sample_comment: Option<u64>,
    pub pts_micros_comment: Option<i64>,
    pub points: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 3]>,
    pub confidence: Vec<f32>,
    pub sigma_3d_mm: Vec<Option<f32>>,
    pub track_ids: Vec<Option<u64>>,
}

pub fn parse_ascii_ply(text: &str) -> Result<Frame, String> {
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("ply") {
        return Err("нет сигнатуры ply".into());
    }
    let mut vertex_count: Option<usize> = None;
    let mut properties: Vec<String> = Vec::new();
    let mut sample_comment: Option<u64> = None;
    let mut pts_micros_comment: Option<i64> = None;
    let mut in_vertex = false;
    let mut header_done = false;
    for line in lines.by_ref() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["format", "ascii", ..] => {}
            ["format", other, ..] => {
                return Err(format!("формат {other} не поддерживается, только ascii"));
            }
            ["comment", "sample", v] => {
                sample_comment = v.parse().ok();
            }
            ["comment", "pts_micros", v] => {
                pts_micros_comment = v.parse().ok();
            }
            ["element", "vertex", n] => {
                vertex_count = Some(n.parse().map_err(|_| format!("число вершин {n}"))?);
                in_vertex = true;
            }
            ["element", ..] => in_vertex = false,
            ["property", .., name] if in_vertex => properties.push((*name).to_string()),
            ["end_header"] => {
                header_done = true;
                break;
            }
            _ => {}
        }
    }
    if !header_done {
        return Err("нет end_header".into());
    }
    let count = vertex_count.ok_or("нет element vertex")?;
    let index = |name: &str| properties.iter().position(|p| p == name);
    let (Some(ix), Some(iy), Some(iz)) = (index("x"), index("y"), index("z")) else {
        return Err("у вершин нет x/y/z".into());
    };
    let rgb = match (index("red"), index("green"), index("blue")) {
        (Some(r), Some(g), Some(b)) => Some([r, g, b]),
        _ => None,
    };
    let ic = index("confidence");
    let isigma = index("sigma_3d_mm");
    let itrack = index("track_id");

    // Ограничиваем предварительное выделение памяти защитой от битых заголовков.
    let cap = count.min(2_000_000);
    let mut frame = Frame {
        sample_comment,
        pts_micros_comment,
        points: Vec::with_capacity(cap),
        colors: Vec::with_capacity(cap),
        confidence: Vec::with_capacity(cap),
        sigma_3d_mm: Vec::with_capacity(cap),
        track_ids: Vec::with_capacity(cap),
    };
    for (row, line) in lines.take(count).enumerate() {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < properties.len() {
            return Err(format!(
                "вершина {row}: {} значений вместо {}",
                tokens.len(),
                properties.len()
            ));
        }
        let parse_f32 = |idx: usize| -> Result<f32, String> {
            tokens[idx]
                .parse::<f32>()
                .map_err(|_| format!("вершина {row}: не число"))
        };
        let x = parse_f32(ix)?;
        let y = parse_f32(iy)?;
        let z = parse_f32(iz)?;
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(format!("вершина {row}: некорректная координата (NaN/inf)"));
        }
        frame.points.push([x, y, z]);
        frame.colors.push(match rgb {
            Some([r, g, b]) => [parse_f32(r)? as u8, parse_f32(g)? as u8, parse_f32(b)? as u8],
            None => [200, 200, 200],
        });
        let conf = match ic {
            Some(i) => parse_f32(i)?,
            None => 1.0,
        };
        if !conf.is_finite() {
            return Err(format!("вершина {row}: некорректная уверенность (NaN/inf)"));
        }
        frame.confidence.push(conf);
        frame.sigma_3d_mm.push(match isigma {
            Some(i) => {
                let s = parse_f32(i)?;
                (s.is_finite() && s >= 0.0).then_some(s)
            }
            None => None,
        });
        frame.track_ids.push(match itrack {
            Some(i) => tokens[i].parse::<u64>().ok(),
            None => None,
        });
    }
    if frame.points.len() != count {
        return Err(format!("вершин {} вместо {count}", frame.points.len()));
    }
    Ok(frame)
}

pub fn load_frame(path: &Path) -> Result<Frame, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    parse_ascii_ply(&text)
}

/// Номер кадра из имени `frame_0123.ply`.
pub fn frame_number(path: &Path) -> Option<u64> {
    path.file_stem()?.to_str()?.strip_prefix("frame_")?.parse().ok()
}

/// Кадры каталога по возрастанию номера: `frame_*.ply`, а если их нет — любые `*.ply`.
pub fn list_frames(dir: &Path) -> Result<Vec<(u64, PathBuf)>, String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let ply: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "ply"))
        .collect();
    let mut numbered: Vec<(u64, PathBuf)> = ply
        .iter()
        .filter_map(|p| frame_number(p).map(|n| (n, p.clone())))
        .collect();
    if numbered.is_empty() {
        let mut plain = ply;
        plain.sort();
        numbered = plain
            .into_iter()
            .enumerate()
            .map(|(i, p)| (i as u64, p))
            .collect();
    }
    numbered.sort_by_key(|(n, _)| *n);
    if numbered.is_empty() {
        return Err(format!("в {} нет PLY", dir.display()));
    }
    Ok(numbered)
}

/// `sample -> секунды` из `tracks.csv` рядом с облаками (время камеры 0).
pub fn load_sample_times(dir: &Path) -> HashMap<u64, f64> {
    let mut times = HashMap::new();
    let Ok(file) = std::fs::File::open(dir.join("tracks.csv")) else {
        return times;
    };
    let mut lines = BufReader::new(file).lines();
    let Some(Ok(header)) = lines.next() else {
        return times;
    };
    let columns: Vec<&str> = header.split(',').collect();
    let (Some(is), Some(ip)) = (
        columns.iter().position(|c| *c == "sample"),
        columns.iter().position(|c| *c == "pts_micros"),
    ) else {
        return times;
    };
    for line in lines.map_while(Result::ok) {
        let parts: Vec<&str> = line.split(',').collect();
        if let (Some(s), Some(p)) = (parts.get(is), parts.get(ip))
            && let (Ok(s), Ok(p)) = (s.parse::<u64>(), p.parse::<i64>())
            && p >= 0
        {
            times.entry(s).or_insert(p as f64 / 1e6);
        }
    }
    times
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER_RGB: &str = "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty float confidence\nend_header\n";

    #[test]
    fn reads_points_colors_and_confidence() {
        let text = format!("{HEADER_RGB}1 2 3 10 20 30 0.5\n-4 5.5 600 255 0 1 1\n");
        let f = parse_ascii_ply(&text).unwrap();
        assert_eq!(f.points, vec![[1.0, 2.0, 3.0], [-4.0, 5.5, 600.0]]);
        assert_eq!(f.colors, vec![[10, 20, 30], [255, 0, 1]]);
        assert_eq!(f.confidence, vec![0.5, 1.0]);
    }

    #[test]
    fn reads_cloud_without_color() {
        let text = "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty float confidence\nend_header\n7 8 9 0.25\n";
        let f = parse_ascii_ply(text).unwrap();
        assert_eq!(f.points, vec![[7.0, 8.0, 9.0]]);
        assert_eq!(f.colors, vec![[200, 200, 200]]);
        assert_eq!(f.confidence, vec![0.25]);
    }

    #[test]
    fn empty_cloud_is_a_valid_frame() {
        let text = "ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nproperty float confidence\nend_header\n";
        assert!(parse_ascii_ply(text).unwrap().points.is_empty());
    }

    #[test]
    fn broken_files_are_errors_not_panics() {
        assert!(parse_ascii_ply("").is_err());
        assert!(parse_ascii_ply("ply\nformat binary_little_endian 1.0\nend_header\n").is_err());
        assert!(parse_ascii_ply(&format!("{HEADER_RGB}1 2 3 10 20 30 0.5\n")).is_err());
        assert!(parse_ascii_ply(&format!("{HEADER_RGB}1 2 3\n4 5 6\n")).is_err());
        assert!(parse_ascii_ply("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n").is_err());
    }

    #[test]
    fn frame_numbers_sort_numerically() {
        assert_eq!(frame_number(Path::new("/a/frame_10000.ply")), Some(10000));
        assert_eq!(frame_number(Path::new("/a/frame_0042.ply")), Some(42));
        assert_eq!(frame_number(Path::new("/a/cloud.ply")), None);
    }

    #[test]
    fn reads_cloud_with_sigma_track_id_and_comments() {
        let text = "\
ply
format ascii 1.0
comment sample 7
comment pts_micros 1234567
element vertex 1
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property float confidence
property float sigma_3d_mm
property uint track_id
end_header
1.5 -2.5 145.0 10 20 30 0.9 0.024 42
";
        let frame = parse_ascii_ply(text).expect("PLY с sigma_3d_mm и track_id должен читаться");
        assert_eq!(frame.sample_comment, Some(7));
        assert_eq!(frame.pts_micros_comment, Some(1_234_567));
        assert_eq!(frame.points, vec![[1.5, -2.5, 145.0]]);
        assert_eq!(frame.colors, vec![[10, 20, 30]]);
        assert_eq!(frame.confidence, vec![0.9]);
        assert_eq!(frame.sigma_3d_mm, vec![Some(0.024)]);
        assert_eq!(frame.track_ids, vec![Some(42)]);
    }
}
