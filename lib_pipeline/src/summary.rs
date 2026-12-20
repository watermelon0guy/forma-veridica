//! YAML-сводка метрик прогона реконструкции (§0 WORKPLAN.md).
//!
//! Записывается рядом с облаками и `tracks.csv`, чтобы все три метрики успеха
//! (длина жизни треков, плотность PLY и точность шага) оставались в артефакте,
//! а не только в логах.

use std::path::Path;

use lib_cv::dic::IcgnLosses;
use lib_cv::tracking::TrackLosses;
use serde::{Deserialize, Serialize};

/// Распределение конечных значений.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Quantiles {
    pub count: usize,
    pub min: f64,
    #[serde(default)]
    pub p05: f64,
    pub median: f64,
    pub p90: f64,
    pub p95: f64,
    pub max: f64,
    pub mean: f64,
}

impl Quantiles {
    /// Посчитать статистику по конечным значениям; пустой вход даёт `None`.
    pub fn from_f64(values: &[f64]) -> Option<Self> {
        let mut sorted: Vec<f64> = values
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        if sorted.is_empty() {
            return None;
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let sum: f64 = sorted.iter().sum();
        Some(Self {
            count: n,
            min: sorted[0],
            p05: percentile_sorted(&sorted, 5.0),
            median: percentile_sorted(&sorted, 50.0),
            p90: percentile_sorted(&sorted, 90.0),
            p95: percentile_sorted(&sorted, 95.0),
            max: sorted[n - 1],
            mean: sum / n as f64,
        })
    }

    /// То же для `f32`-накопителей прогона (сортирует без копирования в `Vec<f64>`).
    pub fn from_f32(values: &[f32]) -> Option<Self> {
        let mut sorted: Vec<f32> = values
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        if sorted.is_empty() {
            return None;
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        let sum: f64 = sorted.iter().map(|&v| v as f64).sum();
        Some(Self {
            count: n,
            min: sorted[0] as f64,
            p05: percentile_sorted_f32(&sorted, 5.0),
            median: percentile_sorted_f32(&sorted, 50.0),
            p90: percentile_sorted_f32(&sorted, 90.0),
            p95: percentile_sorted_f32(&sorted, 95.0),
            max: sorted[n - 1] as f64,
            mean: sum / n as f64,
        })
    }
}

/// Линейная интерполяция по позиции `(p / 100) * (n - 1)`.
fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let pos = (p / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        return sorted[lo];
    }
    let frac = pos - lo as f64;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn percentile_sorted_f32(sorted: &[f32], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let pos = (p / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        return sorted[lo] as f64;
    }
    let frac = pos - lo as f64;
    let a = sorted[lo] as f64;
    let b = sorted[hi] as f64;
    a + frac * (b - a)
}

/// Провалы измерений по одной камере.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraLossSummary {
    pub camera: usize,
    pub measurements: usize,
    pub failed: usize,
}

/// Причины потерь треков за весь прогон.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LossSummary {
    pub measurements: usize,
    pub forward_lost: usize,
    pub backward_lost: usize,
    pub fb_over: usize,
    pub error_over: usize,
    pub partial_cameras: usize,
    /// Только камеры, по которым были измерения.
    pub by_camera: Vec<CameraLossSummary>,
    pub fb_hist: [usize; 7],
    pub error_hist: [usize; 7],
}

impl LossSummary {
    pub fn from_track_losses(losses: &TrackLosses, num_cameras: usize) -> Self {
        let by_camera = losses
            .by_camera
            .iter()
            .enumerate()
            .take(num_cameras)
            .filter_map(|(camera, &(measurements, failed))| {
                (measurements > 0).then_some(CameraLossSummary {
                    camera,
                    measurements,
                    failed,
                })
            })
            .collect();
        Self {
            measurements: losses.measurements,
            forward_lost: losses.forward_lost,
            backward_lost: losses.backward_lost,
            fb_over: losses.fb_over,
            error_over: losses.error_over,
            partial_cameras: losses.partial_cameras,
            by_camera,
            fb_hist: losses.fb_hist,
            error_hist: losses.error_hist,
        }
    }
}

/// Пер-шаговые счётчики без гистограмм и покамерной разбивки: сводка на
/// 10 000+ сэмплов должна оставаться компактной и ниже лимита `serde_yml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepLosses {
    pub measurements: usize,
    pub forward_lost: usize,
    pub backward_lost: usize,
    pub fb_over: usize,
    pub error_over: usize,
    pub partial_cameras: usize,
}

impl StepLosses {
    pub fn from_track_losses(losses: &TrackLosses) -> Self {
        Self {
            measurements: losses.measurements,
            forward_lost: losses.forward_lost,
            backward_lost: losses.backward_lost,
            fb_over: losses.fb_over,
            error_over: losses.error_over,
            partial_cameras: losses.partial_cameras,
        }
    }
}

/// Причины потерь треков IC-GN за весь прогон.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IcgnLossSummary {
    pub measurements: usize,
    pub no_subset: usize,
    pub out_of_bounds: usize,
    pub flat: usize,
    pub no_convergence: usize,
    pub low_correlation: usize,
    pub ambiguous_peak: usize,
    pub partial_cameras: usize,
    pub reference_updates: usize,
    /// Только камеры, по которым были измерения.
    pub by_camera: Vec<CameraLossSummary>,
}

impl IcgnLossSummary {
    pub fn from_losses(losses: &IcgnLosses, num_cameras: usize) -> Self {
        let by_camera = losses
            .by_camera
            .iter()
            .enumerate()
            .take(num_cameras)
            .filter_map(|(camera, &(measurements, failed))| {
                (measurements > 0).then_some(CameraLossSummary {
                    camera,
                    measurements,
                    failed,
                })
            })
            .collect();
        Self {
            measurements: losses.measurements,
            no_subset: losses.no_subset,
            out_of_bounds: losses.out_of_bounds,
            flat: losses.flat,
            no_convergence: losses.no_convergence,
            low_correlation: losses.low_correlation,
            ambiguous_peak: losses.ambiguous_peak,
            partial_cameras: losses.partial_cameras,
            reference_updates: losses.reference_updates,
            by_camera,
        }
    }
}

/// Пер-шаговые счётчики IC-GN без покамерной разбивки: сводка на 10 000+
/// сэмплов должна оставаться компактной и ниже лимита `serde_yml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IcgnStepLosses {
    pub measurements: usize,
    pub no_subset: usize,
    pub out_of_bounds: usize,
    pub flat: usize,
    pub no_convergence: usize,
    pub low_correlation: usize,
    pub ambiguous_peak: usize,
    pub partial_cameras: usize,
    pub reference_updates: usize,
}

impl IcgnStepLosses {
    pub fn from_losses(losses: &IcgnLosses) -> Self {
        Self {
            measurements: losses.measurements,
            no_subset: losses.no_subset,
            out_of_bounds: losses.out_of_bounds,
            flat: losses.flat,
            no_convergence: losses.no_convergence,
            low_correlation: losses.low_correlation,
            ambiguous_peak: losses.ambiguous_peak,
            partial_cameras: losses.partial_cameras,
            reference_updates: losses.reference_updates,
        }
    }
}

/// Метрики одного обработанного сэмпла.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerSampleSummary {
    pub sample: u64,
    pub pts_micros: Option<i64>,
    pub live_tracks: usize,
    /// Сколько живых 2D-треков закрыл 3D-гейт на этом сэмпле (12.6).
    #[serde(default)]
    pub rejected_3d_gate: usize,
    pub ply_points: usize,
    pub ply_to_live_ratio: f64,
    pub raw_epipolar_median_px: Option<f64>,
    pub raw_epipolar_p95_px: Option<f64>,
    pub step_dx_median_mm: Option<f64>,
    pub step_dx_p90_mm: Option<f64>,
    /// `None` на сэмпле 0 и в прогонах IC-GN: LK там не запускался.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub losses: Option<StepLosses>,
    /// `None` на сэмпле 0 и в прогонах LK: IC-GN там не запускался.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icgn_losses: Option<IcgnStepLosses>,
}

/// Сводка прогона реконструкции (`summary.yaml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconstructionSummary {
    pub schema_version: u32,
    /// Использованный трекер: `lk` или `icgn`.
    #[serde(default)]
    pub tracker: String,
    pub samples_processed: u64,
    pub samples_skipped_gap: u64,
    pub empty_clouds: u64,
    pub duration_sec: Option<f64>,
    /// Отброшенный хвост каждой камеры после окончания самой короткой (7.8), с.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped_tail_seconds: Vec<f64>,
    pub initial_seeds: usize,
    pub final_live_tracks: usize,
    /// Сколько треков закрыл 3D-гейт за весь прогон (12.6).
    #[serde(default)]
    pub total_rejected_3d_gate: usize,
    /// Сколько сидов/треков отсечено областью интереса ROI (14.1).
    #[serde(default)]
    pub total_rejected_roi: usize,
    /// Длина жизни стартового трека в сэмплах.
    pub track_length_samples: Option<Quantiles>,
    /// Длина жизни стартового трека в секундах.
    pub track_length_sec: Option<Quantiles>,
    /// Число 3D-вершин PLY по всем обработанным сэмплам.
    pub ply_points_per_sample: Option<Quantiles>,
    /// `PLY/live` по сэмплам с живыми треками.
    pub ply_to_live_ratio: Option<Quantiles>,
    /// `|ΔX|` между соседними сэмплами по общим вершинам PLY, мм.
    pub step_displacement_mm: Option<Quantiles>,
    /// Сырая эпиполярная невязка до гейта по живым трекам, px.
    pub raw_epipolar_px: Option<Quantiles>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub losses_total: Option<LossSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub icgn_losses_total: Option<IcgnLossSummary>,
    pub per_sample: Vec<PerSampleSummary>,
}

impl ReconstructionSummary {
    pub fn save_to_yaml(&self, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let yaml = serde_yml::to_string(self)?;
        std::fs::write(path, yaml)?;
        Ok(())
    }

    pub fn load_yaml(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = std::fs::File::open(path)?;
        let summary: Self = serde_yml::from_reader(file)?;
        Ok(summary)
    }
}

/// Длины жизни стартовых треков: в сэмплах и в секундах.
///
/// `live_counts[i]` — сколько сэмплов трек `i` был жив (трек, живший только
/// на сэмпле 0, имеет длину 1). Длительность в секундах считается от первого
/// PTS до последнего живого PTS; пропускается, если PTS нет или он раньше
/// первого (отрицательная длительность бессмысленна).
pub fn build_track_lifetimes(
    live_counts: &[u64],
    first_pts_micros: Option<i64>,
    last_live_pts_micros: &[Option<i64>],
) -> (Option<Quantiles>, Option<Quantiles>) {
    let sample_lengths: Vec<f64> = live_counts.iter().map(|&count| count as f64).collect();
    let lengths = Quantiles::from_f64(&sample_lengths);

    let durations: Vec<f64> = match first_pts_micros {
        Some(first) => last_live_pts_micros
            .iter()
            .filter_map(|&last| {
                let last = last?;
                (last >= first).then_some((last - first) as f64 / 1e6)
            })
            .collect(),
        None => Vec::new(),
    };
    let seconds = Quantiles::from_f64(&durations);
    (lengths, seconds)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "ожидалось {expected}, получено {actual}"
        );
    }

    #[test]
    fn quantiles_computes_stats_and_ignores_non_finite() {
        assert!(Quantiles::from_f64(&[]).is_none());
        assert!(Quantiles::from_f32(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]).is_none());

        // n = 1: все квантили равны единственному значению.
        let one = Quantiles::from_f64(&[5.0, f64::NAN]).expect("n=1");
        assert_eq!(one.count, 1);
        assert_close(one.min, 5.0);
        assert_close(one.median, 5.0);
        assert_close(one.p90, 5.0);
        assert_close(one.p95, 5.0);
        assert_close(one.max, 5.0);
        assert_close(one.mean, 5.0);

        // n = 2: линейная интерполяция между соседними значениями.
        let two = Quantiles::from_f64(&[10.0, 0.0]).expect("n=2");
        assert_eq!(two.count, 2);
        assert_close(two.min, 0.0);
        assert_close(two.median, 5.0);
        assert_close(two.p90, 9.0);
        assert_close(two.p95, 9.5);
        assert_close(two.max, 10.0);
        assert_close(two.mean, 5.0);

        // n = 5: NaN/бесконечности отфильтрованы, сортировка по total_cmp.
        let five = Quantiles::from_f64(&[3.0, f64::NAN, 1.0, f64::INFINITY, 5.0, 2.0, 4.0, f64::NEG_INFINITY])
            .expect("n=5");
        assert_eq!(five.count, 5);
        assert_close(five.min, 1.0);
        assert_close(five.median, 3.0);
        assert_close(five.p90, 4.6);
        assert_close(five.p95, 4.8);
        assert_close(five.max, 5.0);
        assert_close(five.mean, 3.0);

        let from_f32 = Quantiles::from_f32(&[1.0, f32::NAN, 3.0]).expect("f32");
        assert_eq!(from_f32.count, 2);
        assert_close(from_f32.median, 2.0);
    }

    #[test]
    fn build_track_lifetimes_computes_samples_and_seconds() {
        // Треки жили 1, 2 и 4 сэмпла; последние живые PTS — 1.0, 1.5 и 4.0 с.
        let (samples, seconds) = build_track_lifetimes(
            &[1, 2, 4],
            Some(1_000_000),
            &[Some(1_000_000), Some(1_500_000), Some(4_000_000)],
        );
        let samples = samples.expect("длины в сэмплах");
        assert_eq!(samples.count, 3);
        assert_close(samples.min, 1.0);
        assert_close(samples.median, 2.0);
        assert_close(samples.p90, 3.6);
        assert_close(samples.p95, 3.8);
        assert_close(samples.max, 4.0);
        assert_close(samples.mean, 7.0 / 3.0);

        let seconds = seconds.expect("длительности в секундах");
        assert_eq!(seconds.count, 3);
        assert_close(seconds.min, 0.0);
        assert_close(seconds.median, 0.5);
        assert_close(seconds.p90, 2.5);
        assert_close(seconds.p95, 2.75);
        assert_close(seconds.max, 3.0);
        assert_close(seconds.mean, 3.5 / 3.0);

        // Нет первого PTS — секунды не определены; нет длин — и сэмплов нет.
        let (samples, seconds) = build_track_lifetimes(&[2], None, &[Some(5)]);
        assert_eq!(samples.expect("samples").count, 1);
        assert!(seconds.is_none());
        let (samples, seconds) = build_track_lifetimes(&[], Some(0), &[]);
        assert!(samples.is_none());
        assert!(seconds.is_none());

        // PTS раньше первого и отсутствующие PTS не попадают в секунды.
        let (_, seconds) =
            build_track_lifetimes(&[1, 2, 1], Some(10), &[Some(9), None, Some(15)]);
        let seconds = seconds.expect("одна валидная длительность");
        assert_eq!(seconds.count, 1);
        assert_close(seconds.median, 5.0 / 1e6);
    }

    #[test]
    fn summary_yaml_roundtrip() {
        let losses = TrackLosses {
            measurements: 10,
            forward_lost: 1,
            backward_lost: 2,
            fb_over: 3,
            error_over: 4,
            partial_cameras: 1,
            by_camera: vec![(6, 2), (4, 1)],
            fb_hist: [1, 2, 3, 4, 0, 0, 0],
            error_hist: [0, 0, 1, 2, 3, 4, 0],
        };
        let quantiles = Quantiles::from_f64(&[1.0, 2.0, 3.0]);
        let summary = ReconstructionSummary {
            schema_version: 1,
            tracker: "lk".to_owned(),
            samples_processed: 3,
            samples_skipped_gap: 1,
            empty_clouds: 1,
            duration_sec: Some(0.5),
            dropped_tail_seconds: vec![0.0, 1.25],
            initial_seeds: 5,
            final_live_tracks: 2,
            total_rejected_3d_gate: 2,
            total_rejected_roi: 0,
            track_length_samples: quantiles.clone(),
            track_length_sec: Quantiles::from_f64(&[0.0, 0.25, 0.5]),
            ply_points_per_sample: Quantiles::from_f32(&[4.0, 3.0, 2.0]),
            ply_to_live_ratio: Quantiles::from_f64(&[0.8, 1.5]),
            step_displacement_mm: Quantiles::from_f64(&[0.1, 0.2]),
            raw_epipolar_px: Quantiles::from_f64(&[0.0, 25.0]),
            losses_total: Some(LossSummary::from_track_losses(&losses, 2)),
            icgn_losses_total: None,
            per_sample: vec![
                PerSampleSummary {
                    sample: 0,
                    pts_micros: Some(1_000_000),
                    live_tracks: 5,
                    rejected_3d_gate: 0,
                    ply_points: 4,
                    ply_to_live_ratio: 0.8,
                    raw_epipolar_median_px: Some(1.0),
                    raw_epipolar_p95_px: Some(2.0),
                    step_dx_median_mm: None,
                    step_dx_p90_mm: None,
                    losses: None,
                    icgn_losses: None,
                },
                PerSampleSummary {
                    sample: 1,
                    pts_micros: Some(1_166_667),
                    live_tracks: 2,
                    rejected_3d_gate: 2,
                    ply_points: 3,
                    ply_to_live_ratio: 1.5,
                    raw_epipolar_median_px: Some(0.5),
                    raw_epipolar_p95_px: Some(1.5),
                    step_dx_median_mm: Some(0.1),
                    step_dx_p90_mm: Some(0.2),
                    losses: Some(StepLosses::from_track_losses(&losses)),
                    icgn_losses: None,
                },
            ],
        };

        let dir = std::env::temp_dir().join(format!(
            "fv_summary_roundtrip_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("summary.yaml");
        summary.save_to_yaml(&path).expect("save");
        let loaded = ReconstructionSummary::load_yaml(&path).expect("load");

        assert_eq!(loaded.schema_version, 1);
        assert_eq!(loaded.tracker, "lk");
        assert_eq!(loaded.samples_processed, 3);
        assert_eq!(loaded.samples_skipped_gap, 1);
        assert_eq!(loaded.empty_clouds, 1);
        assert_eq!(loaded.duration_sec, Some(0.5));
        assert_eq!(loaded.initial_seeds, 5);
        assert_eq!(loaded.final_live_tracks, 2);
        assert_eq!(loaded.total_rejected_3d_gate, 2);
        assert_eq!(loaded.track_length_samples.as_ref().unwrap().count, 3);
        assert_close(loaded.track_length_sec.as_ref().unwrap().max, 0.5);
        assert_eq!(loaded.ply_points_per_sample.as_ref().unwrap().median, 3.0);
        assert_eq!(loaded.ply_to_live_ratio.as_ref().unwrap().count, 2);
        assert_close(loaded.step_displacement_mm.as_ref().unwrap().p90, 0.19);
        assert_eq!(loaded.raw_epipolar_px.as_ref().unwrap().max, 25.0);
        let losses_total = loaded.losses_total.as_ref().expect("losses_total");
        assert_eq!(losses_total.measurements, 10);
        assert_eq!(losses_total.forward_lost, 1);
        assert_eq!(losses_total.by_camera.len(), 2);
        assert_eq!(losses_total.by_camera[0].camera, 0);
        assert_eq!(losses_total.by_camera[0].failed, 2);
        assert_eq!(losses_total.by_camera[1].measurements, 4);
        assert_eq!(losses_total.fb_hist, [1, 2, 3, 4, 0, 0, 0]);
        assert_eq!(losses_total.error_hist, [0, 0, 1, 2, 3, 4, 0]);
        assert!(loaded.icgn_losses_total.is_none());
        assert_eq!(loaded.per_sample.len(), 2);
        assert_eq!(loaded.per_sample[0].rejected_3d_gate, 0);
        assert_eq!(loaded.per_sample[1].rejected_3d_gate, 2);
        assert!(loaded.per_sample[0].losses.is_none());
        assert!(loaded.per_sample[0].icgn_losses.is_none());
        assert_eq!(loaded.per_sample[1].sample, 1);
        let step = loaded.per_sample[1].losses.as_ref().unwrap();
        assert_eq!(step.measurements, 10);
        assert_eq!(step.partial_cameras, 1);
        assert!(loaded.per_sample[1].icgn_losses.is_none());

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn icgn_summary_yaml_roundtrip() {
        let losses = IcgnLosses {
            measurements: 20,
            no_subset: 1,
            out_of_bounds: 2,
            flat: 3,
            no_convergence: 4,
            low_correlation: 5,
            ambiguous_peak: 6,
            partial_cameras: 1,
            reference_updates: 7,
            by_camera: vec![(12, 9), (8, 5)],
        };
        let summary = ReconstructionSummary {
            schema_version: 1,
            tracker: "icgn".to_owned(),
            samples_processed: 2,
            samples_skipped_gap: 0,
            empty_clouds: 0,
            duration_sec: Some(0.25),
            dropped_tail_seconds: Vec::new(),
            initial_seeds: 4,
            final_live_tracks: 2,
            total_rejected_3d_gate: 1,
            total_rejected_roi: 0,
            track_length_samples: Quantiles::from_f64(&[1.0, 2.0]),
            track_length_sec: Quantiles::from_f64(&[0.0, 0.25]),
            ply_points_per_sample: Quantiles::from_f32(&[4.0, 2.0]),
            ply_to_live_ratio: Quantiles::from_f64(&[1.0]),
            step_displacement_mm: Quantiles::from_f64(&[0.1]),
            raw_epipolar_px: Quantiles::from_f64(&[0.5]),
            losses_total: None,
            icgn_losses_total: Some(IcgnLossSummary::from_losses(&losses, 2)),
            per_sample: vec![
                PerSampleSummary {
                    sample: 0,
                    pts_micros: Some(0),
                    live_tracks: 4,
                    rejected_3d_gate: 0,
                    ply_points: 4,
                    ply_to_live_ratio: 1.0,
                    raw_epipolar_median_px: Some(0.5),
                    raw_epipolar_p95_px: Some(1.0),
                    step_dx_median_mm: None,
                    step_dx_p90_mm: None,
                    losses: None,
                    icgn_losses: None,
                },
                PerSampleSummary {
                    sample: 1,
                    pts_micros: Some(16_667),
                    live_tracks: 2,
                    rejected_3d_gate: 1,
                    ply_points: 2,
                    ply_to_live_ratio: 1.0,
                    raw_epipolar_median_px: Some(0.4),
                    raw_epipolar_p95_px: Some(0.8),
                    step_dx_median_mm: Some(0.1),
                    step_dx_p90_mm: Some(0.1),
                    losses: None,
                    icgn_losses: Some(IcgnStepLosses::from_losses(&losses)),
                },
            ],
        };

        let dir = std::env::temp_dir().join(format!(
            "fv_icgn_summary_roundtrip_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("summary.yaml");
        summary.save_to_yaml(&path).expect("save");
        let loaded = ReconstructionSummary::load_yaml(&path).expect("load");

        assert_eq!(loaded.tracker, "icgn");
        assert_eq!(loaded.total_rejected_3d_gate, 1);
        assert_eq!(loaded.per_sample[0].rejected_3d_gate, 0);
        assert_eq!(loaded.per_sample[1].rejected_3d_gate, 1);
        assert!(loaded.losses_total.is_none());
        let total = loaded
            .icgn_losses_total
            .as_ref()
            .expect("icgn_losses_total");
        assert_eq!(total.measurements, 20);
        assert_eq!(total.no_subset, 1);
        assert_eq!(total.out_of_bounds, 2);
        assert_eq!(total.flat, 3);
        assert_eq!(total.no_convergence, 4);
        assert_eq!(total.low_correlation, 5);
        assert_eq!(total.ambiguous_peak, 6);
        assert_eq!(total.partial_cameras, 1);
        assert_eq!(total.reference_updates, 7);
        assert_eq!(total.by_camera.len(), 2);
        assert_eq!(total.by_camera[0].camera, 0);
        assert_eq!(total.by_camera[0].measurements, 12);
        assert_eq!(total.by_camera[0].failed, 9);
        assert_eq!(total.by_camera[1].measurements, 8);
        assert!(loaded.per_sample[0].losses.is_none());
        assert!(loaded.per_sample[0].icgn_losses.is_none());
        let step = loaded.per_sample[1]
            .icgn_losses
            .as_ref()
            .expect("icgn_losses шага");
        assert_eq!(step.measurements, 20);
        assert_eq!(step.low_correlation, 5);
        assert_eq!(step.reference_updates, 7);
        assert!(loaded.per_sample[1].losses.is_none());

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
