//! Отчёт о качестве калибровки и метрики этапа 4.
//!
//! Здесь нет чтения видео и детекции: все функции работают с уже собранными
//! наблюдениями (`RigView`, `CorrespondenceView`) и экспортом риг-калибровки.

use std::collections::HashMap;
use std::fmt::Write as _;

use nalgebra::{
    DMatrix, Matrix3, Point2, Point3, Rotation3, Translation3, UnitQuaternion, Vector3,
};
use serde::{Deserialize, Serialize};
use vision_calibration::core::{CameraModel, CorrespondenceView, Iso3, NoMeta, RigView};
use vision_calibration::rig_extrinsics::RigExtrinsicsExport;

use crate::reconstruction::{triangulate_points_variable, undistort_points};

/// Число столбцов сетки покрытия кадра.
pub const COVERAGE_GRID_COLS: usize = 8;
/// Число строк сетки покрытия кадра.
pub const COVERAGE_GRID_ROWS: usize = 6;

/// Полный сохраняемый артефакт калибровки: экспорт риг-калибровки плюс
/// метаданные и отчёт о качестве.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationBundle {
    pub export: RigExtrinsicsExport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<CalibrationMetadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<CalibrationQualityReport>,
}

/// Метаданные прогона калибровки: что и на каких видео калибровалось.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationMetadata {
    pub created_unix_sec: u64,
    pub target_summary: String,
    pub square_size_mm: f64,
    /// Физические габариты калибровочной мишени `[ширина, высота]` в мм (для 3D-сцены).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_size_mm: Option<[f64; 2]>,
    pub frame_step: u64,
    pub cameras: Vec<CalibratedCameraMeta>,
}

/// Паспорт одной камеры калибровочного прогона.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibratedCameraMeta {
    pub index: usize,
    pub video_name: String,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub start_time_in_seconds: f64,
}

/// Сводный статус проверки качества.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QualityStatus {
    Ok,
    Warn,
    Fail,
}

impl QualityStatus {
    /// Худший из двух статусов (`Fail > Warn > Ok`).
    pub fn combine(self, other: Self) -> Self {
        fn rank(status: QualityStatus) -> u8 {
            match status {
                QualityStatus::Ok => 0,
                QualityStatus::Warn => 1,
                QualityStatus::Fail => 2,
            }
        }
        if rank(other) > rank(self) {
            other
        } else {
            self
        }
    }

    /// Короткая русская подпись для CLI и UI.
    pub fn label_ru(&self) -> &'static str {
        match self {
            Self::Ok => "ОК",
            Self::Warn => "Предупреждение",
            Self::Fail => "Брак",
        }
    }
}

/// Одна проверка из отчёта о качестве.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityCheck {
    pub name: String,
    pub status: QualityStatus,
    pub message: String,
}

/// Сводка ошибок репроекции по набору пиксельных ошибок.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReprojSummary {
    pub count: usize,
    pub mean: f64,
    pub median: f64,
    pub p95: f64,
    pub max: f64,
}

impl ReprojSummary {
    /// Квантили с линейной интерполяцией; `None`, если ошибок нет.
    pub fn from_errors(errors: &[f64]) -> Option<Self> {
        let mut values: Vec<f64> = errors
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .collect();
        if values.is_empty() {
            return None;
        }
        values.sort_by(|a, b| a.total_cmp(b));
        let count = values.len();
        let mean = values.iter().sum::<f64>() / count as f64;
        let median = quantile_linear(&values, 0.5);
        let p95 = quantile_linear(&values, 0.95);
        let max = *values.last().expect("непустой список");
        Some(Self {
            count,
            mean,
            median,
            p95,
            max,
        })
    }
}

/// Качественная сводка по одной камере.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraQualitySummary {
    pub camera_index: usize,
    pub views: usize,
    pub corners: usize,
    pub reproj: Option<ReprojSummary>,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub principal_point_in_frame: bool,
    pub coverage_fraction: f64,
    pub bbox_coverage_x: f64,
    pub bbox_coverage_y: f64,
    /// Плотность обнаруженных углов по сетке `COVERAGE_GRID_COLS x COVERAGE_GRID_ROWS` (строчно).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coverage_grid: Vec<u32>,
}

/// Парная геометрия камер в риге: базовое расстояние и угол схождения оптических осей.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigPairGeometry {
    pub cam_a: usize,
    pub cam_b: usize,
    pub baseline_mm: f64,
    pub vergence_deg: f64,
}

/// Вычисляет базовые расстояния (мм) и углы схождения оптических осей (°)
/// для всех пар камер `0 <= a < b < N` из `RigExtrinsicsExport`.
pub fn compute_rig_pair_geometries(export: &RigExtrinsicsExport) -> Vec<RigPairGeometry> {
    let n = export.cam_se3_rig.len();
    let mut out = Vec::new();
    if n < 2 {
        return out;
    }
    let poses_rig_cam: Vec<Iso3> = export.cam_se3_rig.iter().map(|iso| iso.inverse()).collect();
    for (a, pose_a) in poses_rig_cam.iter().enumerate() {
        let pos_a = pose_a.translation.vector;
        let axis_a = pose_a.rotation * Vector3::z();
        for (offset, pose_b) in poses_rig_cam[a + 1..].iter().enumerate() {
            let b = a + 1 + offset;
            let pos_b = pose_b.translation.vector;
            let axis_b = pose_b.rotation * Vector3::z();
            let baseline_mm = (pos_a - pos_b).norm();
            let cos_angle = axis_a.dot(&axis_b).clamp(-1.0, 1.0);
            let vergence_deg = cos_angle.acos().to_degrees();
            out.push(RigPairGeometry {
                cam_a: a,
                cam_b: b,
                baseline_mm,
                vergence_deg,
            });
        }
    }
    out
}

/// Оценка на отложенной части видов (holdout).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoldoutSummary {
    pub train_views: usize,
    pub holdout_views: usize,
    pub evaluated_views: usize,
    pub reproj: Option<ReprojSummary>,
    pub per_camera: Vec<Option<ReprojSummary>>,
}

/// Метрология доски: фактический шаг и плоскостность восстановленных углов.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetrologySummary {
    pub nominal_step_mm: f64,
    pub from_holdout: bool,
    pub views_measured: usize,
    pub edges_measured: usize,
    pub step_bias_mm: f64,
    pub step_abs_error_median_mm: f64,
    pub step_abs_error_p95_mm: f64,
    pub step_abs_error_max_mm: f64,
    pub step_rel_error_p95_pct: f64,
    pub flatness_rms_median_mm: f64,
    pub flatness_rms_p95_mm: f64,
}

/// Итоговый отчёт о качестве калибровки.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationQualityReport {
    pub status: QualityStatus,
    pub checks: Vec<QualityCheck>,
    pub samples_processed: usize,
    pub samples_skipped_gap: usize,
    pub samples_skipped_static: usize,
    pub rig_views_used: usize,
    pub dropped_tail_seconds: Vec<f64>,
    pub baseline_mm: Option<f64>,
    pub rig_reproj: Option<ReprojSummary>,
    pub per_camera: Vec<CameraQualitySummary>,
    pub holdout: Option<HoldoutSummary>,
    pub metrology: Option<MetrologySummary>,
}

impl CalibrationQualityReport {
    /// Аккуратная текстовая сводка для терминала (CLI-вывод).
    pub fn format_cli_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Качество калибровки: {}", self.status.label_ru());
        let _ = writeln!(
            out,
            "Видов рига: {}; сэмплов: {} (гэпы: {}, статичные: {}); база: {}",
            self.rig_views_used,
            self.samples_processed,
            self.samples_skipped_gap,
            self.samples_skipped_static,
            self.baseline_mm
                .map(|value| format!("{value:.2} мм"))
                .unwrap_or_else(|| "н/д".to_owned()),
        );
        if !self.dropped_tail_seconds.is_empty() {
            let tails: Vec<String> = self
                .dropped_tail_seconds
                .iter()
                .map(|value| format!("{value:.2}"))
                .collect();
            let _ = writeln!(out, "Отброшенные хвосты, с: [{}]", tails.join(", "));
        }
        match &self.rig_reproj {
            Some(reproj) => {
                let _ = writeln!(
                    out,
                    "Репроекция рига: n={}, mean={:.3}, median={:.3}, p95={:.3}, max={:.3} px",
                    reproj.count, reproj.mean, reproj.median, reproj.p95, reproj.max
                );
            }
            None => {
                let _ = writeln!(out, "Репроекция рига: нет данных");
            }
        }
        for camera in &self.per_camera {
            let _ = writeln!(
                out,
                "Камера {}: видов {}, углов {}; fx={:.1} fy={:.1} cx={:.1} cy={:.1}; \
                 главная точка в кадре: {}; покрытие {:.1}% (bbox {:.1}% x {:.1}%)",
                camera.camera_index,
                camera.views,
                camera.corners,
                camera.fx,
                camera.fy,
                camera.cx,
                camera.cy,
                if camera.principal_point_in_frame {
                    "да"
                } else {
                    "нет"
                },
                camera.coverage_fraction * 100.0,
                camera.bbox_coverage_x * 100.0,
                camera.bbox_coverage_y * 100.0,
            );
            match &camera.reproj {
                Some(reproj) => {
                    let _ = writeln!(
                        out,
                        "  Репроекция: n={}, mean={:.3}, median={:.3}, p95={:.3}, max={:.3} px",
                        reproj.count, reproj.mean, reproj.median, reproj.p95, reproj.max
                    );
                }
                None => {
                    let _ = writeln!(out, "  Репроекция: нет данных");
                }
            }
        }
        if let Some(holdout) = &self.holdout {
            let _ = writeln!(
                out,
                "Holdout: train={}, holdout={}, оценено={}",
                holdout.train_views, holdout.holdout_views, holdout.evaluated_views
            );
            match &holdout.reproj {
                Some(reproj) => {
                    let _ = writeln!(
                        out,
                        "  Репроекция: n={}, mean={:.3}, median={:.3}, p95={:.3}, max={:.3} px",
                        reproj.count, reproj.mean, reproj.median, reproj.p95, reproj.max
                    );
                }
                None => {
                    let _ = writeln!(out, "  Репроекция: нет данных");
                }
            }
            for (index, camera) in holdout.per_camera.iter().enumerate() {
                match camera {
                    Some(reproj) => {
                        let _ = writeln!(
                            out,
                            "  Камера {index}: n={}, median={:.3}, p95={:.3}, max={:.3} px",
                            reproj.count, reproj.median, reproj.p95, reproj.max
                        );
                    }
                    None => {
                        let _ = writeln!(out, "  Камера {index}: нет данных");
                    }
                }
            }
        }
        if let Some(metrology) = &self.metrology {
            let _ = writeln!(
                out,
                "Метрология в мм: шаг {:.3} ({}), видов {}, рёбер {}; bias {:+.4}; \
                 |ошибка| median={:.4}, p95={:.4}, max={:.4}; p95={:.2}%; \
                 плоскостность RMS median={:.4}, p95={:.4}",
                metrology.nominal_step_mm,
                if metrology.from_holdout {
                    "holdout"
                } else {
                    "все виды"
                },
                metrology.views_measured,
                metrology.edges_measured,
                metrology.step_bias_mm,
                metrology.step_abs_error_median_mm,
                metrology.step_abs_error_p95_mm,
                metrology.step_abs_error_max_mm,
                metrology.step_rel_error_p95_pct,
                metrology.flatness_rms_median_mm,
                metrology.flatness_rms_p95_mm,
            );
        }
        let _ = writeln!(out, "Проверки:");
        for check in &self.checks {
            let _ = writeln!(
                out,
                "  [{}] {}: {}",
                check.status.label_ru(),
                check.name,
                check.message
            );
        }
        out
    }
}

/// Квантиль `q` по отсортированному срезу с линейной интерполяцией.
fn quantile_linear(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let position = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    sorted[lower] + (sorted[upper] - sorted[lower]) * fraction
}

/// Ключ угла доски: 3D-координата доски с точностью 0.01 мм.
fn board_key(point: &Point3<f64>) -> (i64, i64) {
    (
        (point.x * 100.0).round() as i64,
        (point.y * 100.0).round() as i64,
    )
}

/// Смещение доски между соседними сэмплами в пикселях (4.4).
///
/// Для каждой камеры, где обе детекции есть, углы сопоставляются по ключу
/// 3D-координаты доски и усредняется евклидово смещение 2D-координат; берётся
/// максимум по камерам. Если у камеры обе детекции есть, но общих углов меньше
/// четырёх, доска сменила состав видимых углов — возвращается `f32::INFINITY`.
pub fn board_motion_px(
    prev: &[Option<CorrespondenceView>],
    curr: &[Option<CorrespondenceView>],
) -> f32 {
    let shared = prev.len().min(curr.len());
    let mut best: Option<f32> = None;
    for camera in 0..shared {
        let (Some(previous), Some(current)) = (&prev[camera], &curr[camera]) else {
            continue;
        };
        let mut current_by_key: HashMap<(i64, i64), usize> = HashMap::new();
        for (index, point) in current.points_3d.iter().enumerate() {
            current_by_key
                .entry(board_key(point))
                .or_insert(index);
        }
        let mut total_shift = 0.0f64;
        let mut common = 0usize;
        for (index, point) in previous.points_3d.iter().enumerate() {
            let Some(&current_index) = current_by_key.get(&board_key(point)) else {
                continue;
            };
            let a = previous.points_2d[index];
            let b = current.points_2d[current_index];
            total_shift += (a.x - b.x).hypot(a.y - b.y);
            common += 1;
        }
        if common < 4 {
            return f32::INFINITY;
        }
        let average = (total_shift / common as f64) as f32;
        best = Some(best.map_or(average, |value| value.max(average)));
    }
    best.unwrap_or(f32::INFINITY)
}

/// Наблюдение одного угла доски одной камерой.
struct CornerObservation {
    camera: usize,
    pixel: Point2<f64>,
}

/// Угол доски и все камеры, которые его видят в rig-виде.
struct BoardCornerObservations {
    board: Point3<f64>,
    observations: Vec<CornerObservation>,
}

/// Собирает углы доски rig-вида, сгруппированные по 3D-ключу доски.
fn collect_board_corners(view: &RigView<NoMeta>) -> Vec<BoardCornerObservations> {
    let mut corners: Vec<BoardCornerObservations> = Vec::new();
    let mut index_by_key: HashMap<(i64, i64), usize> = HashMap::new();
    for (camera_index, camera) in view.obs.cameras.iter().enumerate() {
        let Some(correspondence) = camera else {
            continue;
        };
        for (point, pixel) in correspondence
            .points_3d
            .iter()
            .zip(correspondence.points_2d.iter())
        {
            let key = board_key(point);
            let index = *index_by_key.entry(key).or_insert_with(|| {
                corners.push(BoardCornerObservations {
                    board: *point,
                    observations: Vec::new(),
                });
                corners.len() - 1
            });
            if corners[index]
                .observations
                .iter()
                .any(|observation| observation.camera == camera_index)
            {
                continue;
            }
            corners[index].observations.push(CornerObservation {
                camera: camera_index,
                pixel: *pixel,
            });
        }
    }
    corners
}

/// Триангулирует все углы rig-вида, видимые минимум двумя камерами.
///
/// Все углы собираются в наблюдения «угол × камера» (невидимые камеры —
/// `None`) и передаются одним вызовом `triangulate_points_variable` в общей
/// системе рига. Возвращает пары
/// `(точка доски, восстановленная 3D-точка в системе рига)` только по
/// выжившим после гейтов триангуляции углам.
fn triangulate_view_corners(
    export: &RigExtrinsicsExport,
    view: &RigView<NoMeta>,
) -> Vec<(Point3<f64>, Point3<f64>)> {
    let corners = collect_board_corners(view);
    let num_cameras = export.cameras.len();
    let mut observations: Vec<Vec<Option<Point2<f64>>>> =
        vec![vec![None; num_cameras]; corners.len()];
    for (cam, camera) in export.cameras.iter().enumerate() {
        let mut corner_indices: Vec<usize> = Vec::new();
        let mut pixels: Vec<Point2<f64>> = Vec::new();
        for (corner_index, corner) in corners.iter().enumerate() {
            let Some(observation) = corner
                .observations
                .iter()
                .find(|observation| observation.camera == cam)
            else {
                continue;
            };
            corner_indices.push(corner_index);
            pixels.push(observation.pixel);
        }
        if pixels.is_empty() {
            continue;
        }
        let undistorted = undistort_points(&pixels, camera);
        for (&corner_index, point) in corner_indices.iter().zip(undistorted.iter()) {
            observations[corner_index][cam] = Some(*point);
        }
    }

    let Ok((points_3d, mask)) = triangulate_points_variable(&observations, export) else {
        return Vec::new();
    };
    let mut result: Vec<(Point3<f64>, Point3<f64>)> = Vec::new();
    let mut survivor = 0usize;
    for (corner_index, &ok) in mask.iter().enumerate() {
        if !ok {
            continue;
        }
        let Some(point) = points_3d.get(survivor) else {
            break;
        };
        survivor += 1;
        result.push((corners[corner_index].board, point.p));
    }
    result
}

/// Оценка метрологии доски по восстановленным углам (4.3).
///
/// Для каждого вида все углы, видимые минимум двумя камерами, триангулируются
/// по всем видящим их камерам, затем по парам соседних углов (номинальное
/// расстояние `nominal_step_mm`) собирается ошибка фактического шага, а по
/// ковариации центрированных 3D-углов — плоскостность вида. `None`, если не
/// измерено ни одного ребра.
pub fn evaluate_board_metrology(
    export: &RigExtrinsicsExport,
    views: &[RigView<NoMeta>],
    nominal_step_mm: f64,
    from_holdout: bool,
) -> Option<MetrologySummary> {
    if !nominal_step_mm.is_finite() || nominal_step_mm <= 0.0 {
        return None;
    }
    let mut signed_errors: Vec<f64> = Vec::new();
    let mut abs_errors: Vec<f64> = Vec::new();
    let mut flatness: Vec<f64> = Vec::new();
    let mut views_measured = 0usize;

    for view in views {
        if view.obs.cameras.len() < 2 {
            continue;
        }
        let valid_cameras = view.obs.cameras.iter().filter(|camera| camera.is_some()).count();
        if valid_cameras < 2 {
            continue;
        }
        let survivors = triangulate_view_corners(export, view);
        if survivors.len() < 2 {
            continue;
        }
        let mut view_edges = 0usize;
        for i in 0..survivors.len() {
            for j in (i + 1)..survivors.len() {
                let nominal = (survivors[i].0 - survivors[j].0).norm();
                if nominal < 0.99 * nominal_step_mm || nominal > 1.01 * nominal_step_mm {
                    continue;
                }
                let measured = (survivors[i].1 - survivors[j].1).norm();
                let error = measured - nominal_step_mm;
                signed_errors.push(error);
                abs_errors.push(error.abs());
                view_edges += 1;
            }
        }
        if view_edges > 0 {
            views_measured += 1;
        }
        if survivors.len() >= 4 {
            let n = survivors.len() as f64;
            let mut center = Vector3::zeros();
            for (_, point) in &survivors {
                center += point.coords;
            }
            center /= n;
            let mut covariance = Matrix3::<f64>::zeros();
            for (_, point) in &survivors {
                let delta = point.coords - center;
                covariance += delta * delta.transpose();
            }
            let eigen = covariance.symmetric_eigen();
            let smallest = eigen.eigenvalues.min().max(0.0);
            flatness.push((smallest / n).sqrt());
        }
    }

    if abs_errors.is_empty() {
        return None;
    }
    let edges_measured = abs_errors.len();
    signed_errors.sort_by(|a, b| a.total_cmp(b));
    abs_errors.sort_by(|a, b| a.total_cmp(b));
    flatness.sort_by(|a, b| a.total_cmp(b));
    let mean_signed = signed_errors.iter().sum::<f64>() / edges_measured as f64;
    let median = quantile_linear(&abs_errors, 0.5);
    let p95 = quantile_linear(&abs_errors, 0.95);
    let max = *abs_errors.last().expect("непустой список");
    let rel_p95 = if nominal_step_mm > 0.0 {
        100.0 * p95 / nominal_step_mm
    } else {
        0.0
    };
    let flatness_median = quantile_linear(&flatness, 0.5);
    let flatness_p95 = quantile_linear(&flatness, 0.95);
    Some(MetrologySummary {
        nominal_step_mm,
        from_holdout,
        views_measured,
        edges_measured,
        step_bias_mm: mean_signed,
        step_abs_error_median_mm: median,
        step_abs_error_p95_mm: p95,
        step_abs_error_max_mm: max,
        step_rel_error_p95_pct: rel_p95,
        flatness_rms_median_mm: flatness_median,
        flatness_rms_p95_mm: flatness_p95,
    })
}

/// Начальная поза доски `T_rig_target` по методу Кабша.
///
/// Сопоставляет центрированные пары `(p_board, p_rig)`; при отрицательном
/// определителе матрица поворота корректируется отражением последнего столбца.
fn kabsch_pose(board: &[Point3<f64>], rig: &[Point3<f64>]) -> Option<Iso3> {
    if board.len() < 4 || board.len() != rig.len() {
        return None;
    }
    let n = board.len() as f64;
    let mut board_center = Vector3::zeros();
    let mut rig_center = Vector3::zeros();
    for (a, b) in board.iter().zip(rig.iter()) {
        board_center += a.coords;
        rig_center += b.coords;
    }
    board_center /= n;
    rig_center /= n;
    let mut h = Matrix3::<f64>::zeros();
    for (a, b) in board.iter().zip(rig.iter()) {
        let da = a.coords - board_center;
        let db = b.coords - rig_center;
        h += da * db.transpose();
    }
    let svd = h.svd(true, true);
    let u = svd.u?;
    let vt = svd.v_t?;
    let mut v = vt.transpose();
    let mut rotation = v * u.transpose();
    if rotation.determinant() < 0.0 {
        v.column_mut(2).scale_mut(-1.0);
        rotation = v * u.transpose();
    }
    let translation = rig_center - rotation * board_center;
    let rotation3 = Rotation3::from_matrix_unchecked(rotation);
    let quaternion = UnitQuaternion::from_rotation_matrix(&rotation3);
    Some(Iso3::from_parts(
        Translation3::from(translation),
        quaternion,
    ))
}

/// Применить малое приращение `se(3)`: `ω` слева к повороту, `dt` к сдвигу.
fn apply_pose_delta(base: &Iso3, delta: &[f64; 6]) -> Iso3 {
    let omega = Vector3::new(delta[0], delta[1], delta[2]);
    let increment = Rotation3::from_scaled_axis(omega);
    let rotation_matrix = increment * base.rotation.to_rotation_matrix();
    let rotation = UnitQuaternion::from_rotation_matrix(&rotation_matrix);
    let translation =
        base.translation.vector + Vector3::new(delta[3], delta[4], delta[5]);
    Iso3::from_parts(Translation3::from(translation), rotation)
}

/// Наблюдение для уточнения позы: точка доски, камера и пиксель.
struct PoseObservation {
    board: Point3<f64>,
    camera: usize,
    pixel: Point2<f64>,
}

/// Вектор невязок репроекции для позы; `None`, если проекция не удалась.
fn pose_residuals(
    pose: &Iso3,
    observations: &[PoseObservation],
    models: &[Option<CameraModel>],
    cam_se3_rig: &[Iso3],
) -> Option<Vec<f64>> {
    let mut residuals = Vec::with_capacity(observations.len() * 2);
    for observation in observations {
        let model = models.get(observation.camera)?.as_ref()?;
        let pose_cam_rig = cam_se3_rig.get(observation.camera)?;
        let point_rig = pose * observation.board;
        let point_cam = pose_cam_rig * point_rig;
        let projected = model.project_point(&point_cam)?;
        residuals.push(projected.x - observation.pixel.x);
        residuals.push(projected.y - observation.pixel.y);
    }
    Some(residuals)
}

/// Сумма квадратов невязок.
fn residual_cost(residuals: &[f64]) -> f64 {
    residuals.iter().map(|value| value * value).sum()
}

/// Численная матрица Якоби невязок по 6 параметрам позы.
fn pose_jacobian(
    pose: &Iso3,
    observations: &[PoseObservation],
    models: &[Option<CameraModel>],
    cam_se3_rig: &[Iso3],
    base_residuals: &[f64],
) -> Option<DMatrix<f64>> {
    let parameters = 6usize;
    let rows = base_residuals.len();
    let mut jacobian = DMatrix::<f64>::zeros(rows, parameters);
    let epsilon = 1e-6;
    for param in 0..parameters {
        let mut plus = [0.0f64; 6];
        plus[param] = epsilon;
        let pose_plus = apply_pose_delta(pose, &plus);
        if let Some(plus_residuals) =
            pose_residuals(&pose_plus, observations, models, cam_se3_rig)
        {
            for row in 0..rows {
                jacobian[(row, param)] =
                    (plus_residuals[row] - base_residuals[row]) / epsilon;
            }
            continue;
        }
        let mut minus = [0.0f64; 6];
        minus[param] = -epsilon;
        let pose_minus = apply_pose_delta(pose, &minus);
        if let Some(minus_residuals) =
            pose_residuals(&pose_minus, observations, models, cam_se3_rig)
        {
            for row in 0..rows {
                jacobian[(row, param)] =
                    (base_residuals[row] - minus_residuals[row]) / epsilon;
            }
        }
    }
    Some(jacobian)
}

/// Уточнение 6-DoF позы доски LM-итерациями по точной пиксельной ошибке.
fn refine_pose(
    initial: Iso3,
    observations: &[PoseObservation],
    models: &[Option<CameraModel>],
    cam_se3_rig: &[Iso3],
) -> Option<Iso3> {
    let mut pose = initial;
    let mut residuals = pose_residuals(&pose, observations, models, cam_se3_rig)?;
    let mut cost = residual_cost(&residuals);
    let mut lambda = 1e-4_f64;

    for _ in 0..10 {
        let jacobian = pose_jacobian(&pose, observations, models, cam_se3_rig, &residuals)?;
        let jt = jacobian.transpose();
        let jtj = &jt * &jacobian;
        let jtr = &jt * DMatrix::from_column_slice(residuals.len(), 1, &residuals);
        let rhs = -jtr;

        let mut accepted = false;
        let mut step_norm = 0.0f64;
        for _ in 0..8 {
            let mut normal = jtj.clone();
            for index in 0..6 {
                normal[(index, index)] += lambda * jtj[(index, index)].abs().max(1e-12);
            }
            let Some(delta_matrix) = normal.lu().solve(&rhs) else {
                lambda = (lambda * 10.0).min(1e12);
                continue;
            };
            let mut step = [0.0f64; 6];
            for (dst, &src) in step.iter_mut().zip(delta_matrix.iter()) {
                *dst = src;
            }
            if !step.iter().all(|v| v.is_finite()) {
                lambda = (lambda * 10.0).min(1e12);
                continue;
            }
            // Якобиан посчитан в касательном пространстве текущей `pose`,
            // поэтому приращение накладывается на `pose`, а не на `initial`.
            let candidate_pose = apply_pose_delta(&pose, &step);
            if let Some(candidate_residuals) =
                pose_residuals(&candidate_pose, observations, models, cam_se3_rig)
            {
                let candidate_cost = residual_cost(&candidate_residuals);
                if candidate_cost < cost {
                    let improvement = cost - candidate_cost;
                    pose = candidate_pose;
                    residuals = candidate_residuals;
                    cost = candidate_cost;
                    lambda = (lambda * 0.3).max(1e-12);
                    step_norm = step.iter().map(|v| v * v).sum::<f64>().sqrt();
                    accepted = true;
                    if improvement < 1e-12 {
                        return Some(pose);
                    }
                    break;
                }
            }
            lambda = (lambda * 10.0).min(1e12);
        }
        if !accepted || step_norm < 1e-10 {
            break;
        }
    }
    Some(pose)
}

/// Оценка на отложенных видах: триангуляция, Кабш, уточнение позы и ошибки
/// репроекции по всем видимым камерам (4.2).
///
/// Камеры и `cam_se3_rig` берутся из `train_export` и не оптимизируются.
/// Вид может не содержать камеру 0: триангуляция идёт по всем камерам,
/// которые видят каждый угол доски.
pub fn evaluate_holdout_rig(
    train_export: &RigExtrinsicsExport,
    holdout_views: &[RigView<NoMeta>],
    train_views: usize,
) -> Option<HoldoutSummary> {
    if train_export.cameras.len() < 2 || train_export.cam_se3_rig.len() < 2 {
        return None;
    }
    let models: Vec<Option<CameraModel>> = train_export
        .cameras
        .iter()
        .map(|camera| camera.build().ok())
        .collect();
    let num_cameras = train_export.cameras.len();
    let mut global_errors: Vec<f64> = Vec::new();
    let mut per_camera_errors: Vec<Vec<f64>> = vec![Vec::new(); num_cameras];
    let mut evaluated_views = 0usize;

    for view in holdout_views {
        if view.obs.cameras.len() < 2 {
            continue;
        }
        let valid_cameras = view
            .obs
            .cameras
            .iter()
            .filter(|camera| camera.is_some())
            .count();
        if valid_cameras < 2 {
            continue;
        }
        let survivors = triangulate_view_corners(train_export, view);
        if survivors.len() < 4 {
            continue;
        }
        let board: Vec<Point3<f64>> = survivors.iter().map(|(point, _)| *point).collect();
        let rig: Vec<Point3<f64>> = survivors.iter().map(|(_, point)| *point).collect();
        let Some(initial_pose) = kabsch_pose(&board, &rig) else {
            continue;
        };
        let mut observations: Vec<PoseObservation> = Vec::new();
        for (camera_index, camera) in view.obs.cameras.iter().enumerate() {
            let Some(correspondence) = camera else {
                continue;
            };
            for (point, pixel) in correspondence
                .points_3d
                .iter()
                .zip(correspondence.points_2d.iter())
            {
                observations.push(PoseObservation {
                    board: *point,
                    camera: camera_index,
                    pixel: *pixel,
                });
            }
        }
        if observations.is_empty() {
            continue;
        }
        let Some(pose) = refine_pose(
            initial_pose,
            &observations,
            &models,
            &train_export.cam_se3_rig,
        ) else {
            continue;
        };
        evaluated_views += 1;
        for observation in &observations {
            let Some(Some(model)) = models.get(observation.camera) else {
                continue;
            };
            let Some(pose_cam_rig) = train_export.cam_se3_rig.get(observation.camera) else {
                continue;
            };
            let point_rig = pose * observation.board;
            let point_cam = pose_cam_rig * point_rig;
            let Some(projected) = model.project_point(&point_cam) else {
                continue;
            };
            let error = (projected.x - observation.pixel.x)
                .hypot(projected.y - observation.pixel.y);
            global_errors.push(error);
            if let Some(camera_errors) = per_camera_errors.get_mut(observation.camera) {
                camera_errors.push(error);
            }
        }
    }

    if evaluated_views == 0 {
        return None;
    }
    Some(HoldoutSummary {
        train_views,
        holdout_views: holdout_views.len(),
        evaluated_views,
        reproj: ReprojSummary::from_errors(&global_errors),
        per_camera: per_camera_errors
            .iter()
            .map(|errors| ReprojSummary::from_errors(errors))
            .collect(),
    })
}

/// Оценка покрытия кадра 2D-точками: доля занятых ячеек сетки 8x6 и
/// относительная ширина/высота ограничивающей рамки.
fn coverage_stats(
    views: &[CorrespondenceView],
    width: f64,
    height: f64,
) -> (f64, f64, f64, Vec<u32>) {
    if width <= 0.0 || height <= 0.0 {
        return (0.0, 0.0, 0.0, Vec::new());
    }
    let mut counts = vec![0u32; COVERAGE_GRID_COLS * COVERAGE_GRID_ROWS];
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for view in views {
        for point in &view.points_2d {
            if !point.x.is_finite()
                || !point.y.is_finite()
                || point.x < 0.0
                || point.x > width
                || point.y < 0.0
                || point.y > height
            {
                continue;
            }
            let col = (((point.x / width) * COVERAGE_GRID_COLS as f64).floor() as usize)
                .min(COVERAGE_GRID_COLS - 1);
            let row = (((point.y / height) * COVERAGE_GRID_ROWS as f64).floor() as usize)
                .min(COVERAGE_GRID_ROWS - 1);
            counts[row * COVERAGE_GRID_COLS + col] =
                counts[row * COVERAGE_GRID_COLS + col].saturating_add(1);
            min_x = min_x.min(point.x);
            max_x = max_x.max(point.x);
            min_y = min_y.min(point.y);
            max_y = max_y.max(point.y);
        }
    }
    let filled = counts.iter().filter(|&&c| c > 0).count() as f64;
    let coverage = filled / (COVERAGE_GRID_COLS * COVERAGE_GRID_ROWS) as f64;
    if min_x.is_finite() {
        (
            coverage,
            ((max_x - min_x) / width).clamp(0.0, 1.0),
            ((max_y - min_y) / height).clamp(0.0, 1.0),
            counts,
        )
    } else {
        (coverage, 0.0, 0.0, counts)
    }
}

fn push_check(
    checks: &mut Vec<QualityCheck>,
    status: &mut QualityStatus,
    name: impl Into<String>,
    check_status: QualityStatus,
    message: impl Into<String>,
) {
    *status = status.combine(check_status);
    checks.push(QualityCheck {
        name: name.into(),
        status: check_status,
        message: message.into(),
    });
}

/// Собирает отчёт о качестве калибровки (4.2).
///
/// Репроекция считается по `rig_views` и позам `export.rig_se3_target`;
/// покрытие и число углов — по `all_camera_views` (все наблюдения интринсиков).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_calibration_quality(
    export: &RigExtrinsicsExport,
    rig_views: &[RigView<NoMeta>],
    all_camera_views: &[Vec<CorrespondenceView>],
    metadata: Option<&CalibrationMetadata>,
    samples_processed: usize,
    samples_skipped_gap: usize,
    samples_skipped_static: usize,
    dropped_tail_seconds: Vec<f64>,
    holdout: Option<HoldoutSummary>,
    metrology: Option<MetrologySummary>,
) -> CalibrationQualityReport {
    let models: Vec<Option<CameraModel>> = export
        .cameras
        .iter()
        .map(|camera| camera.build().ok())
        .collect();
    let views_used = rig_views.len().min(export.rig_se3_target.len());
    let mut global_errors: Vec<f64> = Vec::new();
    let mut per_camera_errors: Vec<Vec<f64>> = vec![Vec::new(); export.cameras.len()];

    for (view_index, view) in rig_views.iter().take(views_used).enumerate() {
        let pose = &export.rig_se3_target[view_index];
        for (camera_index, camera) in view.obs.cameras.iter().enumerate() {
            let Some(correspondence) = camera else {
                continue;
            };
            let (Some(Some(model)), Some(cam_se3_rig)) =
                (models.get(camera_index), export.cam_se3_rig.get(camera_index))
            else {
                continue;
            };
            let pose_cam_target = *cam_se3_rig * *pose;
            for (point, observed) in correspondence
                .points_3d
                .iter()
                .zip(correspondence.points_2d.iter())
            {
                let point_cam = pose_cam_target * *point;
                let Some(projected) = model.project_point(&point_cam) else {
                    continue;
                };
                let error =
                    (projected.x - observed.x).hypot(projected.y - observed.y);
                global_errors.push(error);
                if let Some(camera_errors) = per_camera_errors.get_mut(camera_index) {
                    camera_errors.push(error);
                }
            }
        }
    }

    let rig_reproj = ReprojSummary::from_errors(&global_errors);
    let mut checks: Vec<QualityCheck> = Vec::new();
    let mut status = QualityStatus::Ok;

    let views_status = if views_used < 10 {
        QualityStatus::Fail
    } else if views_used < 20 {
        QualityStatus::Warn
    } else {
        QualityStatus::Ok
    };
    push_check(
        &mut checks,
        &mut status,
        "Число видов рига",
        views_status,
        format!("использовано видов рига: {views_used} (порог: <10 брак, <20 предупреждение)"),
    );

    let reproj_status = match &rig_reproj {
        Some(reproj) => {
            if reproj.p95 > 3.0 {
                QualityStatus::Fail
            } else if reproj.p95 > 1.0 {
                QualityStatus::Warn
            } else {
                QualityStatus::Ok
            }
        }
        None => QualityStatus::Fail,
    };
    let reproj_message = match &rig_reproj {
        Some(reproj) => format!(
            "p95={:.3} px, median={:.3} px, max={:.3} px (n={}, порог: >1.0 предупреждение, >3.0 брак)",
            reproj.p95, reproj.median, reproj.max, reproj.count
        ),
        None => "нет данных репроекции рига".to_owned(),
    };
    push_check(
        &mut checks,
        &mut status,
        "Репроекция рига (p95)",
        reproj_status,
        reproj_message,
    );

    let mut per_camera: Vec<CameraQualitySummary> = Vec::with_capacity(export.cameras.len());
    for (camera_index, camera) in export.cameras.iter().enumerate() {
        let camera_views = all_camera_views
            .get(camera_index)
            .map(|views| views.as_slice())
            .unwrap_or(&[]);
        let views = camera_views.len();
        let corners: usize = camera_views
            .iter()
            .map(|view| view.points_2d.len())
            .sum();
        let frame = metadata
            .and_then(|metadata| metadata.cameras.get(camera_index))
            .filter(|camera_meta| camera_meta.width > 0 && camera_meta.height > 0)
            .map(|camera_meta| (camera_meta.width as f64, camera_meta.height as f64));
        let intrinsics = &camera.intrinsics;
        let principal_point_in_frame = match frame {
            Some((width, height)) => {
                intrinsics.cx >= 0.0
                    && intrinsics.cx <= width
                    && intrinsics.cy >= 0.0
                    && intrinsics.cy <= height
            }
            None => true,
        };
        let (coverage_fraction, bbox_coverage_x, bbox_coverage_y, coverage_grid) = match frame {
            Some((width, height)) => coverage_stats(camera_views, width, height),
            None => (0.0, 0.0, 0.0, Vec::new()),
        };
        let camera_reproj = per_camera_errors
            .get(camera_index)
            .and_then(|errors| ReprojSummary::from_errors(errors));

        if let Some((width, height)) = frame {
            let principal_status = if principal_point_in_frame {
                QualityStatus::Ok
            } else {
                QualityStatus::Warn
            };
            push_check(
                &mut checks,
                &mut status,
                format!("Главная точка в кадре (камера {camera_index})"),
                principal_status,
                format!(
                    "cx={:.1}, cy={:.1}, кадр {}x{}",
                    intrinsics.cx, intrinsics.cy, width, height
                ),
            );
            let coverage_status = if coverage_fraction < 0.25 {
                QualityStatus::Fail
            } else if coverage_fraction < 0.50 {
                QualityStatus::Warn
            } else {
                QualityStatus::Ok
            };
            push_check(
                &mut checks,
                &mut status,
                format!("Покрытие кадра (камера {camera_index})"),
                coverage_status,
                format!(
                    "занято {:.1}% ячеек сетки {}x{} (bbox {:.1}% x {:.1}%)",
                    coverage_fraction * 100.0,
                    COVERAGE_GRID_COLS,
                    COVERAGE_GRID_ROWS,
                    bbox_coverage_x * 100.0,
                    bbox_coverage_y * 100.0
                ),
            );
        }

        per_camera.push(CameraQualitySummary {
            camera_index,
            views,
            corners,
            reproj: camera_reproj,
            fx: intrinsics.fx,
            fy: intrinsics.fy,
            cx: intrinsics.cx,
            cy: intrinsics.cy,
            principal_point_in_frame,
            coverage_fraction,
            bbox_coverage_x,
            bbox_coverage_y,
            coverage_grid,
        });
    }

    if let Some(holdout) = &holdout {
        let rig_p95 = rig_reproj
            .as_ref()
            .map(|summary| summary.p95)
            .unwrap_or(0.0);
        let (holdout_status, message) = match &holdout.reproj {
            Some(reproj) => {
                let holdout_status = if reproj.p95 > 3.0 {
                    QualityStatus::Fail
                } else if reproj.p95 > 1.5
                    || (rig_p95 > 0.0
                        && reproj.p95 > 2.0 * rig_p95
                        && reproj.p95 > 0.8)
                {
                    QualityStatus::Warn
                } else {
                    QualityStatus::Ok
                };
                (
                    holdout_status,
                    format!(
                        "p95={:.3} px (риг {:.3} px); train={}, holdout={}, оценено={} (порог: >1.5 пред., >3.0 брак)",
                        reproj.p95,
                        rig_p95,
                        holdout.train_views,
                        holdout.holdout_views,
                        holdout.evaluated_views
                    ),
                )
            }
            None => (
                QualityStatus::Warn,
                "нет данных репроекции на holdout".to_owned(),
            ),
        };
        push_check(
            &mut checks,
            &mut status,
            "Holdout-репроекция (p95)",
            holdout_status,
            message,
        );
    }

    if let Some(metrology) = &metrology {
        let bias_rel_pct = if metrology.nominal_step_mm > 0.0 {
            100.0 * metrology.step_bias_mm.abs() / metrology.nominal_step_mm
        } else {
            0.0
        };
        let metrology_status = if bias_rel_pct > 1.0 || metrology.step_rel_error_p95_pct > 5.0 {
            QualityStatus::Fail
        } else if bias_rel_pct > 0.3 || metrology.step_rel_error_p95_pct > 2.5 {
            QualityStatus::Warn
        } else {
            QualityStatus::Ok
        };
        push_check(
            &mut checks,
            &mut status,
            "Метрология: шаг доски",
            metrology_status,
            format!(
                "bias {:+.4} мм ({:.2}%), |ошибка| median {:.4} / p95 {:.4} мм ({:.2}%), \
                 плоскостность RMS {:.4} мм (номинал {:.3} мм, рёбер {}, порог bias: >0.3% пред., >1.0% брак)",
                metrology.step_bias_mm,
                bias_rel_pct,
                metrology.step_abs_error_median_mm,
                metrology.step_abs_error_p95_mm,
                metrology.step_rel_error_p95_pct,
                metrology.flatness_rms_median_mm,
                metrology.nominal_step_mm,
                metrology.edges_measured
            ),
        );
    }

    let baseline_mm = if export.cam_se3_rig.len() >= 2 {
        let first = export.cam_se3_rig[0].inverse().translation.vector;
        let second = export.cam_se3_rig[1].inverse().translation.vector;
        Some((first - second).norm())
    } else {
        None
    };

    CalibrationQualityReport {
        status,
        checks,
        samples_processed,
        samples_skipped_gap,
        samples_skipped_static,
        rig_views_used: views_used,
        dropped_tail_seconds,
        baseline_mm,
        rig_reproj,
        per_camera,
        holdout,
        metrology,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{
        SolverParams, calibrate_camera, calibrate_multiple_with_inrinsics,
    };
    use nalgebra::{Point2, Point3};
    use vision_calibration::core::{RigViewObs, NoMeta};
    use vision_calibration::rig_extrinsics::RigExtrinsicsExport;

    fn synthetic_export(baseline: f64, cx: f64, cy: f64) -> RigExtrinsicsExport {
        let yaml = format!(
            r#"kind: rig_extrinsics
schema_version: 1
cameras:
  - projection: {{type: pinhole}}
    distortion: {{type: brown_conrady5, k1: 0.0, k2: 0.0, k3: 0.0, p1: 0.0, p2: 0.0, iters: 8}}
    sensor: {{type: identity}}
    intrinsics: {{fx: 1000.0, fy: 1000.0, cx: {cx}, cy: {cy}}}
  - projection: {{type: pinhole}}
    distortion: {{type: brown_conrady5, k1: 0.0, k2: 0.0, k3: 0.0, p1: 0.0, p2: 0.0, iters: 8}}
    sensor: {{type: identity}}
    intrinsics: {{fx: 1000.0, fy: 1000.0, cx: {cx}, cy: {cy}}}
cam_se3_rig:
  - rotation: [0.0, 0.0, 0.0, 1.0]
    translation: [0.0, 0.0, 0.0]
  - rotation: [0.0, 0.0, 0.0, 1.0]
    translation: [-{baseline}, 0.0, 0.0]
rig_se3_target: []
mean_reproj_error: 0.0
per_cam_reproj_errors: [0.0, 0.0]
"#
        );
        serde_yml::from_str(&yaml).expect("синтетический экспорт")
    }

    fn board_grid(cols: usize, rows: usize, step_mm: f64) -> Vec<Point3<f64>> {
        let mut points = Vec::new();
        for row in 0..rows {
            for col in 0..cols {
                points.push(Point3::new(
                    col as f64 * step_mm,
                    row as f64 * step_mm,
                    0.0,
                ));
            }
        }
        points
    }

    /// Трёхкамерный риг: cam0 в начале координат, cam1 сдвинута по X на 80 мм,
    /// cam2 — на 160 мм и повёрнута вокруг Y. Фокусные и главные точки камер
    /// разные, чтобы тесты не опирались на одинаковые разрешения/интринсики.
    fn synthetic_three_camera_export() -> RigExtrinsicsExport {
        let yaml = r#"kind: rig_extrinsics
schema_version: 1
cameras:
  - projection: {type: pinhole}
    distortion: {type: brown_conrady5, k1: 0.0, k2: 0.0, k3: 0.0, p1: 0.0, p2: 0.0, iters: 8}
    sensor: {type: identity}
    intrinsics: {fx: 1000.0, fy: 1000.0, cx: 640.0, cy: 400.0}
  - projection: {type: pinhole}
    distortion: {type: brown_conrady5, k1: 0.0, k2: 0.0, k3: 0.0, p1: 0.0, p2: 0.0, iters: 8}
    sensor: {type: identity}
    intrinsics: {fx: 900.0, fy: 900.0, cx: 600.0, cy: 380.0}
  - projection: {type: pinhole}
    distortion: {type: brown_conrady5, k1: 0.0, k2: 0.0, k3: 0.0, p1: 0.0, p2: 0.0, iters: 8}
    sensor: {type: identity}
    intrinsics: {fx: 1100.0, fy: 1100.0, cx: 700.0, cy: 420.0}
cam_se3_rig:
  - rotation: [0.0, 0.0, 0.0, 1.0]
    translation: [0.0, 0.0, 0.0]
  - rotation: [0.0, 0.0, 0.0, 1.0]
    translation: [0.0, 0.0, 0.0]
  - rotation: [0.0, 0.0, 0.0, 1.0]
    translation: [0.0, 0.0, 0.0]
rig_se3_target: []
mean_reproj_error: 0.0
per_cam_reproj_errors: [0.0, 0.0, 0.0]
"#;
        let mut export: RigExtrinsicsExport =
            serde_yml::from_str(yaml).expect("синтетический трёхкамерный экспорт");
        export.cam_se3_rig[1] = Iso3::from_parts(
            Translation3::new(-80.0, 0.0, 0.0),
            UnitQuaternion::identity(),
        );
        let rotation = UnitQuaternion::from_euler_angles(0.0, 0.08, 0.0);
        let center = Vector3::new(160.0, 0.0, 0.0);
        export.cam_se3_rig[2] =
            Iso3::from_parts(Translation3::from(-(rotation * center)), rotation);
        export
    }

    /// Детерминированные позы доски для синтетической калибровки.
    fn calibration_poses(count: usize) -> Vec<Iso3> {
        (0..count)
            .map(|index| {
                let t = index as f64;
                Iso3::from_parts(
                    Translation3::new(
                        35.0 + 15.0 * (t * 0.37).sin(),
                        5.0 + 15.0 * (t * 0.53).cos(),
                        480.0 + 60.0 * (t * 0.31).sin(),
                    ),
                    UnitQuaternion::from_euler_angles(
                        0.22 * (t * 0.41).sin(),
                        0.22 * (t * 0.67).cos(),
                        0.18 * (t * 0.23).sin(),
                    ),
                )
            })
            .collect()
    }

    fn make_view(
        points_3d: &[Point3<f64>],
        points_2d: &[Point2<f64>],
    ) -> CorrespondenceView {
        CorrespondenceView::new(points_3d.to_vec(), points_2d.to_vec())
            .expect("валидный CorrespondenceView")
    }

    fn project_view_for(
        export: &RigExtrinsicsExport,
        pose: &Iso3,
        board: &[Point3<f64>],
        visible_cameras: &[usize],
    ) -> RigView<NoMeta> {
        let mut cameras = Vec::new();
        for (camera_index, camera) in export.cameras.iter().enumerate() {
            if !visible_cameras.contains(&camera_index) {
                cameras.push(None);
                continue;
            }
            let model = camera.build().expect("модель камеры");
            let pose_cam_target = export.cam_se3_rig[camera_index] * *pose;
            let mut pixels = Vec::with_capacity(board.len());
            for point in board {
                let point_cam = pose_cam_target * *point;
                let pixel = model
                    .project_point(&point_cam)
                    .expect("точка доски должна проецироваться");
                pixels.push(pixel);
            }
            cameras.push(Some(make_view(board, &pixels)));
        }
        RigView::new(RigViewObs::new(cameras), NoMeta)
    }

    fn project_view(
        export: &RigExtrinsicsExport,
        pose: &Iso3,
        board: &[Point3<f64>],
    ) -> RigView<NoMeta> {
        let visible_cameras: Vec<usize> = (0..export.cameras.len()).collect();
        project_view_for(export, pose, board, &visible_cameras)
    }

    fn camera_meta(index: usize, width: u32, height: u32) -> CalibratedCameraMeta {
        CalibratedCameraMeta {
            index,
            video_name: format!("cam{index}.avi"),
            width,
            height,
            fps: 30.0,
            start_time_in_seconds: 0.0,
        }
    }

    fn metadata(width: u32, height: u32) -> CalibrationMetadata {
        CalibrationMetadata {
            created_unix_sec: 0,
            target_summary: "ChArUco 11x8, square=20 mm, DICT_6X6_100".to_owned(),
            square_size_mm: 20.0,
            board_size_mm: Some([160.0, 220.0]),
            frame_step: 5,
            cameras: vec![camera_meta(0, width, height), camera_meta(1, width, height)],
        }
    }

    #[test]
    fn board_motion_detects_static_and_moved_board() {
        let board: Vec<Point3<f64>> = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(20.0, 0.0, 0.0),
            Point3::new(0.0, 20.0, 0.0),
            Point3::new(20.0, 20.0, 0.0),
        ];
        let base: Vec<Point2<f64>> = vec![
            Point2::new(100.0, 100.0),
            Point2::new(140.0, 100.0),
            Point2::new(100.0, 140.0),
            Point2::new(140.0, 140.0),
        ];
        let prev = make_view(&board, &base);
        let static_pixels: Vec<Point2<f64>> = base
            .iter()
            .map(|point| Point2::new(point.x + 0.3, point.y))
            .collect();
        let stat = make_view(&board, &static_pixels);
        let moved_pixels: Vec<Point2<f64>> = base
            .iter()
            .map(|point| Point2::new(point.x + 15.0, point.y))
            .collect();
        let moved = make_view(&board, &moved_pixels);

        let motion_static =
            board_motion_px(&[Some(prev.clone())], &[Some(stat)]);
        assert!(motion_static < 1.0, "статичная доска: {motion_static} px");
        let motion_moved = board_motion_px(&[Some(prev.clone())], &[Some(moved)]);
        assert!(motion_moved > 10.0, "сдвинутая доска: {motion_moved} px");

        let other_board = vec![
            Point3::new(200.0, 0.0, 0.0),
            Point3::new(220.0, 0.0, 0.0),
            Point3::new(200.0, 20.0, 0.0),
            Point3::new(220.0, 20.0, 0.0),
        ];
        let other = make_view(&other_board, &base);
        let motion_few = board_motion_px(&[Some(prev)], &[Some(other)]);
        assert!(motion_few.is_infinite(), "мало общих углов: {motion_few}");
    }

    #[test]
    fn board_metrology_synthetic_step_is_exact() {
        let export = synthetic_export(100.0, 640.0, 400.0);
        let board = board_grid(5, 4, 20.0);
        let poses = [
            Iso3::from_parts(
                Translation3::new(-40.0, -30.0, 500.0),
                UnitQuaternion::from_euler_angles(0.1, -0.15, 0.2),
            ),
            Iso3::from_parts(
                Translation3::new(-20.0, -10.0, 450.0),
                UnitQuaternion::from_euler_angles(-0.1, 0.1, -0.15),
            ),
        ];
        let views: Vec<RigView<NoMeta>> = poses
            .iter()
            .map(|pose| project_view(&export, pose, &board))
            .collect();
        let metrology = evaluate_board_metrology(&export, &views, 20.0, false)
            .expect("метрология должна посчитаться");
        assert!(metrology.edges_measured > 0);
        assert!(metrology.views_measured >= 1);
        assert!(
            metrology.step_bias_mm.abs() < 1e-4,
            "bias {}",
            metrology.step_bias_mm
        );
        assert!(
            metrology.step_abs_error_max_mm < 1e-4,
            "max {}",
            metrology.step_abs_error_max_mm
        );
        assert!(
            metrology.flatness_rms_p95_mm < 1e-4,
            "плоскостность {}",
            metrology.flatness_rms_p95_mm
        );
    }

    #[test]
    fn holdout_rig_reprojection_is_subpixel_on_synthetic_views() {
        let export = synthetic_export(100.0, 640.0, 400.0);
        let board = board_grid(5, 4, 20.0);
        let poses = [
            Iso3::from_parts(
                Translation3::new(10.0, -20.0, 450.0),
                UnitQuaternion::from_euler_angles(0.15, 0.1, -0.2),
            ),
            Iso3::from_parts(
                Translation3::new(-30.0, 10.0, 520.0),
                UnitQuaternion::from_euler_angles(-0.05, 0.2, 0.1),
            ),
        ];
        let holdout: Vec<RigView<NoMeta>> = poses
            .iter()
            .map(|pose| project_view(&export, pose, &board))
            .collect();
        let summary = evaluate_holdout_rig(&export, &holdout, 20)
            .expect("holdout должен посчитаться");
        assert_eq!(summary.train_views, 20);
        assert_eq!(summary.holdout_views, 2);
        assert_eq!(summary.evaluated_views, 2);
        let reproj = summary.reproj.expect("сводка репроекции");
        assert!(
            reproj.max < 1e-4,
            "максимальная ошибка holdout {} px",
            reproj.max
        );
    }

    /// 8.4: трёхкамерный риг калибруется по цепочке перекрытий, а метрология
    /// и holdout работают на видах (cam1, cam2) без cam0.
    #[test]
    fn three_camera_rig_calibration_metrology_and_holdout() {
        let ground_truth = synthetic_three_camera_export();
        let board = board_grid(5, 4, 20.0);
        let poses = calibration_poses(23);
        let mut rig_views: Vec<RigView<NoMeta>> = Vec::with_capacity(poses.len());
        for (index, pose) in poses.iter().enumerate() {
            let visible: &[usize] = match index {
                // В калибровке вообще нет прямого перекрытия cam0 и cam2 —
                // только цепочка (0, 1) и (1, 2) (8.4).
                0..=8 => &[0, 1],
                9..=17 => &[1, 2],
                18 => &[0, 1, 2],
                19 => &[1, 2],
                20 => &[0, 1],
                21 => &[1, 2],
                _ => &[0, 1, 2],
            };
            rig_views.push(project_view_for(&ground_truth, pose, &board, visible));
        }
        let calibration_views = &rig_views[..18];
        let holdout_views = &rig_views[18..];

        // Интринсики каждой камеры получаем тем же путём, что и в пайплайне,
        // из её собственных наблюдений.
        let intrinsics = (0..3)
            .map(|camera| {
                let camera_views: Vec<CorrespondenceView> = calibration_views
                    .iter()
                    .filter_map(|view| view.obs.cameras[camera].clone())
                    .collect();
                calibrate_camera(camera_views, &SolverParams::default())
                    .expect("камера должна откалиброваться")
            })
            .collect::<Vec<_>>();

        let export = calibrate_multiple_with_inrinsics(calibration_views.to_vec(), intrinsics)
            .expect("трёхкамерный риг должен калиброваться");
        assert_eq!(export.cameras.len(), 3);
        assert!(
            export.mean_reproj_error < 1e-2,
            "mean_reproj_error = {} px",
            export.mean_reproj_error
        );

        // Метрология только по видам (cam1, cam2) без cam0.
        let views_without_cam0: Vec<RigView<NoMeta>> = calibration_views
            .iter()
            .filter(|view| view.obs.cameras[0].is_none())
            .cloned()
            .collect();
        assert_eq!(views_without_cam0.len(), 9);
        let metrology = evaluate_board_metrology(&export, &views_without_cam0, 20.0, false)
            .expect("метрология без cam0 должна посчитаться");
        assert!(metrology.views_measured >= 1);
        assert!(
            metrology.step_abs_error_max_mm < 1e-3,
            "максимальная ошибка шага {} мм",
            metrology.step_abs_error_max_mm
        );

        // Holdout содержит и трёхкамерный вид, и виды без cam0.
        assert!(
            holdout_views.iter().any(|view| {
                view.obs.cameras[0].is_none()
                    && view.obs.cameras[1].is_some()
                    && view.obs.cameras[2].is_some()
            }),
            "в holdout должен быть вид (cam1, cam2) без cam0"
        );
        assert!(
            holdout_views
                .iter()
                .any(|view| view.obs.cameras.iter().all(|camera| camera.is_some())),
            "в holdout должен быть трёхкамерный вид"
        );
        let holdout = evaluate_holdout_rig(&export, holdout_views, calibration_views.len())
            .expect("holdout должен посчитаться");
        assert_eq!(holdout.evaluated_views, holdout_views.len());
        let reproj = holdout.reproj.expect("сводка репроекции holdout");
        assert!(
            reproj.max < 1e-3,
            "максимальная ошибка holdout {} px",
            reproj.max
        );
    }

    fn quality_fixture(
        metadata: CalibrationMetadata,
        noisy_px: f64,
    ) -> CalibrationQualityReport {
        let mut export = synthetic_export(100.0, 640.0, 400.0);
        let mut board = Vec::new();
        for row in 0..6 {
            for col in 0..8 {
                let px = (col as f64 + 0.5) * 1280.0 / 8.0;
                let py = (row as f64 + 0.5) * 800.0 / 6.0;
                board.push(Point3::new(px - 640.0, py - 400.0, 0.0));
            }
        }
        let pose = Iso3::from_parts(
            Translation3::new(0.0, 0.0, 1000.0),
            UnitQuaternion::identity(),
        );
        let views_count = 25usize;
        let mut rig_views = Vec::with_capacity(views_count);
        for _ in 0..views_count {
            let mut view = project_view(&export, &pose, &board);
            export.rig_se3_target.push(pose);
            if noisy_px != 0.0 {
                for correspondence in view.obs.cameras.iter_mut().flatten() {
                    for pixel in &mut correspondence.points_2d {
                        pixel.x += noisy_px;
                        pixel.y += noisy_px;
                    }
                }
            }
            rig_views.push(view);
        }
        let all_camera_views: Vec<Vec<CorrespondenceView>> = (0..2)
            .map(|camera| {
                rig_views
                    .iter()
                    .filter_map(|view| view.obs.cameras[camera].clone())
                    .collect()
            })
            .collect();

        evaluate_calibration_quality(
            &export,
            &rig_views,
            &all_camera_views,
            Some(&metadata),
            30,
            1,
            0,
            vec![0.0, 0.0],
            None,
            None,
        )
    }

    fn cover_views(width: f64, height: f64) -> Vec<CorrespondenceView> {
        let mut pixels = Vec::new();
        for row in 0..6 {
            for col in 0..8 {
                pixels.push(Point2::new(
                    (col as f64 + 0.5) * width / 8.0,
                    (row as f64 + 0.5) * height / 6.0,
                ));
            }
        }
        let points_3d: Vec<Point3<f64>> = pixels
            .iter()
            .map(|pixel| Point3::new(pixel.x, pixel.y, 0.0))
            .collect();
        vec![make_view(&points_3d, &pixels)]
    }

    #[test]
    fn quality_report_ok_warn_fail() {
        let ok = quality_fixture(metadata(1280, 800), 0.0);
        assert_eq!(ok.status, QualityStatus::Ok, "{}", ok.format_cli_summary());
        assert!(ok.baseline_mm.is_some_and(|baseline| (baseline - 100.0).abs() < 1e-6));
        assert_eq!(ok.per_camera.len(), 2);
        assert!(ok.per_camera[0].principal_point_in_frame);
        assert!(ok.per_camera[0].coverage_fraction >= 0.5);

        // Метаданные с кадром 600x400: cx=640 вне кадра -> Warn, покрытие
        // пересчитывается по отдельному набору точек, чтобы не получить Fail.
        let mut warn_export = synthetic_export(100.0, 640.0, 400.0);
        let pose = Iso3::from_parts(
            Translation3::new(0.0, 0.0, 1000.0),
            UnitQuaternion::identity(),
        );
        let board: Vec<Point3<f64>> = (0..48)
            .map(|index| Point3::new(index as f64, 0.0, 0.0))
            .collect();
        let mut rig_views = Vec::new();
        for _ in 0..25 {
            rig_views.push(project_view(&warn_export, &pose, &board));
            warn_export.rig_se3_target.push(pose);
        }
        let cover = cover_views(600.0, 400.0);
        let all_camera_views = vec![cover.clone(), cover];
        let warn = evaluate_calibration_quality(
            &warn_export,
            &rig_views,
            &all_camera_views,
            Some(&metadata(600, 400)),
            30,
            1,
            0,
            vec![0.0, 0.0],
            None,
            None,
        );
        assert_eq!(warn.status, QualityStatus::Warn, "{}", warn.format_cli_summary());
        assert!(!warn.per_camera[0].principal_point_in_frame);

        let fail = quality_fixture(metadata(1280, 800), 5.0);
        assert_eq!(fail.status, QualityStatus::Fail, "{}", fail.format_cli_summary());
        let fail_p95 = fail.rig_reproj.as_ref().expect("p95").p95;
        assert!(fail_p95 > 3.0, "p95 {}", fail_p95);
    }

    #[test]
    fn bundle_yaml_roundtrip_and_bare_export_load() {
        use crate::calibration::{
            load_calibration_bundle, load_calibration_from_yaml, save_calibration_bundle,
        };

        let export = synthetic_export(100.0, 640.0, 400.0);
        let quality = quality_fixture(metadata(1280, 800), 0.0);
        let bundle = CalibrationBundle {
            export: export.clone(),
            metadata: Some(metadata(1280, 800)),
            quality: Some(quality),
        };
        let dir = std::env::temp_dir().join(format!(
            "forma_veridica_bundle_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("временный каталог");
        let bundle_path = dir.join("bundle.yaml");
        save_calibration_bundle(&bundle_path, &bundle).expect("сохранение bundle");
        let loaded = load_calibration_bundle(&bundle_path).expect("загрузка bundle");
        assert_eq!(loaded.metadata.as_ref().map(|m| m.cameras.len()), Some(2));
        assert_eq!(
            loaded.metadata.as_ref().map(|m| m.square_size_mm),
            Some(20.0)
        );
        let loaded_quality = loaded.quality.as_ref().expect("отчёт о качестве");
        assert_eq!(loaded_quality.status, QualityStatus::Ok);
        assert_eq!(loaded_quality.rig_views_used, 25);
        assert!(loaded.export.diagnostics.per_feature_residuals.target.is_empty());
        assert!(loaded.export.diagnostics.image_manifest.is_none());

        // Голый RigExtrinsicsExport должен загружаться как bundle без паспорта.
        let bare_path = dir.join("bare.yaml");
        let yaml = serde_yml::to_string(&export).expect("YAML экспорта");
        std::fs::write(&bare_path, yaml).expect("запись голого экспорта");
        let bare = load_calibration_bundle(&bare_path).expect("загрузка голого экспорта");
        assert!(bare.metadata.is_none());
        assert!(bare.quality.is_none());
        assert_eq!(bare.export.cameras.len(), 2);
        load_calibration_from_yaml(&bare_path).expect("старый загрузчик");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bundle_rejects_scheimpflug_sensor() {
        use crate::calibration::load_calibration_bundle;

        let yaml = r#"export:
  kind: rig_extrinsics
  schema_version: 1
  cameras:
    - projection:
        type: pinhole
      distortion:
        type: brown_conrady5
        k1: 0.0
        k2: 0.0
        k3: 0.0
        p1: 0.0
        p2: 0.0
        iters: 8
      sensor:
        type: scheimpflug
        tilt_x: 0.05
        tilt_y: 0.0
      intrinsics:
        fx: 1000.0
        fy: 1000.0
        cx: 640.0
        cy: 400.0
  cam_se3_rig:
    - rotation: [0.0, 0.0, 0.0, 1.0]
      translation: [0.0, 0.0, 0.0]
  rig_se3_target: []
  mean_reproj_error: 0.0
  per_cam_reproj_errors: [0.0]
metadata:
  created_unix_sec: 0
  target_summary: test
  square_size_mm: 20.0
  frame_step: 5
  cameras: []
"#;
        let dir = std::env::temp_dir().join(format!(
            "forma_veridica_bundle_scheimpflug_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("временный каталог");
        let path = dir.join("bundle.yaml");
        std::fs::write(&path, yaml).expect("запись YAML");
        let err = load_calibration_bundle(&path)
            .expect_err("Scheimpflug в bundle должен отклоняться");
        assert!(err.to_string().contains("Scheimpflug"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rig_pair_geometry_computes_baseline_and_vergence() {
        let mut export = synthetic_export(100.0, 640.0, 400.0);
        // Камера 0 в начале координат, смотрит по +Z.
        // Камера 1 в точке (100, 0, 0) в СК рига, повёрнута на 30° вокруг Y к оси камеры 0.
        let rot_rig_cam1 = Rotation3::from_axis_angle(&Vector3::y_axis(), (-30.0f64).to_radians());
        let pose_rig_cam1 = Iso3::from_parts(
            Translation3::new(100.0, 0.0, 0.0),
            UnitQuaternion::from_rotation_matrix(&rot_rig_cam1),
        );
        export.cam_se3_rig[0] = Iso3::identity();
        export.cam_se3_rig[1] = pose_rig_cam1.inverse();

        let pairs = compute_rig_pair_geometries(&export);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].cam_a, 0);
        assert_eq!(pairs[0].cam_b, 1);
        assert!((pairs[0].baseline_mm - 100.0).abs() < 1e-6);
        assert!((pairs[0].vergence_deg - 30.0).abs() < 1e-6);
    }

    #[test]
    fn coverage_grid_counts_cells_and_ignores_oob_and_nan() {
        let view = make_view(
            &vec![Point3::origin(); 4],
            &[
                Point2::new(10.0, 10.0),      // ячейка (0, 0)
                Point2::new(20.0, 15.0),      // ячейка (0, 0)
                Point2::new(799.0, 599.0),    // ячейка (7, 5)
                Point2::new(f64::NAN, 10.0),  // игнорируется
            ],
        );
        let (frac, _, _, grid) = coverage_stats(&[view], 800.0, 600.0);
        assert_eq!(grid.len(), COVERAGE_GRID_COLS * COVERAGE_GRID_ROWS);
        assert_eq!(grid[0], 2);
        assert_eq!(grid[COVERAGE_GRID_COLS * COVERAGE_GRID_ROWS - 1], 1);
        assert!((frac - 2.0 / 48.0).abs() < 1e-9);
    }
}
