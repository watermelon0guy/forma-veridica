use log::{debug, trace, warn};
use nalgebra::{DMatrix, Matrix3, Matrix3x4, Point2, Point3, SVD, Vector3};
use sift::KeyPoint;
use std::collections::HashMap;
use std::path::Path;
use vision_calibration::core::{CameraParams, DistortionParams, Iso3};
use vision_calibration::rig_extrinsics::RigExtrinsicsExport;

#[derive(Debug, Clone)]
pub struct PointContainer {
    pub p: Point3<f64>,
    pub color: Option<(u8, u8, u8)>, // RGB цвет точки
    pub track_id: Option<usize>,     // ID для отслеживания точки во времени
    /// Уверенность в 3D-положении ∈ (0, 1] из ковариации триангуляции `H⁻¹` и невязки (13.3).
    pub confidence: f32,
    /// Физическая 1σ неопределённость 3D-положения по худшей оси (обычно глубина), мм (13.3).
    pub sigma_3d_mm: Option<f32>,
}

impl PointContainer {
    pub fn new(p: Point3<f64>, confidence: f32) -> Self {
        Self {
            p,
            color: None,
            track_id: None,
            confidence,
            sigma_3d_mm: None,
        }
    }

    pub fn with_uncertainty(mut self, sigma_3d_mm: Option<f32>) -> Self {
        self.sigma_3d_mm = sigma_3d_mm;
        self
    }
}

/// Структура для хранения облака точек
#[derive(Debug, Clone)]
pub struct PointCloud {
    pub points: Vec<PointContainer>,
    pub timestamp: usize, // Временная метка кадра
}

/// Собирает проекционные матрицы P_i = K_i · [R_i | t_i] для всех камер.
pub fn build_projection_matrices(export: &RigExtrinsicsExport) -> Vec<Matrix3x4<f64>> {
    let n = export.cameras.len();
    let mut projections: Vec<Matrix3x4<f64>> = Vec::with_capacity(n);

    for i in 0..n {
        if i == 0 && export.cam_se3_rig[0] != Iso3::identity() {
            warn!(
                "Первая камера должна быть референсной, \
                 но её rig->camera transform не identity"
            );
        }

        let k = export.cameras[i].intrinsics.k_matrix();
        let rt: Matrix3x4<f64> = export.cam_se3_rig[i]
            .to_homogeneous()
            .fixed_view::<3, 4>(0, 0)
            .into_owned();
        projections.push(k * rt);
    }

    projections
}

/// Вычисляет фундаментальную матрицу F из калибровки двух камер.
/// F = K1^{-T} * [t]_x * R * K0^{-1}
pub fn compute_fundamental_matrix(export: &RigExtrinsicsExport) -> Matrix3<f64> {
    assert!(
        export.cameras.len() == 2,
        "Фундаментальная матрица определена только для 2 камер"
    );
    let k0 = export.cameras[0].intrinsics.k_matrix();
    let k1 = export.cameras[1].intrinsics.k_matrix();

    // cam_se3_rig[i] = T_Ci_R (rig -> camera_i)
    // T_C1_C0 = T_C1_R * T_R_C0 = cam_se3_rig[1] * cam_se3_rig[0]^{-1}
    let t_c1_c0 = &export.cam_se3_rig[1] * export.cam_se3_rig[0].inverse();

    let r = t_c1_c0.rotation.to_rotation_matrix().into_inner();
    let t = t_c1_c0.translation.vector;

    // Матрица векторного произведения [t]_x
    let t_x = Matrix3::new(0.0, -t.z, t.y, t.z, 0.0, -t.x, -t.y, t.x, 0.0);

    let k0_inv = k0.try_inverse().expect("K0 не обратима");
    let k1_inv_t = k1.try_inverse().expect("K1 не обратима").transpose();

    k1_inv_t * t_x * r * k0_inv
}

/// Расстояние от точки p1 до эпиполярной линии, соответствующей точке p0.
pub fn epipolar_distance(f: &Matrix3<f64>, p0: &Point2<f64>, p1: &Point2<f64>) -> f64 {
    let x0 = Vector3::new(p0.x, p0.y, 1.0);
    let x1 = Vector3::new(p1.x, p1.y, 1.0);
    let l = f * x0;
    let numerator = x1.dot(&l).abs();
    let denominator = (l[0] * l[0] + l[1] * l[1]).sqrt();
    if denominator < 1e-12 {
        return f64::INFINITY;
    }
    numerator / denominator
}

/// Симметричная ошибка Sampson: общий знаменатель для обеих эпиполярных
/// линий пары, поэтому не зависит от того, какую камеру считаем опорной.
pub fn sampson_distance(f: &Matrix3<f64>, p0: &Point2<f64>, p1: &Point2<f64>) -> f64 {
    let x0 = Vector3::new(p0.x, p0.y, 1.0);
    let x1 = Vector3::new(p1.x, p1.y, 1.0);
    let fx0 = f * x0;
    let ftx1 = f.transpose() * x1;
    let denom_sq = fx0[0] * fx0[0]
        + fx0[1] * fx0[1]
        + ftx1[0] * ftx1[0]
        + ftx1[1] * ftx1[1];
    if denom_sq < 1e-24 {
        return f64::INFINITY;
    }
    x1.dot(&fx0).abs() / denom_sq.sqrt()
}

/// Фильтрует соответствия по эпиполярному ограничению.
/// Оставляет только те пары, где точка камеры 1 лежит вблизи эпиполярной линии.
/// ВАЖНО: точки должны быть неискажёнными (undistorted) —
/// фундаментальная матрица строится из pinhole-модели без учёта дисторсии.
///
/// Возвращает (отфильтрованные_точки, индексы_прошедших).
pub fn filter_matches_by_epipolar(
    points_2d: &[Vec<Point2<f64>>],
    export: &RigExtrinsicsExport,
    threshold_px: f64,
) -> (Vec<Vec<Point2<f64>>>, Vec<usize>) {
    let (filtered, good_indices, _) =
        filter_matches_by_epipolar_with_residuals(points_2d, export, threshold_px);
    (filtered, good_indices)
}

/// Сырые эпиполярные невязки всех пар до гейта (для метрик §0).
pub fn compute_epipolar_residuals(
    points_2d: &[Vec<Point2<f64>>],
    export: &RigExtrinsicsExport,
) -> Vec<f64> {
    assert_eq!(
        points_2d.len(),
        2,
        "Эпиполярная фильтрация поддерживает ровно 2 камеры"
    );
    assert_eq!(
        points_2d[0].len(),
        points_2d[1].len(),
        "Количество точек должно совпадать для обеих камер"
    );

    let f = compute_fundamental_matrix(export);
    let num_points = points_2d[0].len();
    (0..num_points)
        .map(|i| sampson_distance(&f, &points_2d[0][i], &points_2d[1][i]))
        .collect()
}

/// Фильтрация по эпиполярному гейту с возвратом сырых невязок до гейта.
pub fn filter_matches_by_epipolar_with_residuals(
    points_2d: &[Vec<Point2<f64>>],
    export: &RigExtrinsicsExport,
    threshold_px: f64,
) -> (Vec<Vec<Point2<f64>>>, Vec<usize>, Vec<f64>) {
    let residuals = compute_epipolar_residuals(points_2d, export);
    let num_points = residuals.len();
    let mut good_indices: Vec<usize> = Vec::new();
    for (i, &d) in residuals.iter().enumerate() {
        if d < threshold_px {
            good_indices.push(i);
        }
    }

    trace!(
        "Эпиполярная фильтрация: {} из {} соответствий прошли порог {:.1} px",
        good_indices.len(),
        num_points,
        threshold_px
    );

    let filtered = points_2d
        .iter()
        .map(|cam_points| good_indices.iter().map(|&i| cam_points[i]).collect())
        .collect();

    (filtered, good_indices, residuals)
}

/// Убирает дисторсию: пиксельные координаты → неискажённые пиксельные.
/// Обратный ход: K⁻¹ → undistort → K (без дисторсии).
pub fn undistort_points(
    points_px: &[Point2<f64>], // N искажённых пикселей
    camera: &CameraParams,
) -> Vec<Point2<f64>> {
    // N неискажённых пикселей
    let k = camera.intrinsics.k_matrix();
    let model = camera
        .build()
        .expect("невалидная модель камеры при снятии дисторсии");
    points_px
        .iter()
        .map(|px| {
            let ray = model.backproject_pixel(px);
            // Для pinhole ray.direction = (x_norm, y_norm, 1.0);
            // point_at_unit_depth() корректно нормализует по z и для других моделей.
            let p = ray.point_at_unit_depth().unwrap_or(ray.direction);
            let pixel = k * p;
            Point2::new(pixel.x / pixel.z, pixel.y / pixel.z)
        })
        .collect()
}

pub fn triangulate_points_multiple(
    points_2d: &[Vec<Point2<f64>>],
    camera_params: &RigExtrinsicsExport,
) -> Result<(Vec<PointContainer>, Vec<bool>), Box<dyn std::error::Error>> {
    if points_2d.len() < 2 || camera_params.cameras.len() < 2 {
        return Err("Требуется минимум 2 камеры для триангуляции".into());
    }
    if points_2d.len() != camera_params.cameras.len() {
        return Err("Количество списков точек должно совпадать с количеством камер".into());
    }
    crate::calibration::validate_pinhole_export(camera_params)?;

    let num_points = points_2d[0].len();
    if !points_2d.iter().all(|pts| pts.len() == num_points) {
        return Err("Списки 2D-точек разных камер имеют разную длину".into());
    }
    trace!("Количество точек для триангуляции: {}", num_points);

    let projections = build_projection_matrices(camera_params);

    // Диагностика: логируем параметры камер
    for (i, cam) in camera_params.cameras.iter().enumerate() {
        let k = cam.intrinsics.k_matrix();
        let iso = camera_params.cam_se3_rig[i];
        match &cam.distortion {
            DistortionParams::BrownConrady5 { params } => trace!(
                "Камера {i}: fx={:.1} fy={:.1} cx={:.1} cy={:.1} dist=({:.4},{:.4},{:.4},{:.4},{:.4})",
                k[(0, 0)],
                k[(1, 1)],
                k[(0, 2)],
                k[(1, 2)],
                params.k1,
                params.k2,
                params.k3,
                params.p1,
                params.p2
            ),
            other => trace!(
                "Камера {i}: fx={:.1} fy={:.1} cx={:.1} cy={:.1} dist={other:?}",
                k[(0, 0)],
                k[(1, 1)],
                k[(0, 2)],
                k[(1, 2)],
            ),
        }
        trace!(
            "  rig->cam: t=({:.3},{:.3},{:.3}) R_angle={:.1}°",
            iso.translation.x,
            iso.translation.y,
            iso.translation.z,
            iso.rotation.angle().to_degrees()
        );
        trace!(
            "  R matrix: [{:.3},{:.3},{:.3}; {:.3},{:.3},{:.3}; {:.3},{:.3},{:.3}]",
            iso.rotation.to_rotation_matrix()[(0, 0)],
            iso.rotation.to_rotation_matrix()[(0, 1)],
            iso.rotation.to_rotation_matrix()[(0, 2)],
            iso.rotation.to_rotation_matrix()[(1, 0)],
            iso.rotation.to_rotation_matrix()[(1, 1)],
            iso.rotation.to_rotation_matrix()[(1, 2)],
            iso.rotation.to_rotation_matrix()[(2, 0)],
            iso.rotation.to_rotation_matrix()[(2, 1)],
            iso.rotation.to_rotation_matrix()[(2, 2)],
        );
    }

    // Центры камер в системе рига: C_i = (T_C_R)^{-1} · origin
    let centers: Vec<Vector3<f64>> = camera_params
        .cam_se3_rig
        .iter()
        .map(|iso| iso.inverse().translation.vector)
        .collect();

    let (points_3d, binary_mask) = triangulate_points(
        points_2d,
        &projections,
        camera_params,
        &centers,
        MIN_PARALLAX_ANGLE_DEG,
    );

    // Статистика по confidence
    let num_bad = points_3d.iter().filter(|p| p.confidence < 0.25).count();
    trace!(
        "Триангулировано {} точек, из них {} с низкой уверенностью (< 0.25)",
        points_3d.len(),
        num_bad
    );

    Ok((points_3d, binary_mask))
}

/// Нижний пол шума 2D-измерения в пикселях для оценки 3D-ковариации (13.3):
/// даже при случайно нулевой невязке точка с малым параллаксом имеет конечную
/// субпиксельную ошибку детектора и большую неопределённость по глубине.
const SIGMA_PX_FLOOR: f64 = 0.25;

/// Масштаб перевода нормированной 3D-неопределённости (в долях локального
/// проекционного размера пикселя) в `confidence = 1 / (1 + err / SCALE)`:
/// `confidence = 0.5` при 1σ 3D-ошибке, равной 5 локальным «пикселям в мм».
const UNCERTAINTY_HALF_CONF_FOOTPRINTS: f64 = 5.0;

/// Вычисляет 1σ неопределённость 3D-положения по худшей оси `σ_3d` (в единицах
/// сцены / мм) и масштабно-инвариантный `confidence ∈ [0, 1]` (13.3).
///
/// Из точной информационной матрицы Гаусса–Ньютона `H = Σ J_i^T J_i` в точке `x`
/// ковариация положения равна `Cov(X) = σ_px² · H⁻¹`, откуда 1σ по худшей оси
/// (обычно вдоль лучей взгляда) — `σ_3d = σ_px / √λ_min(H)`.
/// Для `confidence` делим `σ_3d` на средний размер пикселя в мм на глубине точки
/// (`mean(Z_i / f_i)`), поэтому порог `min_confidence` работает одинаково и на
/// микросцене (`exp_5`, 0.034 мм/px), и на крупном стенде (`exp_2`, 0.17 мм/px).
fn position_uncertainty_and_confidence(
    x: &Vector3<f64>,
    projections: &[Matrix3x4<f64>],
    focal_lengths: &[f64],
    rms_reproj_px: f64,
) -> (Option<f32>, f32) {
    let mut h = Matrix3::<f64>::zeros();
    let mut footprint_sum = 0.0f64;
    let mut valid_cams = 0usize;

    for (p, &f) in projections.iter().zip(focal_lengths.iter()) {
        let qx = p[(0, 0)] * x.x + p[(0, 1)] * x.y + p[(0, 2)] * x.z + p[(0, 3)];
        let qy = p[(1, 0)] * x.x + p[(1, 1)] * x.y + p[(1, 2)] * x.z + p[(1, 3)];
        let qz = p[(2, 0)] * x.x + p[(2, 1)] * x.y + p[(2, 2)] * x.z + p[(2, 3)];
        if !qz.is_finite() || qz <= 1e-12 {
            return (None, 0.0);
        }
        let inv_z = 1.0 / qz;
        let inv_z2 = inv_z * inv_z;
        let ju = Vector3::new(
            (p[(0, 0)] * qz - qx * p[(2, 0)]) * inv_z2,
            (p[(0, 1)] * qz - qx * p[(2, 1)]) * inv_z2,
            (p[(0, 2)] * qz - qx * p[(2, 2)]) * inv_z2,
        );
        let jv = Vector3::new(
            (p[(1, 0)] * qz - qy * p[(2, 0)]) * inv_z2,
            (p[(1, 1)] * qz - qy * p[(2, 1)]) * inv_z2,
            (p[(1, 2)] * qz - qy * p[(2, 2)]) * inv_z2,
        );
        h += ju * ju.transpose() + jv * jv.transpose();
        if f.is_finite() && f > 1e-9 {
            footprint_sum += qz / f;
            valid_cams += 1;
        }
    }

    let eig = h.symmetric_eigen();
    let lambda_min = eig.eigenvalues.min();
    if !lambda_min.is_finite() || lambda_min <= 1e-18 || valid_cams == 0 {
        return (None, 0.0);
    }

    let sigma_px = rms_reproj_px.hypot(SIGMA_PX_FLOOR);
    let sigma_3d = sigma_px / lambda_min.sqrt();
    if !sigma_3d.is_finite() {
        return (None, 0.0);
    }

    let footprint = (footprint_sum / valid_cams as f64).max(1e-12);
    let norm_err = sigma_3d / footprint;
    let confidence = (1.0 / (1.0 + norm_err / UNCERTAINTY_HALF_CONF_FOOTPRINTS)) as f32;
    (Some(sigma_3d as f32), confidence.clamp(0.0, 1.0))
}

// ХАРДКОД (13.2): порог угла триангуляции в градусах; по плану переедет в конфиг.
// Для рига exp_2 (встречные камеры, B≈1.4 м, узкий FOV) честные точки имеют
// угол >= ~8.6°, порог отсекает только пересечения ложных матчей
const MIN_PARALLAX_ANGLE_DEG: f64 = 2.0;

/// Проверяет, что угол между лучами «камера → точка» не меньше порога.
/// Лучи почти параллельны => ошибка глубины ~ 1/sin(θ) => глубина — лотерея.
/// Точка в центре камеры (луч нулевой длины) — тоже отбраковка.
fn has_min_parallax(point: &Point3<f64>, centers: &[Vector3<f64>], min_angle_deg: f64) -> bool {
    let cos_min = min_angle_deg.to_radians().cos();
    let v_ref = point.coords - centers[0];
    let d_ref = v_ref.norm();
    if d_ref <= 1e-9 {
        return false;
    }
    for center in &centers[1..] {
        let v = point.coords - center;
        let d = v.norm();
        if d <= 1e-9 {
            return false;
        }
        if v_ref.dot(&v) / (d_ref * d) > cos_min {
            return false;
        }
    }
    true
}

/// Суммарная квадратичная ошибка репроекции в пикселях (и проверка cheirality).
fn reprojection_cost_sq(
    x: &Vector3<f64>,
    projections: &[Matrix3x4<f64>],
    obs: &[Point2<f64>],
) -> Option<f64> {
    let mut cost = 0.0;
    for (p, o) in projections.iter().zip(obs.iter()) {
        let qx = p[(0, 0)] * x.x + p[(0, 1)] * x.y + p[(0, 2)] * x.z + p[(0, 3)];
        let qy = p[(1, 0)] * x.x + p[(1, 1)] * x.y + p[(1, 2)] * x.z + p[(1, 3)];
        let qz = p[(2, 0)] * x.x + p[(2, 1)] * x.y + p[(2, 2)] * x.z + p[(2, 3)];
        if !qz.is_finite() || qz <= 1e-12 {
            return None;
        }
        let du = qx / qz - o.x;
        let dv = qy / qz - o.y;
        cost += du * du + dv * dv;
    }
    cost.is_finite().then_some(cost)
}

/// Нелинейное уточнение 3D-точки методом Левенберга–Марквардта (13.4):
/// минимизирует геометрическую ошибку репроекции Σ ||π(P_i X) - u_i||² в пикселях,
/// сохраняя cheirality на каждом принятом шаге.
fn refine_triangulated_point(
    x_init: Vector3<f64>,
    projections: &[Matrix3x4<f64>],
    obs: &[Point2<f64>],
    world_scale: f64,
) -> Vector3<f64> {
    let Some(mut cost) = reprojection_cost_sq(&x_init, projections, obs) else {
        return x_init;
    };
    let mut x = x_init;
    let mut lambda = 1e-6_f64;
    let step_tol = 1e-10 * world_scale.max(1.0);

    for _ in 0..8 {
        let mut h = Matrix3::<f64>::zeros();
        let mut g = Vector3::<f64>::zeros();

        for (p, o) in projections.iter().zip(obs.iter()) {
            let qx = p[(0, 0)] * x.x + p[(0, 1)] * x.y + p[(0, 2)] * x.z + p[(0, 3)];
            let qy = p[(1, 0)] * x.x + p[(1, 1)] * x.y + p[(1, 2)] * x.z + p[(1, 3)];
            let qz = p[(2, 0)] * x.x + p[(2, 1)] * x.y + p[(2, 2)] * x.z + p[(2, 3)];
            if qz <= 1e-12 {
                return x;
            }
            let inv_z = 1.0 / qz;
            let inv_z2 = inv_z * inv_z;
            let du = qx * inv_z - o.x;
            let dv = qy * inv_z - o.y;

            let ju = Vector3::new(
                (p[(0, 0)] * qz - qx * p[(2, 0)]) * inv_z2,
                (p[(0, 1)] * qz - qx * p[(2, 1)]) * inv_z2,
                (p[(0, 2)] * qz - qx * p[(2, 2)]) * inv_z2,
            );
            let jv = Vector3::new(
                (p[(1, 0)] * qz - qy * p[(2, 0)]) * inv_z2,
                (p[(1, 1)] * qz - qy * p[(2, 1)]) * inv_z2,
                (p[(1, 2)] * qz - qy * p[(2, 2)]) * inv_z2,
            );

            h += ju * ju.transpose() + jv * jv.transpose();
            g += ju * du + jv * dv;
        }

        let mut accepted = false;
        for _ in 0..6 {
            let mut h_damped = h;
            for d in 0..3 {
                h_damped[(d, d)] += lambda * h[(d, d)].abs().max(1e-12);
            }
            let Some(delta) = h_damped.lu().solve(&(-g)) else {
                lambda *= 10.0;
                continue;
            };
            if !delta.iter().all(|v| v.is_finite()) {
                lambda *= 10.0;
                continue;
            }
            let cand = x + delta;
            if let Some(cand_cost) = reprojection_cost_sq(&cand, projections, obs)
                && cand_cost < cost
            {
                let improvement = cost - cand_cost;
                x = cand;
                cost = cand_cost;
                lambda = (lambda * 0.3).max(1e-12);
                accepted = true;
                if delta.norm() < step_tol || improvement < 1e-14 {
                    return x;
                }
                break;
            }
            lambda *= 10.0;
            if lambda > 1e12 {
                return x;
            }
        }
        if !accepted {
            break;
        }
    }

    x
}

/// Нормализованный DLT + нелинейное уточнение (13.4).
///
/// Для DLT пиксели переводятся в нормализованные координаты лучей `K⁻¹ [u, v, 1]`,
/// а мировая система центрируется по центрам камер и масштабируется по базе —
/// все столбцы матрицы A имеют порядок O(1) независимо от фокусного и единиц сцены.
/// После DLT точка уточняется методом Левенберга–Марквардта по точной пиксельной
/// ошибке репроекции.
fn triangulate_points(
    points_2d: &[Vec<Point2<f64>>],
    projection_matrices: &[Matrix3x4<f64>],
    camera_params: &RigExtrinsicsExport,
    centers: &[Vector3<f64>],
    min_parallax_angle_deg: f64,
) -> (Vec<PointContainer>, Vec<bool>) {
    let num_points = points_2d[0].len();
    let num_cameras = projection_matrices.len();
    let mut points_3d = Vec::with_capacity(num_points);
    let mut binary_masks: Vec<bool> = vec![false; num_points];
    let mut cheirality_rejected = 0usize;
    let mut parallax_rejected = 0usize;

    // Нормализация мировых координат для обусловленности DLT:
    // X = origin + scale * X_s => R·X + t = scale · (R·X_s + (R·origin + t) / scale)
    let mut origin = Vector3::zeros();
    for c in centers {
        origin += c;
    }
    origin /= num_cameras as f64;
    let scale = centers
        .iter()
        .map(|c| (c - origin).norm())
        .fold(0.0f64, f64::max)
        .max(1.0);

    let scaled_extrinsics: Vec<Matrix3x4<f64>> = camera_params
        .cam_se3_rig
        .iter()
        .map(|iso| {
            let r = iso.rotation.to_rotation_matrix();
            let t_scaled = (r * origin + iso.translation.vector) / scale;
            let mut rt = Matrix3x4::zeros();
            rt.fixed_view_mut::<3, 3>(0, 0).copy_from(r.matrix());
            rt.fixed_view_mut::<3, 1>(0, 3).copy_from(&t_scaled);
            rt
        })
        .collect();
    let inv_intrinsics: Vec<(f64, f64, f64, f64)> = camera_params
        .cameras
        .iter()
        .map(|cam| {
            let intr = &cam.intrinsics;
            (
                if intr.fx.abs() > 1e-12 {
                    1.0 / intr.fx
                } else {
                    1.0
                },
                if intr.fy.abs() > 1e-12 {
                    1.0 / intr.fy
                } else {
                    1.0
                },
                intr.cx,
                intr.cy,
            )
        })
        .collect();
    let focal_lengths: Vec<f64> = camera_params
        .cameras
        .iter()
        .map(|cam| 0.5 * (cam.intrinsics.fx.abs() + cam.intrinsics.fy.abs()))
        .collect();
    let mut obs_buf: Vec<Point2<f64>> = vec![Point2::origin(); num_cameras];

    for pt_i in 0..num_points {
        // Строим нормализованную матрицу A (2N × 4) для DLT
        let mut a = DMatrix::zeros(2 * num_cameras, 4);

        for cam_i in 0..num_cameras {
            let pt = points_2d[cam_i][pt_i];
            obs_buf[cam_i] = pt;
            let (inv_fx, inv_fy, cx, cy) = inv_intrinsics[cam_i];
            let xn = (pt.x - cx) * inv_fx;
            let yn = (pt.y - cy) * inv_fy;
            let rt = &scaled_extrinsics[cam_i];

            // Строки: rt.row(0) - x_n * rt.row(2), rt.row(1) - y_n * rt.row(2)
            for j in 0..4 {
                a[(2 * cam_i, j)] = rt[(0, j)] - xn * rt[(2, j)];
                a[(2 * cam_i + 1, j)] = rt[(1, j)] - yn * rt[(2, j)];
            }
        }

        // SVD: A = U·Σ·V^T. Последняя строка V^T -> искомая точка в нормализованной СК
        let svd = SVD::new(a, true, true);
        let v_t = svd.v_t.unwrap();
        let x_homog = v_t.row(3); // строка с минимальным сингулярным числом

        let w = x_homog[3];
        if w.abs() < 1e-12 {
            trace!("Точка {} на бесконечности (w ≈ 0), пропускаем", pt_i);
            continue;
        }

        let x_init = origin
            + Vector3::new(x_homog[0] / w, x_homog[1] / w, x_homog[2] / w) * scale;

        // Проверяем cheirality до уточнения, чтобы не уводить точки за камерой
        let init_behind = projection_matrices.iter().any(|p| {
            let proj_w = p[(2, 0)] * x_init.x
                + p[(2, 1)] * x_init.y
                + p[(2, 2)] * x_init.z
                + p[(2, 3)];
            !proj_w.is_finite() || proj_w <= 0.0
        });
        if init_behind {
            cheirality_rejected += 1;
            trace!("Точка {pt_i} за камерой (cheirality), пропускаем");
            continue;
        }

        let x_ref = refine_triangulated_point(x_init, projection_matrices, &obs_buf, scale);
        let (x, y, z) = (x_ref.x, x_ref.y, x_ref.z);

        // Reprojection error + 3D covariance uncertainty -> confidence (13.3)
        let mut total_error_sq = 0.0f64;
        let mut behind = false;
        for cam_i in 0..num_cameras {
            let p = &projection_matrices[cam_i];
            let orig = obs_buf[cam_i];

            // P * [x, y, z, 1]^T -> (proj_x, proj_y, proj_w)
            let proj_x = p[(0, 0)] * x + p[(0, 1)] * y + p[(0, 2)] * z + p[(0, 3)];
            let proj_y = p[(1, 0)] * x + p[(1, 1)] * y + p[(1, 2)] * z + p[(1, 3)];
            // proj_w — глубина точки в системе камеры (третья строка K всегда (0,0,1))
            let proj_w = p[(2, 0)] * x + p[(2, 1)] * y + p[(2, 2)] * z + p[(2, 3)];

            // Cheirality: пиксель не различает точки перед/за камерой (знак
            // сокращается при делении), поэтому после триангуляции проверяем явно (13.1)
            if proj_w <= 0.0 {
                behind = true;
                break;
            }

            let du = proj_x / proj_w - orig.x;
            let dv = proj_y / proj_w - orig.y;
            total_error_sq += du * du + dv * dv;
        }

        if behind {
            cheirality_rejected += 1;
            trace!("Точка {pt_i} за камерой (cheirality), пропускаем");
            continue;
        }

        if !has_min_parallax(&Point3::new(x, y, z), centers, min_parallax_angle_deg) {
            parallax_rejected += 1;
            trace!("Точка {pt_i}: угол триангуляции < {min_parallax_angle_deg}°, пропускаем");
            continue;
        }

        let rms_error = (total_error_sq / (2 * num_cameras) as f64).sqrt();
        let (sigma_3d_mm, confidence) = position_uncertainty_and_confidence(
            &x_ref,
            projection_matrices,
            &focal_lengths,
            rms_error,
        );

        // Логируем первые 5 точек для диагностики
        if pt_i < 5 {
            trace!(
                "Точка {pt_i}: 3D=({x:.2},{y:.2},{z:.2}) rms={rms_error:.2}px sigma_3d={sigma_3d_mm:?}mm conf={confidence:.2}"
            );
        }

        points_3d.push(
            PointContainer::new(Point3::new(x, y, z), confidence).with_uncertainty(sigma_3d_mm),
        );
        binary_masks[pt_i] = true;
    }

    trace!(
        "Гейты триангуляции: cheirality {cheirality_rejected}, parallax {parallax_rejected}, из {num_points} точек"
    );

    (points_3d, binary_masks)
}

/// Размерность SIFT-дескриптора (всегда 128 чисел).
/// Сопоставление: ключевая точка референсной камеры <-> точка другой камеры.
#[derive(Debug, Clone)]
pub struct FeatureMatch {
    pub ref_idx: usize, // индекс keypoint в камере 0
    pub cam_idx: usize, // индекс keypoint в целевой камере (i >= 1)
    pub distance: f32,  // квадрат расстояния между дескрипторами
}

pub fn root_sift_normalize(descriptors: &mut [Vec<f32>]) {
    for desc in descriptors.iter_mut() {
        let l1: f32 = desc.iter().map(|v| v.abs()).sum();
        if l1 > 1e-10 {
            for v in desc.iter_mut() {
                *v /= l1;
                *v = v.sqrt();
            }
        }
    }
}

/// Оставляет только сопоставления, где точка видна ВО ВСЕХ камерах.
pub fn min_visible_match_set(
    all_matches: &[Vec<FeatureMatch>],
    ref_num_keypoints: usize,
) -> Vec<Vec<FeatureMatch>> {
    if all_matches.is_empty() {
        return vec![];
    }

    // Какие keypoints камеры 0 есть во всех остальных камерах
    let common_ref_indices: Vec<usize> = (0..ref_num_keypoints)
        .filter(|ref_idx| {
            all_matches
                .iter()
                .all(|cam| cam.iter().any(|m| m.ref_idx == *ref_idx))
        })
        .collect();

    debug!(
        "Точек, видимых во всех камерах: {} из {}",
        common_ref_indices.len(),
        ref_num_keypoints
    );

    // Фильтруем, оставляя только общие точки
    all_matches
        .iter()
        .map(|cam| {
            cam.iter()
                .filter(|m| common_ref_indices.contains(&m.ref_idx))
                .cloned()
                .collect()
        })
        .collect()
}

/// Извлекает 2D-координаты из отфильтрованных матчей.
/// Возвращает points[cam][point_idx], где все списки упорядочены
/// одинаково - по возрастанию ref_idx.
pub fn gather_points_2d_from_matches(
    all_matches: &[Vec<FeatureMatch>],
    all_keypoints: &[Vec<KeyPoint>],
) -> Vec<Vec<Point2<f64>>> {
    let num_cameras = all_keypoints.len();

    // Собираем уникальные ref_idx в порядке возрастания.
    let mut ref_indices: Vec<usize> = all_matches[0].iter().map(|m| m.ref_idx).collect();
    ref_indices.sort();
    ref_indices.dedup();

    let num_matches = ref_indices.len();

    // Строим маппинг ref_idx -> cam_idx для каждой камеры.
    let mut cam_idx_maps: Vec<std::collections::HashMap<usize, usize>> =
        Vec::with_capacity(num_cameras - 1);
    for cam_matches in all_matches.iter() {
        let mut map = std::collections::HashMap::new();
        for m in cam_matches {
            map.entry(m.ref_idx).or_insert(m.cam_idx);
        }
        cam_idx_maps.push(map);
    }

    let mut points_2d: Vec<Vec<Point2<f64>>> = Vec::with_capacity(num_cameras);

    // Камера 0 — референсная: координаты по ref_idx (одинаковый порядок).
    let mut cam0_points: Vec<Point2<f64>> = Vec::with_capacity(num_matches);
    for &ref_idx in &ref_indices {
        let kp = &all_keypoints[0][ref_idx];
        cam0_points.push(Point2::new(kp.x as f64, kp.y as f64));
    }
    points_2d.push(cam0_points);

    // Камеры 1..N: координаты по cam_idx, в том же порядке ref_idx.
    for (cam_i, cam_map) in cam_idx_maps.iter().enumerate() {
        let actual_cam = cam_i + 1;
        let mut cam_points: Vec<Point2<f64>> = Vec::with_capacity(num_matches);
        for &ref_idx in &ref_indices {
            let cam_idx = cam_map[&ref_idx];
            let kp = &all_keypoints[actual_cam][cam_idx];
            cam_points.push(Point2::new(kp.x as f64, kp.y as f64));
        }
        points_2d.push(cam_points);
    }

    points_2d
}

/// Копирует цвет из референсного изображения (камера 0) в облако точек.
/// Использует исходные (искажённые) пиксельные координаты для lookup.
pub fn add_color_to_point_cloud(
    cloud: &mut PointCloud,
    points_2d_cam0: &[Point2<f64>],
    ref_image: &image::DynamicImage,
) {
    let rgb = ref_image.to_rgb8();
    let (w, h) = rgb.dimensions();

    for (point, p2d) in cloud.points.iter_mut().zip(points_2d_cam0.iter()) {
        // Отрицательная координата раньше saturating-кастом превращалась в 0
        // и брала цвет пикселя (0, 0) (13.7).
        if !p2d.x.is_finite() || !p2d.y.is_finite() || p2d.x < 0.0 || p2d.y < 0.0 {
            continue;
        }
        let x = p2d.x.floor() as u32;
        let y = p2d.y.floor() as u32;
        if x < w && y < h {
            let pixel = rgb.get_pixel(x, y);
            point.color = Some((pixel[0], pixel[1], pixel[2]));
        }
    }
}

/// Удаляет точки с уверенностью ниже порога.
pub fn filter_point_cloud_by_confidence(cloud: &mut PointCloud, threshold: f32) {
    cloud.points.retain(|p| p.confidence >= threshold);
}

/// Сохраняет облако точек в формате PLY (Point Cloud Library).
pub fn save_point_cloud(cloud: &PointCloud, path: &Path) -> std::io::Result<()> {
    save_point_cloud_with_pts(cloud, path, None)
}

/// Сохраняет облако точек в ASCII PLY с метаданными кадра (`sample`, `pts_micros`)
/// и `property uint track_id` (если у точек проставлены идентификаторы треков).
pub fn save_point_cloud_with_pts(
    cloud: &PointCloud,
    path: &Path,
    pts_micros: Option<i64>,
) -> std::io::Result<()> {
    use std::io::Write;
    let file = std::fs::File::create(path)?;
    let mut out = std::io::BufWriter::new(file);

    let has_color = cloud.points.iter().any(|p| p.color.is_some());
    let has_sigma_3d = cloud.points.iter().any(|p| p.sigma_3d_mm.is_some());
    let has_track_id = cloud.points.iter().any(|p| p.track_id.is_some());

    writeln!(out, "ply")?;
    writeln!(out, "format ascii 1.0")?;
    writeln!(out, "comment sample {}", cloud.timestamp)?;
    if let Some(pts) = pts_micros {
        writeln!(out, "comment pts_micros {pts}")?;
    }
    writeln!(out, "element vertex {}", cloud.points.len())?;
    writeln!(out, "property float x")?;
    writeln!(out, "property float y")?;
    writeln!(out, "property float z")?;
    if has_color {
        writeln!(out, "property uchar red")?;
        writeln!(out, "property uchar green")?;
        writeln!(out, "property uchar blue")?;
    }
    writeln!(out, "property float confidence")?;
    if has_sigma_3d {
        writeln!(out, "property float sigma_3d_mm")?;
    }
    if has_track_id {
        writeln!(out, "property uint track_id")?;
    }
    writeln!(out, "end_header")?;

    for point in &cloud.points {
        write!(out, "{} {} {}", point.p.x, point.p.y, point.p.z)?;
        if has_color {
            let (r, g, b) = point.color.unwrap_or((128, 128, 128));
            write!(out, " {r} {g} {b}")?;
        }
        write!(out, " {}", point.confidence)?;
        if has_sigma_3d {
            write!(out, " {}", point.sigma_3d_mm.unwrap_or(0.0))?;
        }
        if has_track_id {
            write!(out, " {}", point.track_id.unwrap_or(0))?;
        }
        writeln!(out)?;
    }

    out.flush()?;
    Ok(())
}

/// Трекинг точек между двумя кадрами для всех камер через Lucas-Kanade.
/// Для каждой камеры независимо: строит пирамиды, запускает optical flow,
/// возвращает новые координаты. Не фильтрует «потерянные» точки —
/// плохие будут отсеяны на этапе триангуляции по reprojection error.
pub fn track_points_optical_flow_all(
    prev_frames: &[image::GrayImage],
    curr_frames: &[image::GrayImage],
    prev_points: &[Vec<Point2<f64>>],
    window_size: usize,
    max_iterations: usize,
    pyramid_levels: usize,
) -> Vec<Vec<Point2<f64>>> {
    use optical_flow_lk::{build_pyramid, calc_optical_flow_ex};

    let num_cameras = prev_frames.len();
    let mut all_new_points: Vec<Vec<Point2<f64>>> = Vec::with_capacity(num_cameras);

    for cam_i in 0..num_cameras {
        let prev_pyramid = build_pyramid(&prev_frames[cam_i], pyramid_levels);
        let curr_pyramid = build_pyramid(&curr_frames[cam_i], pyramid_levels);

        // Point2<f64> -> (f32, f32) для optical flow
        let prev_f32: Vec<(f32, f32)> = prev_points[cam_i]
            .iter()
            .map(|p| (p.x as f32, p.y as f32))
            .collect();

        let results = calc_optical_flow_ex(
            &prev_pyramid,
            &curr_pyramid,
            &prev_f32,
            None,
            optical_flow_lk::TrackParams {
                window_size,
                max_iterations,
                min_eigen_threshold: 0.001,
            },
        );

        // TrackResult -> Point2<f64>
        let new_points: Vec<Point2<f64>> = results
            .into_iter()
            .map(|r| Point2::new(r.pos.0 as f64, r.pos.1 as f64))
            .collect();

        let (w, h) = curr_frames[cam_i].dimensions();
        let in_bounds = new_points
            .iter()
            .filter(|p| p.x >= 0.0 && p.y >= 0.0 && p.x < w as f64 && p.y < h as f64)
            .count();
        trace!(
            "Камера {cam_i}: отслежено {}/{} точек в границах кадра",
            in_bounds,
            new_points.len()
        );

        all_new_points.push(new_points);
    }

    all_new_points
}

/// Epipolar-constrained SIFT matching: KNN by descriptor,
/// then filter by epipolar distance, then Lowe ratio test.
/// Детекция SIFT через `sift-features` (реализация, совместимая с OpenCV).
///
/// Свой крейт `sift-wgpu` на этих данных находил в 4 раза меньше точек, а его
/// дескрипторы почти не различались: медиана отношения d1/d2 = 0.967, порог
/// ratio 0.75 проходили 1.3% запросов против 15% у OpenCV-совместимой
/// реализации. В итоге матчинг давал десятки пар вместо тысяч.
fn detect_sift_features(img: &image::DynamicImage) -> (Vec<KeyPoint>, Vec<Vec<f32>>) {
    let gray = img.to_luma8();
    let result = sift_features::sift(&gray, None);
    let keypoints: Vec<KeyPoint> = result
        .keypoints
        .iter()
        .map(|k| KeyPoint {
            x: k.x,
            y: k.y,
            size: k.size,
            angle: k.angle,
            response: k.response,
            octave: 0,
            layer: 0,
        })
        .collect();
    let descriptors: Vec<Vec<f32>> = result
        .descriptors
        .rows()
        .into_iter()
        .map(|row| row.iter().map(|&v| v as f32).collect())
        .collect();
    (keypoints, descriptors)
}

/// Размер ячейки пространственного индекса и шаг вдоль эпиполярной линии.
const GRID_CELL: f64 = 8.0;
const GRID_STEP: f64 = 8.0;
/// Сколько точек камеры 0 вообще просматривать на один запрос.
const MAX_CANDIDATES_PER_QUERY: usize = 600;
/// Предел шагов вдоль линии — страховка от вырожденного участка.
const MAX_STEPS_PER_QUERY: usize = 400;

/// Квадрат евклидова расстояния между дескрипторами (шкала u8; целочисленная
/// сумма точна в f32: 255²·128 < 2²⁴).
fn descriptor_sq_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum()
}

/// Равномерная сетка по точкам камеры 0: вдоль эпиполярной линии идём по
/// ячейкам, а не по всему пространству дескрипторов.
struct PointGrid {
    cell: f64,
    nx: usize,
    ny: usize,
    cells: Vec<Vec<u32>>,
}

impl PointGrid {
    fn new(points: &[Point2<f64>], width: f64, height: f64, cell: f64) -> Self {
        let nx = (width / cell).ceil() as usize + 1;
        let ny = (height / cell).ceil() as usize + 1;
        let mut cells = vec![Vec::new(); nx * ny];
        for (i, p) in points.iter().enumerate() {
            if let Some(index) = Self::index_of(p, nx, ny, cell) {
                cells[index].push(i as u32);
            }
        }
        Self {
            cell,
            nx,
            ny,
            cells,
        }
    }

    fn index_of(p: &Point2<f64>, nx: usize, ny: usize, cell: f64) -> Option<usize> {
        if !p.x.is_finite() || !p.y.is_finite() || p.x < 0.0 || p.y < 0.0 {
            return None;
        }
        let x = (p.x / cell) as usize;
        let y = (p.y / cell) as usize;
        if x >= nx || y >= ny {
            None
        } else {
            Some(y * nx + x)
        }
    }

    /// Обойти точки в радиусе `radius_px` от запроса. Радиус в ячейках
    /// считается от `cell`, поэтому широкую полосу (шире ячейки) обходим
    /// без дыр между шагами трекинга (N20).
    fn neighbours_within(&self, p: &Point2<f64>, radius_px: f64, mut visit: impl FnMut(u32)) {
        let Some(index) = Self::index_of(p, self.nx, self.ny, self.cell) else {
            return;
        };
        let r_cells = (radius_px / self.cell).ceil().max(1.0) as i64;
        let cx = index % self.nx;
        let cy = index / self.nx;
        for dy in -r_cells..=r_cells {
            for dx in -r_cells..=r_cells {
                let x = cx as i64 + dx;
                let y = cy as i64 + dy;
                if x < 0 || y < 0 || x >= self.nx as i64 || y >= self.ny as i64 {
                    continue;
                }
                for &idx in &self.cells[y as usize * self.nx + x as usize] {
                    visit(idx);
                }
            }
        }
    }
}

/// Диапазон параметра `s` вдоль прямой `origin + s·dir` внутри кадра.
fn segment_through_rect(
    origin: &Point2<f64>,
    dir: &nalgebra::Vector2<f64>,
    width: f64,
    height: f64,
) -> Option<(f64, f64)> {
    let mut lo = f64::NEG_INFINITY;
    let mut hi = f64::INFINITY;
    for (from, d, max) in [(-origin.x, dir.x, width), (-origin.y, dir.y, height)] {
        if d.abs() < 1e-12 {
            if from < -max || from > 0.0 {
                return None;
            }
            continue;
        }
        let a = from / d;
        let b = (max + from) / d;
        lo = lo.max(a.min(b));
        hi = hi.min(a.max(b));
    }
    if lo > hi {
        None
    } else {
        Some((lo, hi))
    }
}

/// Отрезок эпиполярной линии в кадре: `anchor + s·dir`, `s ∈ [s_lo, s_hi]`.
struct EpipolarSegment {
    anchor: Point2<f64>,
    dir: nalgebra::Vector2<f64>,
    s_lo: f64,
    s_hi: f64,
}

impl EpipolarSegment {
    /// Урезать отрезок коридором глубин: его концы проецируются в две точки
    /// на линии, остаётся только участок между их параметрами `s`.
    fn trim_to_depth_endpoints(&mut self, endpoints: Option<(Point2<f64>, Point2<f64>)>) {
        if let Some((a, b)) = endpoints {
            let sa = (a - self.anchor).dot(&self.dir);
            let sb = (b - self.anchor).dot(&self.dir);
            self.s_lo = self.s_lo.max(sa.min(sb));
            self.s_hi = self.s_hi.min(sa.max(sb));
        }
    }
}

/// Построить отрезок эпиполярной линии `l` внутри кадра `width × height`.
/// Начало отсчёта `s` — точка на линии, ближайшая к центру кадра.
fn epipolar_line_segment(l: &Vector3<f64>, width: f64, height: f64) -> Option<EpipolarSegment> {
    let norm = (l[0] * l[0] + l[1] * l[1]).sqrt();
    if norm < 1e-12 {
        return None;
    }
    let dir = nalgebra::Vector2::new(-l[1] / norm, l[0] / norm);
    let centre = Point2::new(width * 0.5, height * 0.5);
    // Точка на линии, ближайшая к центру кадра — начало отсчёта s.
    let signed = (l[0] * centre.x + l[1] * centre.y + l[2]) / norm;
    let anchor = Point2::new(
        centre.x - l[0] / norm * signed,
        centre.y - l[1] / norm * signed,
    );
    let (s_lo, s_hi) = segment_through_rect(&anchor, &dir, width, height)?;
    Some(EpipolarSegment {
        anchor,
        dir,
        s_lo,
        s_hi,
    })
}

/// Итог обхода эпиполярной линии для одного запроса.
struct LineWalk {
    /// (индекс кандидата, стоимость дескриптора, в полосе).
    best: Option<(usize, f32, bool)>,
    second: f32,
    truncated: bool,
}

/// Пройти шагами вдоль отрезка эпиполярной линии и опросить сетку кандидатов.
/// `eval` отсекает кандидатов по геометрии и возвращает
/// `Some((стоимость, в_полосе))`; дедупликация по `marks` — здесь.
fn walk_epipolar_line(
    segment: &EpipolarSegment,
    grid: &PointGrid,
    marks: &mut [u32],
    generation: u32,
    search_radius_px: f64,
    mut eval: impl FnMut(usize) -> Option<(f32, bool)>,
) -> LineWalk {
    let mut best: Option<(usize, f32, bool)> = None;
    let mut second = f32::INFINITY;
    let mut examined = 0usize;
    let mut steps = 0usize;
    let mut s = segment.s_lo;
    while s <= segment.s_hi
        && examined < MAX_CANDIDATES_PER_QUERY
        && steps < MAX_STEPS_PER_QUERY
    {
        steps += 1;
        let probe = Point2::new(
            segment.anchor.x + segment.dir.x * s,
            segment.anchor.y + segment.dir.y * s,
        );
        grid.neighbours_within(&probe, search_radius_px, |idx| {
            let idx = idx as usize;
            if marks[idx] == generation {
                return;
            }
            marks[idx] = generation;
            let Some((cost, in_band)) = eval(idx) else {
                return;
            };
            // В счётчик идут только геометрически допустимые кандидаты:
            // иначе предел обрезал бы линию раньше, чем закончится она.
            examined += 1;
            match best {
                Some((_, best_cost, _)) if cost < best_cost => {
                    second = second.min(best_cost);
                    best = Some((idx, cost, in_band));
                }
                _ => {
                    second = second.min(cost);
                    if best.is_none() {
                        best = Some((idx, cost, in_band));
                    }
                }
            }
        });
        s += GRID_STEP;
    }
    LineWalk {
        best,
        second,
        truncated: steps >= MAX_STEPS_PER_QUERY,
    }
}

/// Параметры воронки матчинга.
#[derive(Debug, Clone, Copy)]
pub struct MatchOptions {
    /// Полуширина полосы вокруг эпиполярной линии, px.
    pub band_px: f64,
    /// Порог Lowe-ratio по КВАДРАТАМ расстояний (0.5625 = 0.75²).
    pub ratio: f32,
    /// Коридор глубин по оси камеры 0, мм. `0` в обоих полях — выключено.
    pub depth_min_mm: f64,
    pub depth_max_mm: f64,
}

impl MatchOptions {
    pub fn new(band_px: f64) -> Self {
        Self {
            band_px,
            ratio: 0.5625,
            depth_min_mm: 0.0,
            depth_max_mm: 0.0,
        }
    }

    fn depth_enabled(&self) -> bool {
        self.depth_min_mm > 0.0 || self.depth_max_mm > 0.0
    }
}

/// Подготовленные данные коридора глубин для пары камер.
///
/// Инверсии K и позы рига считаются ОДИН раз, а не на каждого кандидата:
/// в цикле матчинга это миллионы лишних обращений.
struct DepthCheck {
    k0: nalgebra::Matrix3<f64>,
    k0_inv: nalgebra::Matrix3<f64>,
    k1: nalgebra::Matrix3<f64>,
    k1_inv: nalgebra::Matrix3<f64>,
    r: nalgebra::Matrix3<f64>,
    /// Трансляция T_C1_C0: x_cam1 = R·x_cam0 + t.
    t_c1_c0: nalgebra::Vector3<f64>,
    /// Центр второй камеры в системе первой.
    o1: nalgebra::Vector3<f64>,
}

impl DepthCheck {
    fn new(export: &RigExtrinsicsExport, i0: usize, i1: usize) -> Option<Self> {
        if i0 >= export.cameras.len() || i1 >= export.cameras.len() {
            return None;
        }
        let k0 = export.cameras[i0].intrinsics.k_matrix();
        let k0_inv = k0.try_inverse()?;
        let k1 = export.cameras[i1].intrinsics.k_matrix();
        let k1_inv = k1.try_inverse()?;
        // T_C1_C0: x_cam1 = R · x_cam0 + t
        let t_c1_c0 = &export.cam_se3_rig[i1] * export.cam_se3_rig[i0].inverse();
        let r = t_c1_c0.rotation.to_rotation_matrix().into_inner();
        let t = t_c1_c0.translation.vector;
        let o1 = -(r.transpose() * t);
        Some(Self {
            k0,
            k0_inv,
            k1,
            t_c1_c0: t,
            k1_inv,
            r,
            o1,
        })
    }

    /// Две проекции в камеру 0, ограничивающие коридор глубин по оси камеры 0.
    fn depth_endpoints(&self, p1: &Point2<f64>, depth_min: f64, depth_max: f64) -> Option<(Point2<f64>, Point2<f64>)> {
        let x1 = self.k1_inv * nalgebra::Vector3::new(p1.x, p1.y, 1.0);
        let ray = self.r.transpose() * x1; // направление луча в системе камеры 0
        let t = self.r.transpose() * self.t_c1_c0;
        let mut out = [(0.0f64, 0.0f64); 2];
        let depths = [depth_min, depth_max];
        let mut count = 0usize;
        for depth in depths {
            if depth <= 0.0 {
                continue;
            }
            // X0(λ) = λ·(Rᵀx1) − Rᵀt, глубина по оси камеры 0: Z(λ) = depth.
            if ray.z.abs() < 1e-12 {
                continue;
            }
            let lambda = (depth + t.z) / ray.z;
            let x0 = ray * lambda - t;
            if x0.z.abs() < 1e-12 {
                continue;
            }
            let projected = self.k0 * (x0 / x0.z);
            out[count] = (projected.x, projected.y);
            count += 1;
        }
        if count < 2 {
            return None;
        }
        Some((
            Point2::new(out[0].0, out[0].1),
            Point2::new(out[1].0, out[1].1),
        ))
    }

    /// Две проекции в камеру `i1`, ограничивающие коридор глубин по оси
    /// камеры 0: та же глубина `Z = depth`, но луч теперь идёт из `p0` (11.4).
    fn depth_endpoints_in_cam1(
        &self,
        p0: &Point2<f64>,
        depth_min: f64,
        depth_max: f64,
    ) -> Option<(Point2<f64>, Point2<f64>)> {
        let x0_norm = self.k0_inv * Vector3::new(p0.x, p0.y, 1.0);
        let mut out = [(0.0f64, 0.0f64); 2];
        let mut count = 0usize;
        for depth in [depth_min, depth_max] {
            if depth <= 0.0 {
                continue;
            }
            if x0_norm.z.abs() < 1e-12 {
                continue;
            }
            // Точка в системе камеры 0 на глубине Z = depth по её оси.
            let p_cam0 = x0_norm * (depth / x0_norm.z);
            let p_cam1 = self.r * p_cam0 + self.t_c1_c0;
            if p_cam1.z <= 1e-12 {
                continue;
            }
            let projected = self.k1 * (p_cam1 / p_cam1.z);
            out[count] = (projected.x, projected.y);
            count += 1;
        }
        if count < 2 {
            return None;
        }
        Some((
            Point2::new(out[0].0, out[0].1),
            Point2::new(out[1].0, out[1].1),
        ))
    }

    /// Глубина по паре соответствий: середина общего перпендикуляра двух лучей,
    /// Z в системе первой камеры (в тех же единицах, что и трансляция рига).
    fn depth(&self, p0: &Point2<f64>, p1: &Point2<f64>) -> Option<f64> {
        let x0 = self.k0_inv * nalgebra::Vector3::new(p0.x, p0.y, 1.0);
        let x1 = self.k1_inv * nalgebra::Vector3::new(p1.x, p1.y, 1.0);
        let d0 = x0.normalize();
        let d1 = (self.r.transpose() * x1).normalize();
        let w0 = -self.o1;

        let b = d0.dot(&d1);
        let d = d0.dot(&w0);
        let e = d1.dot(&w0);
        let denom = 1.0 - b * b;
        // Почти параллельные лучи дают взрывное s, которое прошло бы как
        // «большая глубина» — такие пары отбрасываем, а не пропускаем.
        if denom.abs() < 1e-6 {
            return None;
        }
        let s = (b * e - d) / denom;
        let u = (e - b * d) / denom;
        if !(s > 0.0) || !(u > 0.0) || !s.is_finite() {
            return None;
        }
        let point = d0 * s;
        if !point.z.is_finite() {
            return None;
        }
        Some(point.z)
    }
}

/// Неизменный контекст пары камер для взаимной проверки матчей (11.4).
struct PairMatchView<'a> {
    f: &'a Matrix3<f64>,
    /// Неискажённые ключевые точки: [0] — камера 0, [1] — вторая камера.
    kps: [&'a [Point2<f64>]; 2],
    /// Дескрипторы в том же порядке, что и `kps`.
    descriptors: [&'a [Vec<f32>]; 2],
    depth_check: Option<&'a DepthCheck>,
    band: f64,
    wide_band: f64,
    search_radius_px: f64,
    depth_min_mm: f64,
    depth_max_mm: f64,
    ratio: f32,
}

/// Итог обратного прохода взаимной проверки.
struct MutualPassResult {
    matches: Vec<FeatureMatch>,
    non_mutual: usize,
    truncated: usize,
    cand_band: usize,
    cand_depth: usize,
}

/// Обратный проход камера 0 → вторая камера: для каждого прямого матча `m`
/// ищем вдоль эпиполярной линии камеры `i1` лучших по дескриптору и требуем,
/// чтобы лучшим оказался именно `m.cam_idx`, он был в полосе и проходил
/// Lowe-ratio. Иначе пара отвергается как односторонняя.
fn mutual_pass(
    view: &PairMatchView<'_>,
    forward: Vec<FeatureMatch>,
    width: f64,
    height: f64,
) -> MutualPassResult {
    let grid = PointGrid::new(view.kps[1], width, height, GRID_CELL);
    let mut marks = vec![0u32; view.kps[1].len()];
    let mut generation = 0u32;
    let mut result = MutualPassResult {
        matches: Vec::with_capacity(forward.len()),
        non_mutual: 0,
        truncated: 0,
        cand_band: 0,
        cand_depth: 0,
    };

    for m in forward {
        generation += 1;
        let p0 = view.kps[0][m.ref_idx];
        // Эпиполярная линия в камере i1: F·x0.
        let l1 = view.f * Vector3::new(p0.x, p0.y, 1.0);
        let Some(mut segment) = epipolar_line_segment(&l1, width, height) else {
            result.non_mutual += 1;
            continue;
        };
        let endpoints = view.depth_check.and_then(|check| {
            check.depth_endpoints_in_cam1(&p0, view.depth_min_mm, view.depth_max_mm)
        });
        segment.trim_to_depth_endpoints(endpoints);
        if segment.s_lo > segment.s_hi {
            result.non_mutual += 1;
            continue;
        }

        let query_desc = &view.descriptors[0][m.ref_idx];
        let walk = walk_epipolar_line(
            &segment,
            &grid,
            &mut marks,
            generation,
            view.search_radius_px,
            |idx| {
                let q1 = view.kps[1][idx];
                let sampson = sampson_distance(view.f, &p0, &q1);
                if sampson > view.wide_band {
                    result.cand_band += 1;
                    return None;
                }
                if let Some(check) = view.depth_check {
                    let Some(depth) = check.depth(&p0, &q1) else {
                        result.cand_depth += 1;
                        return None;
                    };
                    let too_near = view.depth_min_mm > 0.0 && depth < view.depth_min_mm;
                    let too_far = view.depth_max_mm > 0.0 && depth > view.depth_max_mm;
                    if too_near || too_far {
                        result.cand_depth += 1;
                        return None;
                    }
                }
                let cost = descriptor_sq_distance(query_desc, &view.descriptors[1][idx]);
                Some((cost, sampson <= view.band))
            },
        );
        if walk.truncated {
            result.truncated += 1;
        }
        let accepted = match walk.best {
            Some((idx, cost, true)) if idx == m.cam_idx => cost < view.ratio * walk.second,
            _ => false,
        };
        if accepted {
            result.matches.push(m);
        } else {
            result.non_mutual += 1;
        }
    }

    result
}

const SEED_DEDUP_RADIUS_PX: f32 = 0.5;

/// Убирает дубликаты сидов с близкими пиксельными координатами (в пределах
/// `min_dist_px` в любой из двух камер). SIFT на одном ключевом угле часто
/// выдаёт несколько дескрипторов с разными ориентациями; оставляем пару с
/// лучшим дескрипторным расстоянием.
fn dedup_matches_by_position(
    mut matches: Vec<FeatureMatch>,
    kp0: &[KeyPoint],
    kp1: &[KeyPoint],
    min_dist_px: f32,
) -> Vec<FeatureMatch> {
    if matches.len() <= 1 || min_dist_px <= 0.0 {
        return matches;
    }
    matches.sort_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then(a.ref_idx.cmp(&b.ref_idx))
            .then(a.cam_idx.cmp(&b.cam_idx))
    });

    let cell = min_dist_px.max(1.0);
    let min_sq = min_dist_px * min_dist_px;
    let mut grid0: HashMap<(i32, i32), Vec<(f32, f32)>> = HashMap::new();
    let mut grid1: HashMap<(i32, i32), Vec<(f32, f32)>> = HashMap::new();

    let has_neighbor = |grid: &HashMap<(i32, i32), Vec<(f32, f32)>>, x: f32, y: f32| -> bool {
        let cx = (x / cell).floor() as i32;
        let cy = (y / cell).floor() as i32;
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(pts) = grid.get(&(cx + dx, cy + dy)) {
                    for &(px, py) in pts {
                        let ddx = x - px;
                        let ddy = y - py;
                        if ddx * ddx + ddy * ddy <= min_sq {
                            return true;
                        }
                    }
                }
            }
        }
        false
    };

    let mut kept = Vec::with_capacity(matches.len());
    for m in matches {
        let p0 = &kp0[m.ref_idx];
        let p1 = &kp1[m.cam_idx];
        if has_neighbor(&grid0, p0.x, p0.y) || has_neighbor(&grid1, p1.x, p1.y) {
            continue;
        }
        let c0 = ((p0.x / cell).floor() as i32, (p0.y / cell).floor() as i32);
        let c1 = ((p1.x / cell).floor() as i32, (p1.y / cell).floor() as i32);
        grid0.entry(c0).or_default().push((p0.x, p0.y));
        grid1.entry(c1).or_default().push((p1.x, p1.y));
        kept.push(m);
    }
    kept
}

pub fn match_with_epipolar_constraint(
    images: &[image::DynamicImage],
    export: &RigExtrinsicsExport,
    options: &MatchOptions,
) -> (Vec<Vec<FeatureMatch>>, Vec<Vec<KeyPoint>>) {
    let epipolar_threshold_px = options.band_px;
    let num_cameras = images.len();
    if num_cameras < 2 {
        warn!("Need at least 2 images for matching");
        return (vec![], vec![]);
    }

    // 1. SIFT (`sift-features`, совместим с OpenCV)
    let mut all_keypoints: Vec<Vec<KeyPoint>> = Vec::with_capacity(num_cameras);
    let mut all_descriptors: Vec<Vec<Vec<f32>>> = Vec::with_capacity(num_cameras);

    for (i, img) in images.iter().enumerate() {
        let (kp, desc) = detect_sift_features(img);
        debug!("Camera {i}: {} keypoints", kp.len());
        all_keypoints.push(kp);
        all_descriptors.push(desc);
    }

    // 2. Undistort all keypoints
    let undistorted_kps: Vec<Vec<Point2<f64>>> = all_keypoints
        .iter()
        .enumerate()
        .map(|(cam_i, kps)| {
            let pixels: Vec<Point2<f64>> = kps
                .iter()
                .map(|kp| Point2::new(kp.x as f64, kp.y as f64))
                .collect();
            undistort_points(&pixels, &export.cameras[cam_i])
        })
        .collect();

    // 3. Fundamental matrix
    let f = compute_fundamental_matrix(export);

    // 4. Пространственный индекс по координатам (см. PointGrid ниже)

    // Lowe-ratio считается по КВАДРАТАМ расстояний (так дешевле): 0.75² = 0.5625.
    let ratio_threshold: f32 = options.ratio;

    let width = images[0].width() as f64;
    let height = images[0].height() as f64;
    let band = epipolar_threshold_px;
    let wide_band = band * 3.0;
    // Обход сетки должен покрывать всю широкую полосу по Sampson:
    // при равных камерах допуск по линии до √2·wide_band, плюс полшага вдоль линии (N20).
    let perp_bound = wide_band * std::f64::consts::SQRT_2;
    let search_radius_px = (perp_bound * perp_bound + (0.5 * GRID_STEP).powi(2)).sqrt();

    let mut all_matches: Vec<Vec<FeatureMatch>> = Vec::with_capacity(num_cameras - 1);

    for cam_i in 1..num_cameras {
        let cam_descriptors = &all_descriptors[cam_i];
        let depth_check = if options.depth_enabled() {
            DepthCheck::new(export, 0, cam_i)
        } else {
            None
        };
        // Порядок операций: СНАЧАЛА геометрия (полоса + коридор), ПОТОМ дескриптор.
        // Раньше дескриптор решал первым, и в пул из 64 соседей попадало лишь
        // 3.3% пар, лежащих у линии: истинная пара отбрасывалась до проверки.
        let grid0 = PointGrid::new(&undistorted_kps[0], width, height, GRID_CELL);
        let mut marks0 = vec![0u32; undistorted_kps[0].len()];
        let mut generation0 = 0u32;
        let mut forward_matches: Vec<FeatureMatch> = Vec::new();
        // Кандидаты (единицы — пары точка×кандидат).
        let mut cand_band = 0usize;
        let mut cand_depth = 0usize;
        // Запросы (единицы — точки камеры 1).
        let mut q_only_single = 0usize;
        let mut q_empty = 0usize;
        let mut q_ratio = 0usize;
        let mut q_truncated = 0usize;

        let view = PairMatchView {
            f: &f,
            kps: [
                undistorted_kps[0].as_slice(),
                undistorted_kps[cam_i].as_slice(),
            ],
            descriptors: [all_descriptors[0].as_slice(), cam_descriptors.as_slice()],
            depth_check: depth_check.as_ref(),
            band,
            wide_band,
            search_radius_px,
            depth_min_mm: options.depth_min_mm,
            depth_max_mm: options.depth_max_mm,
            ratio: ratio_threshold,
        };

        for (cam_idx, desc) in cam_descriptors.iter().enumerate() {
            generation0 += 1;
            let p1 = undistorted_kps[cam_i][cam_idx];
            // Эпиполярная линия в камере 0: Fᵀ·x1.
            let l = f.transpose() * Vector3::new(p1.x, p1.y, 1.0);
            let Some(mut segment) = epipolar_line_segment(&l, width, height) else {
                q_empty += 1;
                continue;
            };
            // Коридор глубин урезает линию до участка, где вообще может быть объект.
            // Если задана только одна граница, отрезок не урезаем: сама граница
            // проверяется по каждому кандидату ниже.
            let endpoints = depth_check.as_ref().and_then(|check| {
                check.depth_endpoints(&p1, options.depth_min_mm, options.depth_max_mm)
            });
            segment.trim_to_depth_endpoints(endpoints);
            if segment.s_lo > segment.s_hi {
                q_empty += 1;
                continue;
            }

            // Два лучших кандидата по дескриптору среди геометрически валидных,
            // с пометкой «в полосе». Это и есть Lowe-тест в классическом виде:
            // лучший должен быть в полосе и заметно лучше второго.
            let walk = walk_epipolar_line(
                &segment,
                &grid0,
                &mut marks0,
                generation0,
                search_radius_px,
                |idx| {
                    let q = undistorted_kps[0][idx];
                    let sampson = sampson_distance(&f, &q, &p1);
                    if sampson > wide_band {
                        cand_band += 1;
                        return None;
                    }
                    if let Some(check) = &depth_check {
                        let Some(depth) = check.depth(&q, &p1) else {
                            cand_depth += 1;
                            return None;
                        };
                        let too_near = options.depth_min_mm > 0.0 && depth < options.depth_min_mm;
                        let too_far = options.depth_max_mm > 0.0 && depth > options.depth_max_mm;
                        if too_near || too_far {
                            cand_depth += 1;
                            return None;
                        }
                    }
                    let cost = descriptor_sq_distance(desc, &all_descriptors[0][idx]);
                    Some((cost, sampson <= band))
                },
            );
            if walk.truncated {
                q_truncated += 1;
            }
            match walk.best {
                None => q_empty += 1,
                // Лучший кандидат вне полосы — это заведомо не та точка.
                Some((_, _, false)) => q_empty += 1,
                Some((ref_idx, distance, true)) => {
                    if walk.second.is_infinite() {
                        q_only_single += 1;
                    }
                    if distance < ratio_threshold * walk.second {
                        forward_matches.push(FeatureMatch {
                            ref_idx,
                            cam_idx,
                            distance,
                        });
                    } else {
                        q_ratio += 1;
                    }
                }
            }
        }

        // Взаимная (2-way) проверка: прямой проход мог принять одностороннюю
        // пару, у которой в обратную сторону лучший кандидат — другой (11.4).
        let w1 = images[cam_i].width() as f64;
        let h1 = images[cam_i].height() as f64;
        let mutual = mutual_pass(&view, forward_matches, w1, h1);
        let mut cam_matches = mutual.matches;
        let q_non_mutual = mutual.non_mutual;
        let q_rev_truncated = mutual.truncated;
        cand_band += mutual.cand_band;
        cand_depth += mutual.cand_depth;

        // Один-к-одному: на точку камеры 0 могло претендовать несколько
        // запросов РАЗНЫХ камер; оставляем лучшую по дескриптору.
        cam_matches.sort_by(|a, b| {
            a.ref_idx.cmp(&b.ref_idx).then(
                a.distance
                    .partial_cmp(&b.distance)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
        });
        cam_matches.dedup_by(|later, earlier| later.ref_idx == earlier.ref_idx);
        let before_pos_dedup = cam_matches.len();
        let cam_matches = dedup_matches_by_position(
            cam_matches,
            &all_keypoints[0],
            &all_keypoints[cam_i],
            SEED_DEDUP_RADIUS_PX,
        );
        let dup_pos = before_pos_dedup - cam_matches.len();

        debug!(
            "Камера 0 → {cam_i}: {} пар из {} запросов (убрано дублей по позиции: {dup_pos}); запросы: пусто {q_empty}, ratio {q_ratio}, без второго кандидата (singleton) {q_only_single}, обрезано лимитом {q_truncated}; взаимная проверка отсеяла {q_non_mutual}, обратных обрезано {q_rev_truncated}; кандидаты: вне широкой полосы {cand_band}, вне коридора {cand_depth}",
            cam_matches.len(),
            cam_descriptors.len()
        );
        all_matches.push(cam_matches);
    }

    (all_matches, all_keypoints)
}

#[cfg(test)]
mod triangulation_tests {
    use super::*;

    /// Синтетическая калибровка: fx=fy=1000, (cx,cy)=(640,400), нулевая дисторсия.
    /// Камера 0 — референс в начале координат, камера 1 — центр в (baseline, 0, 0),
    /// оптические оси параллельны +Z. Собирается через YAML, потому что
    /// RigExtrinsicsExport #[non_exhaustive] — как и в проде (load_calibration_from_yaml)
    fn synthetic_export(baseline: f64) -> RigExtrinsicsExport {
        let yaml = format!(
            r#"kind: rig_extrinsics
schema_version: 1
cameras:
  - projection: {{type: pinhole}}
    distortion: {{type: brown_conrady5, k1: 0.0, k2: 0.0, k3: 0.0, p1: 0.0, p2: 0.0, iters: 8}}
    sensor: {{type: identity}}
    intrinsics: {{fx: 1000.0, fy: 1000.0, cx: 640.0, cy: 400.0}}
  - projection: {{type: pinhole}}
    distortion: {{type: brown_conrady5, k1: 0.0, k2: 0.0, k3: 0.0, p1: 0.0, p2: 0.0, iters: 8}}
    sensor: {{type: identity}}
    intrinsics: {{fx: 1000.0, fy: 1000.0, cx: 640.0, cy: 400.0}}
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
        serde_yml::from_str(&yaml).expect("синтетическая калибровка должна десериализоваться")
    }

    /// Проекция точки из координат камеры через K: u = cx + fx·x/z, v = cy + fy·y/z
    fn pixel(x_cam: f64, y_cam: f64, z_cam: f64) -> Point2<f64> {
        Point2::new(
            640.0 + 1000.0 * x_cam / z_cam,
            400.0 + 1000.0 * y_cam / z_cam,
        )
    }

    /// Коридор глубин должен мерить именно то, что ожидает калибровка:
    /// Z вдоль оси камеры 0, в единицах трансляции рига.
    #[test]
    fn pair_depth_matches_synthetic_geometry() {
        let export = synthetic_export(0.5);
        let p0 = pixel(0.0, 0.0, 2.0);
        let p1 = pixel(-0.5, 0.0, 2.0);
        let check = DepthCheck::new(&export, 0, 1).expect("коридор");
        let depth = check.depth(&p0, &p1).expect("глубина");
        assert!((depth - 2.0).abs() < 1e-6, "глубина {depth}");

        // Тот же пиксель в обеих камерах — лучи параллельны, глубины нет.
        assert!(check.depth(&p0, &p0).is_none());

        // Сдвиг вдоль эпиполярной линии меняет глубину, а не оставляет её.
        let shifted = pixel(-0.7, 0.0, 2.0);
        let depth_shifted = check.depth(&p0, &shifted).expect("глубина");
        assert!((depth_shifted - 2.0).abs() > 0.1, "глубина {depth_shifted}");
    }

    #[test]
    fn triangulates_known_point_and_keeps_mask() {
        let export = synthetic_export(0.5);
        // Точка (0, 0, 2): камера 0 видит её в центре, камера 1 — смещённой влево
        let p0 = pixel(0.0, 0.0, 2.0);
        let p1 = pixel(-0.5, 0.0, 2.0);
        let (points, mask) = triangulate_points_multiple(&[vec![p0], vec![p1]], &export).unwrap();

        assert_eq!(points.len(), 1);
        assert_eq!(mask, vec![true]);
        assert!((points[0].p.x - 0.0).abs() < 1e-6);
        assert!((points[0].p.y - 0.0).abs() < 1e-6);
        assert!((points[0].p.z - 2.0).abs() < 1e-6);
        assert!(
            points[0].confidence > 0.7 && points[0].confidence <= 1.0,
            "ожидалась высокая уверенность для 14° стерео, получено {}",
            points[0].confidence
        );
        assert!(
            points[0].sigma_3d_mm.is_some_and(|s| s > 0.0 && s < 0.02),
            "ожидалась малая физическая σ_3d, получено {:?}",
            points[0].sigma_3d_mm
        );
    }

    #[test]
    fn rejects_point_behind_camera() {
        let export = synthetic_export(0.5);
        // Зеркальная точка (0, 0, -2): камера 0 проецирует её в тот же пиксель,
        // что и (0, 0, 2) — репроекция знаконезависима. До 13.1 проходила с conf=1.0
        let p0 = pixel(0.0, 0.0, -2.0);
        let p1 = pixel(-0.5, 0.0, -2.0);
        let (points, mask) = triangulate_points_multiple(&[vec![p0], vec![p1]], &export).unwrap();

        assert!(points.is_empty());
        assert_eq!(mask, vec![false]);
    }

    #[test]
    fn rejects_low_parallax_but_keeps_wide_baseline() {
        // Близкие камеры + далёкая точка: угол ~0.06° — глубина не определяется
        let near = synthetic_export(0.1);
        let p0 = pixel(0.0, 0.0, 100.0);
        let p1 = pixel(-0.1, 0.0, 100.0);
        let (points, mask) = triangulate_points_multiple(&[vec![p0], vec![p1]], &near).unwrap();
        assert!(points.is_empty());
        assert_eq!(mask, vec![false]);

        // Та же точка при широкой базе: угол ~5.7° — проходит
        let wide = synthetic_export(10.0);
        let p1w = pixel(-10.0, 0.0, 100.0);
        let (points, mask) = triangulate_points_multiple(&[vec![p0], vec![p1w]], &wide).unwrap();
        assert_eq!(points.len(), 1);
        assert_eq!(mask, vec![true]);
        assert!((points[0].p.z - 100.0).abs() < 1e-6);
    }

    #[test]
    fn mask_stays_aligned_with_cloud() {
        let export = synthetic_export(0.5);
        // Три точки: валидная, за камерой, с малым параллаксом
        let p0 = vec![
            pixel(0.0, 0.0, 2.0),
            pixel(0.0, 0.0, -2.0),
            pixel(0.0, 0.0, 1000.0),
        ];
        let p1 = vec![
            pixel(-0.5, 0.0, 2.0),
            pixel(-0.5, 0.0, -2.0),
            pixel(-0.5, 0.0, 1000.0),
        ];
        let (points, mask) = triangulate_points_multiple(&[p0, p1], &export).unwrap();

        assert_eq!(points.len(), mask.iter().filter(|m| **m).count());
        assert_eq!(mask, vec![true, false, false]);
        // Единственная выжившая — первая: порядок «облако ↔ маска» не поехал
        assert!((points[0].p.z - 2.0).abs() < 1e-6);
    }

    #[test]
    fn epipolar_filter_with_residuals_returns_raw_distances_before_gate() {
        let export = synthetic_export(0.5);
        // Пара на эпиполярной линии (d ≈ 0) и пара со сдвигом 25 px по вертикали.
        let p0 = pixel(0.0, 0.0, 2.0);
        let p1_good = pixel(-0.5, 0.0, 2.0);
        let p1_bad = Point2::new(p1_good.x, p1_good.y + 25.0);
        let points_2d = vec![vec![p0, p0], vec![p1_good, p1_bad]];

        let (filtered, keep, residuals) =
            filter_matches_by_epipolar_with_residuals(&points_2d, &export, 15.0);

        assert_eq!(keep, vec![0]);
        assert_eq!(filtered[0], vec![p0]);
        assert_eq!(filtered[1], vec![p1_good]);
        assert_eq!(residuals.len(), 2, "невязки должны быть по всем парам");
        assert!(residuals[0].abs() < 1e-9, "невязка {0}", residuals[0]);
        // Sampson делит поперечный сдвиг на √2 при равных fx и fy:
        // 25 / √2 ≈ 17.68 px > 15.0, поэтому пара по-прежнему отсеяна.
        let expected = 25.0 / 2.0_f64.sqrt();
        assert!(
            (residuals[1] - expected).abs() < 1e-6,
            "невязка {0}, ожидалось {expected}",
            residuals[1],
        );
    }

    #[test]
    fn sampson_distance_is_symmetric_and_zero_on_exact_correspondence() {
        let export = synthetic_export(0.5);
        let f = compute_fundamental_matrix(&export);
        let p0 = pixel(0.0, 0.0, 2.0);
        let p1 = pixel(-0.5, 0.0, 2.0);

        let exact = sampson_distance(&f, &p0, &p1);
        assert!(exact.abs() < 1e-9, "точное соответствие дало {exact}");

        let p1_off = Point2::new(p1.x, p1.y + 25.0);
        let forward = sampson_distance(&f, &p0, &p1_off);
        let backward = sampson_distance(&f.transpose(), &p1_off, &p0);
        assert!(
            (forward - backward).abs() < 1e-9,
            "Sampson не симметричен: {forward} != {backward}"
        );
        assert!(
            (forward - 25.0 / 2.0_f64.sqrt()).abs() < 1e-6,
            "ошибка Sampson {forward}"
        );
    }

    #[test]
    fn point_grid_covers_full_wide_band_n20() {
        // Ячейка и шаг 8 px, старая окрестность 3×3 гарантировала только 8 px.
        // Точка на 8.8 px от пробы лежит уже в ячейке через две от пробы.
        let probe = Point2::new(15.9, 4.0);
        let target = Point2::new(probe.x + 8.8, probe.y);
        let grid = PointGrid::new(&[target], 200.0, 200.0, 8.0);
        let radius = (9.0f64 * 9.0 + (0.5 * GRID_STEP).powi(2)).sqrt();
        let mut found = Vec::new();
        grid.neighbours_within(&probe, radius, |idx| found.push(idx));
        assert_eq!(
            found,
            vec![0],
            "точка на 8.8 px должна попадать в 5×5 обход широкой полосы"
        );
    }

    #[test]
    fn mutual_check_rejects_one_way_false_match() {
        let export = synthetic_export(0.5);
        let f = compute_fundamental_matrix(&export);
        // a в камере 0; в камере 1 две точки на её эпиполярной линии:
        // b_true — истинный сосед (близкий дескриптор), b — ложный.
        let a = pixel(0.0, 0.0, 2.0);
        let b_true = pixel(-0.5, 0.0, 2.0);
        let b = pixel(-0.4, 0.0, 2.0);
        let kps0 = vec![a];
        let kps1 = vec![b_true, b];
        let desc0 = vec![vec![0.0f32; 128]];
        let desc1 = vec![vec![1.0f32; 128], vec![10.0f32; 128]];
        let band = 3.0;
        let wide_band = band * 3.0;
        let view = PairMatchView {
            f: &f,
            kps: [kps0.as_slice(), kps1.as_slice()],
            descriptors: [desc0.as_slice(), desc1.as_slice()],
            depth_check: None,
            band,
            wide_band,
            search_radius_px: (wide_band * wide_band + (0.5 * GRID_STEP).powi(2)).sqrt(),
            depth_min_mm: 0.0,
            depth_max_mm: 0.0,
            ratio: 0.5625,
        };
        // Прямой проход: b выбрал a (односторонняя ложная пара), b_true — тоже.
        let forward = vec![
            FeatureMatch {
                ref_idx: 0,
                cam_idx: 0,
                distance: 128.0,
            },
            FeatureMatch {
                ref_idx: 0,
                cam_idx: 1,
                distance: 12_800.0,
            },
        ];
        let result = mutual_pass(&view, forward, 1280.0, 800.0);
        assert_eq!(result.matches.len(), 1, "должна остаться только истинная пара");
        assert_eq!(result.matches[0].cam_idx, 0);
        assert_eq!(result.non_mutual, 1);
    }

    #[test]
    fn triangulate_rejects_mismatched_point_list_lengths_13_5() {
        let export = synthetic_export(0.5);
        let p0 = pixel(0.0, 0.0, 2.0);
        let p1 = pixel(-0.5, 0.0, 2.0);
        let err = triangulate_points_multiple(&[vec![p0], vec![p1, p1]], &export)
            .expect_err("разные длины должны быть ошибкой, а не паникой");
        assert_eq!(
            err.to_string(),
            "Списки 2D-точек разных камер имеют разную длину"
        );
    }

    #[test]
    fn add_color_skips_negative_and_oob_coords_13_7() {
        let mut rgb = image::RgbImage::new(2, 2);
        rgb.put_pixel(0, 0, image::Rgb([10, 20, 30]));
        rgb.put_pixel(1, 1, image::Rgb([40, 50, 60]));
        let img = image::DynamicImage::ImageRgb8(rgb);
        let mut cloud = PointCloud {
            points: vec![
                PointContainer::new(Point3::new(0.0, 0.0, 1.0), 1.0),
                PointContainer::new(Point3::new(0.0, 0.0, 1.0), 1.0),
                PointContainer::new(Point3::new(0.0, 0.0, 1.0), 1.0),
                PointContainer::new(Point3::new(0.0, 0.0, 1.0), 1.0),
            ],
            timestamp: 0,
        };
        let points_2d = vec![
            Point2::new(-0.5, 0.5), // раньше saturating-каст давал пиксель (0, 0)
            Point2::new(0.5, -0.5),
            Point2::new(5.0, 5.0),
            Point2::new(1.2, 1.7),
        ];
        add_color_to_point_cloud(&mut cloud, &points_2d, &img);
        assert_eq!(cloud.points[0].color, None, "отрицательный x");
        assert_eq!(cloud.points[1].color, None, "отрицательный y");
        assert_eq!(cloud.points[2].color, None, "за границей кадра");
        assert_eq!(cloud.points[3].color, Some((40, 50, 60)));
    }

    #[test]
    fn dedup_matches_by_position_keeps_best_descriptor_and_drops_duplicates() {
        let kp = |x: f32, y: f32| KeyPoint {
            x,
            y,
            size: 1.0,
            angle: 0.0,
            response: 1.0,
            octave: 0,
            layer: 0,
        };
        // Два SIFT-ключа в одной точке (разные ориентации), близкий ключ (0.3 px)
        // и отдельная точка далеко.
        let kp0 = vec![
            kp(100.0, 200.0),
            kp(100.0, 200.0),
            kp(100.3, 200.0),
            kp(150.0, 200.0),
            kp(200.0, 200.0),
        ];
        let kp1 = vec![
            kp(300.0, 400.0),
            kp(300.0, 400.0),
            kp(300.2, 400.1),
            kp(300.1, 400.0), // коллизия только в камере 1
            kp(350.0, 400.0),
        ];
        let matches = vec![
            FeatureMatch { ref_idx: 0, cam_idx: 0, distance: 0.40 },
            FeatureMatch { ref_idx: 1, cam_idx: 1, distance: 0.15 }, // лучший в этой точке
            FeatureMatch { ref_idx: 2, cam_idx: 2, distance: 0.25 }, // 0.3 px в обеих камерах
            FeatureMatch { ref_idx: 3, cam_idx: 3, distance: 0.30 }, // 0.1 px в камере 1
            FeatureMatch { ref_idx: 4, cam_idx: 4, distance: 0.50 }, // отдельная точка
        ];

        let kept = dedup_matches_by_position(matches, &kp0, &kp1, 0.5);
        assert_eq!(kept.len(), 2);
        assert_eq!((kept[0].ref_idx, kept[0].cam_idx), (1, 1));
        assert_eq!((kept[1].ref_idx, kept[1].cam_idx), (4, 4));
    }

    #[test]
    fn save_point_cloud_writes_track_id_and_pts_comments() {
        let dir = std::env::temp_dir().join(format!("fv_ply_track_id_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("frame_0007.ply");

        let mut pt = PointContainer::new(Point3::new(1.5, -2.5, 145.0), 0.9)
            .with_uncertainty(Some(0.025));
        pt.color = Some((10, 20, 30));
        pt.track_id = Some(42);
        let cloud = PointCloud {
            points: vec![pt],
            timestamp: 7,
        };
        save_point_cloud_with_pts(&cloud, &path, Some(1_234_567)).expect("save ply");

        let text = std::fs::read_to_string(&path).expect("read ply");
        assert!(text.contains("comment sample 7\n"));
        assert!(text.contains("comment pts_micros 1234567\n"));
        assert!(text.contains("property float sigma_3d_mm\n"));
        assert!(text.contains("property uint track_id\n"));
        assert!(text.lines().last() == Some("1.5 -2.5 145 10 20 30 0.9 0.025 42"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn confidence_and_sigma_3d_reflect_parallax_geometry_13_3() {
        // При одинаковой невязке репроекции точка с острым углом схождения (~5.7°)
        // имеет в разы большую σ_3d по глубине и существенно меньший confidence,
        // чем точка с хорошим стереоуглом (~53°).
        let shallow = synthetic_export(10.0);
        let wide = synthetic_export(100.0);

        let p0 = pixel(0.0, 0.0, 100.0);
        let p1_shallow = Point2::new(pixel(-10.0, 0.0, 100.0).x, pixel(-10.0, 0.0, 100.0).y + 0.5);
        let p1_wide = Point2::new(pixel(-100.0, 0.0, 100.0).x, pixel(-100.0, 0.0, 100.0).y + 0.5);

        let (pts_shallow, _) =
            triangulate_points_multiple(&[vec![p0], vec![p1_shallow]], &shallow).unwrap();
        let (pts_wide, _) =
            triangulate_points_multiple(&[vec![p0], vec![p1_wide]], &wide).unwrap();

        let s_shallow = pts_shallow[0].sigma_3d_mm.expect("sigma shallow");
        let s_wide = pts_wide[0].sigma_3d_mm.expect("sigma wide");
        assert!(
            s_shallow > s_wide * 4.0,
            "при малом параллаксе σ_3d должна быть кратно больше: shallow={s_shallow}, wide={s_wide}"
        );
        assert!(
            pts_shallow[0].confidence < pts_wide[0].confidence - 0.2,
            "confidence должен штрафовать острый параллакс: shallow={}, wide={}",
            pts_shallow[0].confidence,
            pts_wide[0].confidence
        );

        // Масштабная инвариантность confidence: умножение сцены на 10x увеличивает
        // σ_3d ровно в 10x, а confidence остаётся тем же.
        let wide_10x = synthetic_export(1000.0);
        let p0_10x = pixel(0.0, 0.0, 1000.0);
        let p1_10x = Point2::new(
            pixel(-1000.0, 0.0, 1000.0).x,
            pixel(-1000.0, 0.0, 1000.0).y + 0.5,
        );
        let (pts_10x, _) =
            triangulate_points_multiple(&[vec![p0_10x], vec![p1_10x]], &wide_10x).unwrap();
        let s_10x = pts_10x[0].sigma_3d_mm.expect("sigma 10x");
        assert!(((s_10x / s_wide) - 10.0).abs() < 1e-3);
        assert!((pts_10x[0].confidence - pts_wide[0].confidence).abs() < 1e-4);
    }

    #[test]
    fn triangulate_normalized_dlt_handles_large_offset_and_narrow_fov_13_4() {
        let mut export = synthetic_export(120.0);
        // Узкоугольная оптика (как exp_2) и сильно сдвинутая мировая СК.
        for cam in &mut export.cameras {
            cam.intrinsics.fx = 8500.0;
            cam.intrinsics.fy = 8500.0;
            cam.intrinsics.cx = 640.0;
            cam.intrinsics.cy = 400.0;
        }
        let world_shift = Vector3::new(100_000.0, -50_000.0, 200_000.0);
        let r1 = nalgebra::UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -0.5);
        export.cam_se3_rig[0] = Iso3::from_parts(
            nalgebra::Translation3::from(-world_shift),
            nalgebra::UnitQuaternion::identity(),
        );
        let c1 = world_shift + Vector3::new(120.0, 0.0, 0.0);
        export.cam_se3_rig[1] = Iso3::from_parts(
            nalgebra::Translation3::from(-(r1 * c1)),
            r1,
        );

        let truth = Point3::from(world_shift + Vector3::new(15.0, -8.0, 1500.0));
        let projections = build_projection_matrices(&export);
        let proj = |p: &Matrix3x4<f64>| {
            let q = p * truth.to_homogeneous();
            Point2::new(q.x / q.z, q.y / q.z)
        };
        let p0 = proj(&projections[0]);
        let p1 = proj(&projections[1]);

        let (pts, mask) = triangulate_points_multiple(&[vec![p0], vec![p1]], &export).unwrap();
        assert_eq!(mask, vec![true]);
        let err = (pts[0].p - truth).norm();
        assert!(err < 1e-6, "ошибка нормализованной триангуляции {err}");
    }

    #[test]
    fn triangulate_nonlinear_refinement_reduces_reprojection_error_13_4() {
        // Асимметричная перспектива (разные расстояния до камер + наклон):
        // на шумном наблюдении линейный DLT не совпадает с минимумом геометрической
        // ошибки репроекции в пикселях, а LM строго уменьшает её.
        let mut export = synthetic_export(150.0);
        let r1 = nalgebra::UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -0.65);
        let c1 = Vector3::new(150.0, 40.0, 60.0);
        export.cam_se3_rig[1] = Iso3::from_parts(nalgebra::Translation3::from(-(r1 * c1)), r1);

        let truth = Point3::new(25.0, -15.0, 220.0);
        let projections = build_projection_matrices(&export);
        let proj = |p: &Matrix3x4<f64>| {
            let q = p * truth.to_homogeneous();
            Point2::new(q.x / q.z, q.y / q.z)
        };
        let obs = [
            Point2::new(proj(&projections[0]).x + 2.5, proj(&projections[0]).y - 1.8),
            Point2::new(proj(&projections[1]).x - 1.2, proj(&projections[1]).y + 2.1),
        ];

        // Грубое начальное приближение (сырой DLT без уточнения)
        let mut a = DMatrix::zeros(4, 4);
        for (i, p) in projections.iter().enumerate() {
            for j in 0..4 {
                a[(2 * i, j)] = p[(0, j)] - obs[i].x * p[(2, j)];
                a[(2 * i + 1, j)] = p[(1, j)] - obs[i].y * p[(2, j)];
            }
        }
        let svd = SVD::new(a, true, true);
        let row = svd.v_t.unwrap().row(3).into_owned();
        let raw_dlt = Vector3::new(row[0] / row[3], row[1] / row[3], row[2] / row[3]);
        let raw_cost = reprojection_cost_sq(&raw_dlt, &projections, &obs).unwrap();

        let (pts, mask) =
            triangulate_points_multiple(&[vec![obs[0]], vec![obs[1]]], &export).unwrap();
        assert_eq!(mask, vec![true]);
        let refined_cost = reprojection_cost_sq(&pts[0].p.coords, &projections, &obs).unwrap();

        assert!(
            refined_cost < raw_cost - 1e-4,
            "уточнение должно строго снижать ошибку репроекции: refined={refined_cost}, raw_dlt={raw_cost}"
        );
    }
}
