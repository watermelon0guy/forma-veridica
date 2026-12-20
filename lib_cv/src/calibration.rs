use std::path::Path;

use calib_targets::{
    Coord,
    aruco::MarkerDetection,
    charuco::{CharucoBoard, CharucoCorner, CharucoDetection, CharucoParams},
    core::GridAlignment,
    detect::{detect_charuco_best, gray_view},
    printable::ChessboardTargetSpec,
};
use image::GrayImage;
use log::{debug, info, trace, warn};
use nalgebra::{Point2, Point3};
use vision_calibration::{
    common::RigIntrinsicsManualInit,
    core::{
        CameraParams, CorrespondenceView, DistortionParams, FxFyCxCy, NoMeta, PlanarDataset,
        ProjectionParams, RigView, RigViewObs, SensorParams, View,
    },
    optim::RobustLoss,
    planar_intrinsics::{
        self, IntrinsicsFilterOptions, PlanarIntrinsicsExport, PlanarIntrinsicsProblem,
    },
    rig_extrinsics::{
        self, RigExtrinsicsExport, RigExtrinsicsInput, RigExtrinsicsProblem,
        run_calibration, step_intrinsics_init_all_with_seed, step_rig_init, step_rig_optimize,
    },
    session::CalibrationSession,
};

use crate::calibration::charuco::{
    build_marker_homographies, detect_aruco_markers, filter_bad_charuco_corners,
    interpolate_charuco_corners, refine_charuco_corners,
};

pub mod charuco;
pub mod chessboard;
pub mod params;
pub mod report;

pub use params::{DatasetParams, DetectionParams, SolverParams};
pub use report::{
    COVERAGE_GRID_COLS, COVERAGE_GRID_ROWS, CalibrationBundle, CalibrationMetadata,
    CalibrationQualityReport, CalibratedCameraMeta, CameraQualitySummary, HoldoutSummary,
    MetrologySummary, QualityCheck, QualityStatus, ReprojSummary, RigPairGeometry,
    board_motion_px, compute_rig_pair_geometries, evaluate_board_metrology,
    evaluate_calibration_quality, evaluate_holdout_rig,
};

/// Калибровочная мишень, поддерживаемая пайплайном.
#[derive(Debug, Clone)]
pub enum CalibrationTarget {
    Charuco(CharucoBoard),
    Chessboard(ChessboardTargetSpec),
}

pub fn get_charuco_grid_first(
    charuco_board: &CharucoBoard,
    img: &GrayImage,
) -> Option<CharucoDetection> {
    let board_spec = charuco_board.spec();
    let params_sweep = CharucoParams::sweep_for_board(&board_spec);
    let view = gray_view(img);
    match detect_charuco_best(&view, &params_sweep) {
        Ok(result) => {
            trace!(
                "get_charuco_grid_first: {} corners, {} markers",
                result.corners.len(),
                result.markers.len()
            );
            Some(result)
        }
        Err(e) => {
            debug!("get_charuco_grid_first: detection error — {e}");
            None
        }
    }
}

pub fn get_charuco_marker_first(
    charuco_board: &CharucoBoard,
    img: &GrayImage,
    detection: &DetectionParams,
) -> Option<CharucoDetection> {
    let markers = detect_aruco_markers(
        img,
        &charuco_board.spec().dictionary,
        detection,
        charuco_board.spec().border_bits,
    );

    let transforms = build_marker_homographies(&charuco_board, &markers);
    if transforms.is_empty() {
        return None;
    }
    let corners =
        interpolate_charuco_corners(charuco_board, &transforms, detection.min_markers_per_corner);
    let mut corners = refine_charuco_corners(charuco_board, corners, &markers, img, detection);
    filter_bad_charuco_corners(charuco_board, &mut corners, &markers);
    if corners.is_empty() {
        None
    } else {
        Some(convert_to_charuco_result(charuco_board, &corners, markers))
    }
}

fn convert_to_charuco_result(
    board: &CharucoBoard,
    corners: &[(usize, Point2<f32>)],
    markers: Vec<MarkerDetection>,
) -> CharucoDetection {
    // Строим обратный маппинг corner_id -> Coord
    // charuco_corner_id_from_board_corner(col, row): 1-based, col ∈ 1..cols, row ∈ 1..rows
    let mut id_to_grid: std::collections::HashMap<u32, Coord> = std::collections::HashMap::new();
    for row in 1..=board.expected_inner_rows() as i32 {
        for col in 1..=board.expected_inner_cols() as i32 {
            if let Some(cid) = board.charuco_corner_id_from_board_corner(col, row) {
                id_to_grid.insert(cid, Coord::new(col, row));
            }
        }
    }

    let charuco_corners: Vec<CharucoCorner> = corners
        .iter()
        .filter_map(|(corner_id, pixel_pos)| {
            let corner_id = *corner_id as u32;
            let target_position = board.charuco_object_xy(corner_id)?;
            let grid = id_to_grid.get(&corner_id)?;
            Some(CharucoCorner::new(
                *pixel_pos,
                *grid,
                corner_id,
                target_position,
                1.0, // score
            ))
        })
        .collect();

    CharucoDetection::new(charuco_corners, markers, GridAlignment::IDENTITY)
}

pub fn calibrate_camera(
    mut correspondence_views: Vec<CorrespondenceView>,
    solver: &SolverParams,
) -> Result<PlanarIntrinsicsExport, Box<dyn std::error::Error>> {
    debug!("Калибровка камеры: {} кадров", correspondence_views.len());
    // Отдельные позы доски могут быть вырождены (доска почти в профиль, мало
    // различимых точек). Солвер сообщает номер такого вида, и раньше это
    // обрывало калибровку камеры целиком. Теперь такой вид выбрасывается.
    let max_dropped = 10usize;
    let mut dropped = 0usize;
    loop {
        match try_calibrate_camera(&correspondence_views, solver) {
            Ok(intrinsics) => return Ok(intrinsics),
            Err(e) => {
                let original_index = e
                    .downcast_ref::<DegenerateViewError>()
                    .map(|deg| deg.original_index);
                let Some(view) = original_index else {
                    return Err(e);
                };
                if view >= correspondence_views.len() || dropped >= max_dropped {
                    return Err(e);
                }
                warn!(
                    "Вид {view} вырожден ({}), исключаю из калибровки",
                    e.to_string().lines().next().unwrap_or("")
                );
                correspondence_views.remove(view);
                dropped += 1;
            }
        }
    }
}

/// Номер вырожденного вида из текста ошибки солвера.
///
/// В vision-calibration 1.5.0 формат — `pose estimation failed for cam {cam}
/// view {local}: ...`; старый `... for view {idx}: ...` оставлен как fallback.
fn pose_failed_view_index(message: &str) -> Option<usize> {
    if let Some(after_cam) = message.split("pose estimation failed for cam ").nth(1)
        && let Some((_, after_view)) = after_cam.split_once(" view ")
    {
        let digits: String = after_view
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if let Ok(index) = digits.parse() {
            return Some(index);
        }
    }
    let after = message.split("for view ").nth(1)?;
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Удаляет из `map` позиции, отмеченные в `removed`, сохраняя порядок остальных.
fn drop_indices(map: &mut Vec<usize>, removed: &[usize]) {
    let mut drop_flags = vec![false; map.len()];
    for &index in removed {
        if let Some(flag) = drop_flags.get_mut(index) {
            *flag = true;
        }
    }
    let mut position = 0usize;
    map.retain(|_| {
        let keep = !drop_flags[position];
        position += 1;
        keep
    });
}

/// Вырожденный вид, найденный в первом или втором проходе солвера.
///
/// `original_index` — позиция вида в исходном списке `correspondence_views`:
/// после фильтрации локальные номера сдвигаются (N15).
#[derive(Debug)]
struct DegenerateViewError {
    original_index: usize,
    message: String,
}

impl std::fmt::Display for DegenerateViewError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for DegenerateViewError {}

fn try_calibrate_camera(
    correspondence_views: &[CorrespondenceView],
    solver: &SolverParams,
) -> Result<PlanarIntrinsicsExport, Box<dyn std::error::Error>> {
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    // Робастная потеря и маска нужны здесь, потому что именно этот этап даёт
    // финальные интринсики: риг-пайплайн пере-оптимизацию больше не делает.
    session.update_config(|c| {
        c.optimize.reprojection_loss = RobustLoss::Huber {
            scale: RIG_ROBUST_LOSS_SCALE_PX,
        };
        if let Some(fix) = solver.fix_camera.clone() {
            c.camera.fix = fix;
        }
    })?;
    let views = corr_views_to_view_no_meta(correspondence_views.to_vec());
    let dataset = PlanarDataset::new(views)?;
    session.set_input(dataset)?;

    // Карта «локальный вид текущей сессии -> исходный вид доски».
    let mut view_map: Vec<usize> = (0..correspondence_views.len()).collect();

    // Проход 1: ошибка позы именует локальный вид, переводим его в исходный индекс.
    if let Err(e) = planar_intrinsics::run_calibration(&mut session) {
        let message = e.to_string();
        if let Some(local) = pose_failed_view_index(&message)
            && let Some(&orig) = view_map.get(local)
        {
            return Err(Box::new(DegenerateViewError {
                original_index: orig,
                message,
            }));
        }
        return Err(Box::new(e));
    }

    let mut filter_option = IntrinsicsFilterOptions::default();
    filter_option.max_reproj_error = solver.max_reproj_error;
    filter_option.min_points_per_view = solver.min_points_per_view;
    filter_option.remove_sparse_views = solver.remove_sparse_views;
    let filter_res = planar_intrinsics::step_filter(&mut session, Some(filter_option))?;
    drop_indices(&mut view_map, &filter_res.views_removed);

    // Проход 2: map уже обновлён после фильтра, поэтому локальный номер
    // переводится в исходный индекс доски.
    if let Err(e) = planar_intrinsics::run_calibration(&mut session) {
        let message = e.to_string();
        if let Some(local) = pose_failed_view_index(&message)
            && let Some(&orig) = view_map.get(local)
        {
            return Err(Box::new(DegenerateViewError {
                original_index: orig,
                message,
            }));
        }
        return Err(Box::new(e));
    }

    let intrinsics = session.export()?;

    Ok(intrinsics)
}

pub fn correspondence_view_from_charuco(
    charuco_board: &CharucoBoard,
    img: &image::ImageBuffer<image::Luma<u8>, Vec<u8>>,
    detection: &DetectionParams,
) -> Option<CorrespondenceView> {
    let charuco_detection = match get_charuco_marker_first(charuco_board, img, detection) {
        Some(charuco_det) => charuco_det,
        None => {
            return None;
        }
    };
    if charuco_detection.corners.is_empty() {
        return None;
    }
    let mut points_3d: Vec<Point3<f64>> = Vec::new();
    let mut points_2d: Vec<Point2<f64>> = Vec::new();
    for corner in &charuco_detection.corners {
        let target_position = corner.target_position;
        points_3d.push(Point3::new(
            target_position.x as f64,
            target_position.y as f64,
            0.0,
        ));
        points_2d.push(Point2::new(
            corner.position.x as f64,
            corner.position.y as f64,
        ));
    }
    debug!("ChArUco: {} углов найдено", points_3d.len());
    match CorrespondenceView::new(points_3d, points_2d) {
        Ok(view) => Some(view),
        Err(e) => {
            warn!("Ошибка CorrespondenceView: {e}");
            None
        }
    }
}

pub fn detect_target_correspondences(
    target: &CalibrationTarget,
    img: &GrayImage,
    detection: &DetectionParams,
) -> Option<CorrespondenceView> {
    match target {
        CalibrationTarget::Charuco(board) => {
            correspondence_view_from_charuco(board, img, detection)
        }
        CalibrationTarget::Chessboard(spec) => {
            chessboard::correspondence_view_from_chessboard(spec, img)
        }
    }
}

pub fn corr_views_to_view_no_meta(corr_views: Vec<CorrespondenceView>) -> Vec<View<NoMeta>> {
    corr_views
        .into_iter()
        .map(View::without_meta)
        .collect()
}

pub fn calibrate_multiple_with_charuco_from_images(
    imgs_sets: &[Vec<GrayImage>],
    charuco_board: &CharucoBoard,
    detection: &DetectionParams,
) -> Result<RigExtrinsicsExport, Box<dyn std::error::Error>> {
    debug!("Start multiple cameras calibration");
    let num_cameras = imgs_sets.len();
    debug!(
        "Количество наборов изображений для калибровки: {}.",
        imgs_sets.len()
    );
    if imgs_sets.len() < 2 {
        return Err(
            "Недостаточно камер: для калибровки требуется как минимум 2 набора изображений".into(),
        );
    }

    let num_frames = imgs_sets[0].len();

    let mut rigs = Vec::new();

    for set_num in 0..num_frames {
        let mut correspondences = Vec::new();
        for cam_idx in 0..num_cameras {
            correspondences.push(correspondence_view_from_charuco(
                charuco_board,
                &imgs_sets[cam_idx][set_num],
                detection,
            ));
        }

        let rig_view = RigView::new(RigViewObs::new(correspondences), NoMeta);

        rigs.push(rig_view);
    }

    let rig_dataset = RigExtrinsicsInput::new(rigs, num_cameras)?;

    let mut session = new_rig_session()?;
    session.set_input(rig_dataset)?;
    run_calibration(&mut session)?;
    let result = session.export()?;

    Ok(result)
}

/// Единая детекция мишени на сэмпле (N6): каждая камера детектируется ровно
/// один раз, а результат раскладывается в интринсики и rig-датасет.
pub fn record_calibration_sample(
    rigs: &mut Vec<RigView<NoMeta>>,
    correspondence_views: &mut Vec<Vec<Option<CorrespondenceView>>>,
    cams_imgs: &[GrayImage],
    target: &CalibrationTarget,
    detection: &DetectionParams,
    dataset: &DatasetParams,
) {
    let raw: Vec<Option<CorrespondenceView>> = cams_imgs
        .iter()
        .map(|img| detect_target_correspondences(target, img, detection))
        .collect();
    record_detected_views(rigs, correspondence_views, raw, dataset);
}

/// Раскладывает уже найденные покамерные наблюдения в два датасета.
///
/// Интринсики получают кадр безусловно, но слабые наблюдения отбрасываются
/// покамерно. Rig-кадр добавляется, если после этого фильтра валидных камер
/// не меньше `min_cameras_per_frame`; слабые камеры попадают в rig как `None`
/// (8.4), поэтому одна плохая детекция не выбрасывает весь кадр.
pub fn record_detected_views(
    rigs: &mut Vec<RigView<NoMeta>>,
    correspondence_views: &mut Vec<Vec<Option<CorrespondenceView>>>,
    raw: Vec<Option<CorrespondenceView>>,
    dataset: &DatasetParams,
) {
    let views: Vec<Option<CorrespondenceView>> = raw
        .into_iter()
        .map(|view| view.filter(|cv| cv.points_2d.len() >= dataset.min_corners_per_view))
        .collect();
    let valid_cams = views.iter().filter(|view| view.is_some()).count();
    if valid_cams >= dataset.min_cameras_per_frame {
        rigs.push(RigView::new(RigViewObs::new(views.clone()), NoMeta));
    }
    correspondence_views.push(views);
}

/// Порог Хубера в пикселях: остатки <= scale считаются нормальным шумом
/// (вес 1), дальше вес падает как scale/|r| — выброс не отбрасывается, но
/// теряет право диктовать параметры. Хардкод до первого A/B на exp_2, как у
/// параллакс-гейта 2° в reconstruction.rs.
const RIG_ROBUST_LOSS_SCALE_PX: f64 = 1.0;

/// Сессия риг-калибровки с включённой робастной потерей.
///
/// Без неё все стадии оценивания (пер-камерная ре-оптимизация и риг-BA)
/// минимизируют обычную сумму квадратов: углы, размеченные или уточнённые
/// с ошибкой (6.11, N1, 6.1), тянут K и дисторсию пропорционально своей
/// ошибке — отсюда k2 = -22 в exp_2 при mean 0.25 px.
fn new_rig_session() -> Result<CalibrationSession<RigExtrinsicsProblem>, Box<dyn std::error::Error>>
{
    let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
    session.update_config(|c| {
        let loss = RobustLoss::Huber {
            scale: RIG_ROBUST_LOSS_SCALE_PX,
        };
        c.intrinsics_optimize.reprojection_loss = loss;
        c.rig.reprojection_loss = loss;
        // В vision-calibration 1.5 дефолт перевёрнут на true. Держим false,
        // чтобы rig BA не затирал фильтрованные пер-камерные интринсики (8.1).
        c.rig.refine_intrinsics = false;
        c.rig.refine_sensor = false;
    })?;
    Ok(session)
}

fn log_camera_params(index: usize, cam: &CameraParams) {
    let k = cam.intrinsics.k_matrix();
    match &cam.distortion {
        DistortionParams::BrownConrady5 { params } => {
            info!(
                "Камера {index}: fx={:.1} fy={:.1} cx={:.1} cy={:.1} k1={:.4} k2={:.4}",
                k[(0, 0)],
                k[(1, 1)],
                k[(0, 2)],
                k[(1, 2)],
                params.k1,
                params.k2
            );
        }
        other => {
            info!(
                "Камера {index}: fx={:.1} fy={:.1} cx={:.1} cy={:.1} dist={other:?}",
                k[(0, 0)],
                k[(1, 1)],
                k[(0, 2)],
                k[(1, 2)],
            );
        }
    }
}

fn log_rig_residual_stats(export: &RigExtrinsicsExport) {
    let residuals = &export.diagnostics.per_feature_residuals.target;
    let mut all_errors: Vec<f64> = residuals.iter().filter_map(|r| r.error_px).collect();
    if all_errors.is_empty() {
        return;
    }
    log_error_quantiles("RigExtrinsic (all)", &mut all_errors);

    for cam_idx in 0..export.cameras.len() {
        let mut cam_errors: Vec<f64> = residuals
            .iter()
            .filter(|r| r.camera == cam_idx)
            .filter_map(|r| r.error_px)
            .collect();
        if !cam_errors.is_empty() {
            log_error_quantiles(&format!("RigExtrinsic (cam {cam_idx})"), &mut cam_errors);
        }
    }
}

fn log_error_quantiles(label: &str, errors: &mut [f64]) {
    errors.sort_by(|a, b| a.total_cmp(b));
    let n = errors.len();
    let mean = errors.iter().sum::<f64>() / n as f64;
    let median = errors[n / 2];
    let p95 = errors[((n - 1) * 95) / 100];
    let max = errors[n - 1];
    info!(
        "{label}: mean={mean:.3} median={median:.3} p95={p95:.3} max={max:.3} n={n}"
    );
}

pub fn calibrate_multiple(
    rigs: Vec<RigView<NoMeta>>,
) -> Result<RigExtrinsicsExport, Box<dyn std::error::Error>> {
    debug!("Start multiple cameras calibration");
    let num_cameras = match rigs.get(0) {
        Some(it) => it,
        None => return Err("Ошибка получения количества камер из наборов изображений".into()),
    }
    .obs
    .cameras
    .len();

    let num_frames = rigs.len();
    debug!("Камер: {num_cameras}, кадров: {num_frames}");

    if num_cameras < 2 {
        return Err(
            "Недостаточно камер: для калибровки требуется как минимум 2 набора изображений".into(),
        );
    }

    let rig_dataset = RigExtrinsicsInput::new(rigs, num_cameras)?;

    let mut session = new_rig_session()?;
    session.set_input(rig_dataset)?;
    rig_extrinsics::run_calibration(&mut session)?;
    let result = session.export()?;

    // Диагностика
    for (i, cam) in result.cameras.iter().enumerate() {
        log_camera_params(i, cam);
    }
    info!("mean_reproj_error: {:.2} px", result.mean_reproj_error);

    Ok(result)
}

pub fn calibrate_multiple_with_inrinsics(
    rigs: Vec<RigView<NoMeta>>,
    intrinsics: Vec<PlanarIntrinsicsExport>,
) -> Result<RigExtrinsicsExport, Box<dyn std::error::Error>> {
    debug!("Start multiple cameras calibration");
    let num_cameras = match rigs.get(0) {
        Some(it) => it,
        None => return Err("Ошибка получения количества камер из наборов изображений".into()),
    }
    .obs
    .cameras
    .len();

    let num_frames = rigs.len();
    debug!("Камер: {num_cameras}, кадров: {num_frames}");

    if num_cameras < 2 {
        return Err(
            "Недостаточно камер: для калибровки требуется как минимум 2 набора изображений".into(),
        );
    }

    check_rig_connectivity(&rigs, num_cameras)?;

    let rig_dataset = RigExtrinsicsInput::new(rigs, num_cameras)?;
    let k_vec: Vec<FxFyCxCy<f64>> = intrinsics.iter().map(|r| r.camera.intrinsics).collect();
    let d_vec: Vec<DistortionParams> = intrinsics
        .iter()
        .map(|r| r.camera.distortion.clone())
        .collect();

    let mut session = new_rig_session()?;
    session.set_input(rig_dataset)?;

    let mut manual = RigIntrinsicsManualInit::default();
    manual.per_cam_intrinsics = Some(k_vec);
    manual.per_cam_distortion = Some(d_vec);

    step_intrinsics_init_all_with_seed(&mut session, manual, None)?;
    // Пере-оптимизацию интринсиков здесь намеренно НЕ делаем: она идёт по
    // нефильтрованным rig views с захардкоженной полностью свободной маской
    // (steps.rs:347-352), т.е. затирает и фильтр max_reproj_error, и маску из
    // SolverParams. Финальными остаются интринсики пер-камерного этапа
    // (calibrate_camera), где потеря робастная и маска настраивается.
    // step_intrinsics_init_all_with_seed сам заполняет per_cam_target_poses,
    // поэтому step_rig_init ниже работает без пропущенной стадии.
    step_rig_init(&mut session, None)?;
    step_rig_optimize(&mut session, None)?;
    let result: RigExtrinsicsExport = session.export()?;

    // Диагностика квантилей репроекции по остаткам риг-модели (8.5/8.6).
    log_rig_residual_stats(&result);

    // Диагностика результата — те же ключевые метрики, что и в calibrate_multiple
    for (i, cam) in result.cameras.iter().enumerate() {
        log_camera_params(i, cam);
    }
    info!("mean_reproj_error: {:.2} px", result.mean_reproj_error);

    Ok(result)
}

/// Проверяет связность рига по общим видам доски (8.4).
///
/// У каждой камеры должно быть не меньше трёх валидных rig-видов, а граф
/// co-visibility (камеры `i` и `j` связаны, если хотя бы в одном rig-виде
/// обе наблюдают доску) должен быть связен от камеры 0. Иначе часть рига
/// не откалибруется: её поза не определяется без цепочки перекрытий.
pub fn check_rig_connectivity(
    rig_views: &[RigView<NoMeta>],
    num_cameras: usize,
) -> Result<(), String> {
    if num_cameras < 2 {
        return Err(format!(
            "Недостаточно камер для калибровки рига: требуется минимум 2, передано {num_cameras}"
        ));
    }
    if rig_views.is_empty() {
        return Err("Нет ни одного rig-вида для проверки связности камер".to_owned());
    }

    let mut valid_views_per_camera = vec![0usize; num_cameras];
    for view in rig_views {
        for (camera, count) in valid_views_per_camera.iter_mut().enumerate() {
            if view
                .obs
                .cameras
                .get(camera)
                .is_some_and(|observation| observation.is_some())
            {
                *count += 1;
            }
        }
    }
    for (camera, &count) in valid_views_per_camera.iter().enumerate() {
        if count < 3 {
            return Err(format!(
                "Камера {camera}: только {count} валидных rig-видов (нужно минимум 3) — недостаточно для определения позы в риге"
            ));
        }
    }

    let mut adjacency = vec![Vec::new(); num_cameras];
    for view in rig_views {
        let visible: Vec<usize> = (0..num_cameras)
            .filter(|&camera| {
                view.obs
                    .cameras
                    .get(camera)
                    .is_some_and(|observation| observation.is_some())
            })
            .collect();
        for (index, &first) in visible.iter().enumerate() {
            for &second in &visible[index + 1..] {
                if !adjacency[first].contains(&second) {
                    adjacency[first].push(second);
                    adjacency[second].push(first);
                }
            }
        }
    }

    let mut visited = vec![false; num_cameras];
    let mut queue = std::collections::VecDeque::new();
    visited[0] = true;
    queue.push_back(0usize);
    while let Some(camera) = queue.pop_front() {
        for &neighbor in &adjacency[camera] {
            if !visited[neighbor] {
                visited[neighbor] = true;
                queue.push_back(neighbor);
            }
        }
    }
    let unreachable: Vec<usize> = (0..num_cameras)
        .filter(|&camera| !visited[camera])
        .collect();
    if !unreachable.is_empty() {
        return Err(format!(
            "Камеры {unreachable:?} не связаны общими видами доски с остальным ригом (нет цепочки перекрытий до камеры 0)"
        ));
    }
    Ok(())
}

/// Сохраняет данные, необходимые для реконструкции, без огромного списка
/// остатков каждой отдельной точки. Полная диагностика может содержать больше
/// 65 536 элементов, что превышает лимит последовательности `serde_yml`.
pub fn save_calibration_to_yaml(
    path: &Path,
    calibration: &RigExtrinsicsExport,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut compact = calibration.clone();
    compact.diagnostics.per_feature_residuals = Default::default();
    compact.diagnostics.image_manifest = None;
    let yaml = serde_yml::to_string(&compact)?;
    std::fs::write(path, yaml)?;
    Ok(())
}

/// Сохраняет полный артефакт калибровки (экспорт + метаданные + отчёт о качестве).
///
/// Диагностика компактизируется так же, как в `save_calibration_to_yaml`:
/// огромные списки остатков и манифест изображений не нужны реконструкции и
/// могут превысить лимит последовательности `serde_yml`.
pub fn save_calibration_bundle(
    path: &Path,
    bundle: &CalibrationBundle,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut compact = bundle.clone();
    compact.export.diagnostics.per_feature_residuals = Default::default();
    compact.export.diagnostics.image_manifest = None;
    let yaml = serde_yml::to_string(&compact)?;
    std::fs::write(path, yaml)?;
    Ok(())
}

/// Проверяет, что все камеры экспорта используют модель pinhole без наклона
/// сенсора (16.3): реконструкция строит `K [R|t]` и не поддерживает Scheimpflug
/// или иные модели проекции.
pub fn validate_pinhole_export(export: &RigExtrinsicsExport) -> Result<(), String> {
    for (i, cam) in export.cameras.iter().enumerate() {
        if !matches!(cam.projection, ProjectionParams::Pinhole) {
            return Err(format!(
                "Камера {i}: неподдерживаемая модель проекции {:?} (поддерживается только Pinhole)",
                cam.projection
            ));
        }
        if !matches!(cam.sensor, SensorParams::Identity) {
            return Err(format!(
                "Камера {i}: неподдерживаемая модель сенсора {:?} (наклонный сенсор Scheimpflug не поддерживается реконструкцией)",
                cam.sensor
            ));
        }
    }
    Ok(())
}

pub fn load_calibration_from_yaml(
    path: &Path,
) -> Result<RigExtrinsicsExport, Box<dyn std::error::Error>> {
    load_calibration_bundle(path).map(|bundle| bundle.export)
}

/// Загружает либо полный `CalibrationBundle`, либо старый голый
/// `RigExtrinsicsExport` (оборачивая его в bundle без метаданных и качества).
///
/// Перед десериализацией из YAML удаляются поля `per_feature_residuals`
/// (внутри `export.diagnostics` и на верхнем уровне старого формата), чтобы
/// старые файлы с огромными списками остатков не ломали `serde_yml`.
pub fn load_calibration_bundle(
    path: &Path,
) -> Result<CalibrationBundle, Box<dyn std::error::Error>> {
    let yaml = std::fs::read_to_string(path)?;
    if yaml_has_top_level_field(&yaml, "export") {
        let bundle: CalibrationBundle = serde_yml::from_str(&yaml)?;
        validate_pinhole_export(&bundle.export)?;
        Ok(bundle)
    } else {
        let compact_yaml = remove_top_level_yaml_field(&yaml, "per_feature_residuals");
        let export: RigExtrinsicsExport = serde_yml::from_str(&compact_yaml)?;
        validate_pinhole_export(&export)?;
        Ok(CalibrationBundle {
            export,
            metadata: None,
            quality: None,
        })
    }
}

/// Есть ли поле с указанным именем на верхнем уровне YAML-документа.
fn yaml_has_top_level_field(yaml: &str, field: &str) -> bool {
    let key = format!("{field}:");
    yaml.lines().any(|line| {
        let content = line.trim_end_matches('\r');
        !content.starts_with([' ', '\t']) && content.trim_end().starts_with(&key)
    })
}

fn remove_top_level_yaml_field(yaml: &str, field: &str) -> String {
    let key = format!("{field}:");
    let mut output = String::with_capacity(yaml.len());
    let mut skipping = false;

    for line in yaml.split_inclusive('\n') {
        let content = line.trim_end_matches(['\r', '\n']);
        let is_top_level = !content.starts_with([' ', '\t']);

        if !skipping && is_top_level && content.trim_end() == key {
            skipping = true;
            continue;
        }

        if skipping {
            if content.is_empty() || !is_top_level {
                continue;
            }
            skipping = false;
        }

        output.push_str(line);
    }

    output
}

#[cfg(test)]
mod yaml_tests {
    use super::remove_top_level_yaml_field;

    #[test]
    fn removes_only_requested_top_level_block() {
        let yaml = "kind: rig_extrinsics\nper_feature_residuals:\n  target:\n    - error_px: 1.0\n  laser: []\nimage_manifest: null\n";
        assert_eq!(
            remove_top_level_yaml_field(yaml, "per_feature_residuals"),
            "kind: rig_extrinsics\nimage_manifest: null\n"
        );
    }

    #[test]
    fn preserves_nested_fields_with_the_same_name() {
        let yaml = "outer:\n  per_feature_residuals:\n    target: []\nnext: 1\n";
        assert_eq!(
            remove_top_level_yaml_field(yaml, "per_feature_residuals"),
            yaml
        );
    }

    #[test]
    fn rejects_scheimpflug_sensor_in_calibration_yaml_16_3() {
        use super::{load_calibration_from_yaml, validate_pinhole_export};
        use vision_calibration::rig_extrinsics::RigExtrinsicsExport;

        let yaml = r#"kind: rig_extrinsics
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
"#;
        let export: RigExtrinsicsExport =
            serde_yml::from_str(yaml).expect("parse scheimpflug export");

        let err = validate_pinhole_export(&export)
            .expect_err("Scheimpflug сенсор должен отклоняться (16.3)");
        assert!(err.contains("Scheimpflug"));

        let path = std::env::temp_dir().join(format!(
            "fv_scheimpflug_16_3_{}.yaml",
            std::process::id()
        ));
        std::fs::write(&path, yaml).expect("write temp yaml");
        let load_err = load_calibration_from_yaml(&path)
            .expect_err("load_calibration_from_yaml должен отклонять Scheimpflug");
        let _ = std::fs::remove_file(&path);
        assert!(load_err.to_string().contains("Scheimpflug"));
    }
}

#[cfg(test)]
mod robust_loss_tests {
    use super::{RIG_ROBUST_LOSS_SCALE_PX, new_rig_session};
    use vision_calibration::optim::RobustLoss;

    /// 8.1: солвер обязан работать с робастной потерей, а не с суммой квадратов,
    /// и не пере-оптимизировать интринсики в rig BA.
    #[test]
    fn rig_session_uses_huber_by_default() {
        let session = new_rig_session().expect("сессия создаётся");
        let cfg = session.config();
        match cfg.rig.reprojection_loss {
            RobustLoss::Huber { scale } => assert_eq!(scale, RIG_ROBUST_LOSS_SCALE_PX),
            other => panic!("ожидался Huber, получено {other:?}"),
        }
        match cfg.intrinsics_optimize.reprojection_loss {
            RobustLoss::Huber { scale } => assert_eq!(scale, RIG_ROBUST_LOSS_SCALE_PX),
            other => panic!("ожидался Huber, получено {other:?}"),
        }
        assert!(!cfg.rig.refine_intrinsics);
    }
}

#[cfg(test)]
mod n6_tests {
    use super::{DatasetParams, record_detected_views};
    use nalgebra::{Point2, Point3};
    use vision_calibration::core::{CorrespondenceView, NoMeta, RigView};

    fn make_view(corners: usize) -> CorrespondenceView {
        let points_3d = (0..corners)
            .map(|i| Point3::new(i as f64, 0.0, 0.0))
            .collect();
        let points_2d = (0..corners)
            .map(|i| Point2::new(i as f64, 0.0))
            .collect();
        CorrespondenceView::new(points_3d, points_2d).expect("валидный вид")
    }

    #[test]
    fn record_detected_views_matches_intrinsics_and_rig_semantics() {
        let dataset = DatasetParams {
            min_corners_per_view: 4,
            min_cameras_per_frame: 2,
            ..DatasetParams::default()
        };
        let mut rigs: Vec<RigView<NoMeta>> = Vec::new();
        let mut views: Vec<Vec<Option<CorrespondenceView>>> = Vec::new();

        // Кадр 1: одна слабая камера и одна сильная. В интринсики попадает
        // только сильная, в rig кадр не попадает: valid_cams = 1 < 2.
        record_detected_views(
            &mut rigs,
            &mut views,
            vec![Some(make_view(2)), Some(make_view(8))],
            &dataset,
        );
        assert_eq!(views.len(), 1);
        assert!(views[0][0].is_none());
        assert_eq!(views[0][1].as_ref().map(|v| v.len()), Some(8));
        assert!(rigs.is_empty());

        // Кадр 2: одна сильная камера при min_cameras_per_frame = 2.
        // В интринсики кадр попадает, в rig — нет.
        record_detected_views(
            &mut rigs,
            &mut views,
            vec![Some(make_view(8)), None],
            &dataset,
        );
        assert_eq!(views.len(), 2);
        assert_eq!(views[1][0].as_ref().map(|v| v.len()), Some(8));
        assert!(views[1][1].is_none());
        assert!(rigs.is_empty());

        // Кадр 3: две сильные камеры попадают в оба датасета.
        record_detected_views(
            &mut rigs,
            &mut views,
            vec![Some(make_view(8)), Some(make_view(8))],
            &dataset,
        );
        assert_eq!(views.len(), 3);
        assert!(views[2].iter().all(|v| v.is_some()));
        assert_eq!(rigs.len(), 1);
        assert_eq!(rigs[0].obs.cameras.len(), 2);
        assert!(rigs[0].obs.cameras.iter().all(|v| v.is_some()));

        // Кадр 4 (8.4): три камеры, третья видит всего 2 угла. Слабая камера
        // становится None, но кадр попадает в rig как [Some, Some, None].
        record_detected_views(
            &mut rigs,
            &mut views,
            vec![
                Some(make_view(8)),
                Some(make_view(8)),
                Some(make_view(2)),
            ],
            &dataset,
        );
        assert_eq!(views.len(), 4);
        assert!(views[3][0].is_some());
        assert!(views[3][1].is_some());
        assert!(views[3][2].is_none());
        assert_eq!(rigs.len(), 2);
        assert_eq!(rigs[1].obs.cameras.len(), 3);
        assert!(rigs[1].obs.cameras[0].is_some());
        assert!(rigs[1].obs.cameras[1].is_some());
        assert!(rigs[1].obs.cameras[2].is_none());
    }
}

#[cfg(test)]
mod rig_connectivity_tests {
    use super::check_rig_connectivity;
    use nalgebra::{Point2, Point3};
    use vision_calibration::core::{CorrespondenceView, NoMeta, RigView, RigViewObs};

    fn make_view(corners: usize) -> CorrespondenceView {
        let points_3d = (0..corners)
            .map(|i| Point3::new(i as f64, 0.0, 0.0))
            .collect();
        let points_2d = (0..corners)
            .map(|i| Point2::new(i as f64, 0.0))
            .collect();
        CorrespondenceView::new(points_3d, points_2d).expect("валидный вид")
    }

    fn rig_view(visible: &[usize], num_cameras: usize) -> RigView<NoMeta> {
        let cameras = (0..num_cameras)
            .map(|camera| {
                visible
                    .contains(&camera)
                    .then(|| make_view(8))
            })
            .collect();
        RigView::new(RigViewObs::new(cameras), NoMeta)
    }

    /// 8.4: цепочка cam0-cam1-cam2 без прямого перекрытия cam0-cam2 связна.
    #[test]
    fn accepts_chain_of_overlaps_without_direct_cam0_cam2() {
        let mut views = Vec::new();
        for _ in 0..3 {
            views.push(rig_view(&[0, 1], 3));
        }
        for _ in 0..3 {
            views.push(rig_view(&[1, 2], 3));
        }
        assert!(check_rig_connectivity(&views, 3).is_ok());
    }

    /// 8.4: камера 2 без общих видов с остальным ригом должна называться в ошибке.
    #[test]
    fn rejects_isolated_camera_and_names_it() {
        let mut views = Vec::new();
        for _ in 0..3 {
            views.push(rig_view(&[0, 1], 3));
        }
        for _ in 0..3 {
            views.push(rig_view(&[2], 3));
        }
        let err = check_rig_connectivity(&views, 3)
            .expect_err("изолированная камера 2 должна отклоняться");
        assert!(
            err.contains("Камеры [2]"),
            "ожидалось перечисление изолированных камер, получено: {err}"
        );
    }

    /// 8.4: у камеры 2 всего 2 валидных rig-вида (меньше трёх) — ошибка.
    #[test]
    fn rejects_camera_with_fewer_than_three_views() {
        let mut views = Vec::new();
        for _ in 0..3 {
            views.push(rig_view(&[0, 1], 3));
        }
        for _ in 0..2 {
            views.push(rig_view(&[1, 2], 3));
        }
        let err = check_rig_connectivity(&views, 3)
            .expect_err("камера с двумя видами должна отклоняться");
        assert!(
            err.contains("Камера 2") && err.contains("только 2"),
            "ожидалось сообщение о камере 2 и двух видах, получено: {err}"
        );
    }
}

#[cfg(test)]
mod n15_tests {
    use super::{drop_indices, pose_failed_view_index};

    /// N15: 1.5.0 именует вид как `... for cam {cam} view {local}`, старый
    /// формат `... for view {idx}` должен остаться запасным разбором.
    #[test]
    fn pose_failed_view_index_parses_v15_and_legacy_messages() {
        assert_eq!(
            pose_failed_view_index(
                "pose estimation failed for cam 1 view 247: homography is degenerate"
            ),
            Some(247)
        );
        assert_eq!(
            pose_failed_view_index("failed to recover pose for view 12: bad pose"),
            Some(12)
        );
        assert_eq!(pose_failed_view_index("другая ошибка без номера вида"), None);
    }

    /// N15: после фильтрации локальный индекс второго прохода должен
    /// переводиться в исходный индекс доски, а не удаляться по старой позиции.
    #[test]
    fn drop_indices_remaps_second_pass_view_to_original_index() {
        let mut map: Vec<usize> = (0..6).collect();
        drop_indices(&mut map, &[1, 3]);
        assert_eq!(map, vec![0, 2, 4, 5]);
        // Во втором проходе local_idx = 2 — это исходный вид 4, а не 2.
        assert_eq!(map[2], 4);
    }
}
