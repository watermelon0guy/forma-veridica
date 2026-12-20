use lib_cv::calibration::{
    CalibrationBundle, CalibratedCameraMeta, CalibrationMetadata, HoldoutSummary,
    board_motion_px, calibrate_camera, calibrate_multiple_with_inrinsics,
    detect_target_correspondences, evaluate_board_metrology, evaluate_calibration_quality,
    evaluate_holdout_rig, record_detected_views,
};
use lib_cv::dic::{DicImage, IcgnLosses, IcgnTracker};
use lib_cv::reconstruction::{
    MatchOptions, PointCloud, add_color_to_point_cloud_multiview,
    filter_point_cloud_by_confidence, filter_tracks_by_epipolar, match_multiview_seeds,
    save_point_cloud_with_pts, triangulate_points_variable, undistort_points,
};
use lib_cv::tracking::{
    Track, TrackLosses, TrackPoint3d, TrackTableWriter, build_pyramids, track_from_anchor,
};
use lib_cv::roi::RoiRegion;
use lib_cv::video::{Advance, VideoError, VideoPlayer};
use log::{debug, info, warn};
use nalgebra::{Point2, Point3};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use vision_calibration::core::{CameraModel, CorrespondenceView, Iso3, NoMeta, RigView};
use vision_calibration::rig_extrinsics::RigExtrinsicsExport;

use crate::config::{CalibrationConfig, ReconstructionConfig, TrackerKind};
use crate::summary::{
    IcgnLossSummary, IcgnStepLosses, LossSummary, PerSampleSummary, Quantiles,
    ReconstructionSummary, StepLosses, build_track_lifetimes,
};

/// Структурированное сообщение о прогрессе фоновой операции (калибровка / реконструкция).
#[derive(Debug, Clone)]
pub struct ProgressUpdate {
    /// Доля выполнения в диапазоне `0.0..=1.0`.
    pub fraction: f32,
    /// Читаемое описание текущего этапа на русском.
    pub stage: String,
}

impl ProgressUpdate {
    pub fn new(fraction: f32, stage: impl Into<String>) -> Self {
        Self {
            fraction: fraction.clamp(0.0, 1.0),
            stage: stage.into(),
        }
    }
}

/// Ошибка выполнения пайплайна с явным различением отмены пользователем и сбоя.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunError {
    Cancelled,
    Failed(String),
}

impl RunError {
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => write!(f, "Операция отменена пользователем"),
            Self::Failed(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for RunError {}

impl From<String> for RunError {
    fn from(value: String) -> Self {
        Self::Failed(value)
    }
}

impl From<&str> for RunError {
    fn from(value: &str) -> Self {
        Self::Failed(value.to_owned())
    }
}

fn check_cancelled(cancel: &AtomicBool) -> Result<(), RunError> {
    if cancel.load(Ordering::Relaxed) {
        Err(RunError::Cancelled)
    } else {
        Ok(())
    }
}

/// Один сид кадра 0 для визуального предпросмотра в редакторе ROI.
#[derive(Debug, Clone)]
pub struct SeedPreviewPoint {
    /// Координата на кадре камеры 0 (наблюдённая или спроецированная для 3+ камер).
    pub cam0_px: [f32; 2],
    /// Попала ли точка внутрь текущего ROI.
    pub in_roi: bool,
    /// Прошла ли точка триангуляцию, `min_confidence` и коридор глубин.
    pub passed: bool,
    /// Глубина по оси Z камеры 0 (мм), если триангуляция успешна.
    pub depth_mm: Option<f64>,
    /// Уверенность триангуляции.
    pub confidence: f32,
}

/// Результат быстрого предпросмотра SIFT-сидов на кадре 0.
#[derive(Debug, Clone)]
pub struct SeedPreview {
    pub keypoint_counts: Vec<usize>,
    pub raw_matches: usize,
    pub inside_roi: usize,
    pub passed_filters: usize,
    pub points: Vec<SeedPreviewPoint>,
    pub depth_quantiles_mm: Option<Quantiles>,
    /// Если `N == 2` и матчей 0, подсказка с числом матчей при обратном порядке камер.
    pub swapped_hint: Option<usize>,
}
/// План выборки: ось времени строится по **фактическим** кадрам опорной камеры.
///
/// Раньше сетка целей была синтетической (`offset + k·шаг`), и в клипах с
/// дефицитом пакетов (exp_2 — половина межкадровых интервалов удвоена) цель
/// регулярно попадала в дырку: сэмпл пропадал, причём именно в рваных участках.
struct SamplePlan {
    /// Камера, по кадрам которой идёт отсчёт (у неё меньше всего кадров).
    reference: usize,
    step_frames: u64,
    /// Радиус поиска пары для остальных камер.
    search_window_micros: i64,
    /// Порог приёмки пары по скосу времени между камерами.
    max_skew_micros: i64,
    offsets_micros: Vec<i64>,
}

impl SamplePlan {
    fn new(
        frame_step: u64,
        fps_per_camera: &[f32],
        total_frames: &[u64],
        offsets_seconds: impl IntoIterator<Item = f64>,
        pair_search_frames: f64,
        max_pair_skew_ms: f64,
    ) -> Result<Self, String> {
        let mut min_fps = f32::INFINITY;
        for fps in fps_per_camera {
            if *fps > 0.0 && *fps < min_fps {
                min_fps = *fps;
            }
        }
        if !min_fps.is_finite() || min_fps <= 0.0 {
            return Err("Не удалось определить частоту кадров хотя бы одной камеры".into());
        }
        let frame_interval = (1e6 / min_fps as f64) as i64;
        if frame_interval <= 0 {
            return Err("Некорректная частота кадров".into());
        }
        if !(pair_search_frames > 0.0) || !pair_search_frames.is_finite() {
            return Err("pair_search_frames должен быть положительным числом".into());
        }
        if !(max_pair_skew_ms > 0.0) || !max_pair_skew_ms.is_finite() {
            return Err("max_pair_skew_ms должен быть положительным числом".into());
        }
        // Опорная — ВСЕГДА камера 0: она главная, и все метки времени в
        // артефактах (tracks.csv) должны быть в её шкале. Выбор «камеры с
        // меньшим числом кадров» приводил к тому, что таблица писалась в шкале
        // второй камеры, и видео основной камеры искалось не на том времени.
        let _ = total_frames;
        let reference = 0usize;
        let max_skew_micros = (max_pair_skew_ms * 1000.0).round() as i64;
        // Окно поиска не может быть уже порога приёмки: иначе кадр со скосом
        // в пределах max_pair_skew возвращался бы как Gap и порог не работал.
        let search_window_micros =
            ((pair_search_frames * frame_interval as f64).round() as i64).max(max_skew_micros);
        Ok(Self {
            reference,
            step_frames: frame_step.max(1),
            search_window_micros,
            max_skew_micros,
            offsets_micros: offsets_seconds
                .into_iter()
                .map(|s| (s * 1e6) as i64)
                .collect(),
        })
    }
}

/// Результат одного шага выборки.
enum SampleOutcome {
    Sample {
        images: Vec<image::DynamicImage>,
        /// Скос между камерами на этом сэмпле.
        skew_micros: i64,
        /// PTS кадра опорной камеры.
        pts_micros: i64,
    },
    Gap {
        reason: String,
    },
    EndOfStream,
}

/// Состояние выбранного в конфиге трекера.
enum TrackerState {
    Lk {
        anchor_pyramids: Vec<Vec<image::GrayImage>>,
        total_losses: TrackLosses,
    },
    Icgn {
        tracker: IcgnTracker,
        prev_dic: Vec<DicImage>,
        last_zncc: Vec<Vec<Option<f32>>>,
        total_losses: IcgnLosses,
    },
}

/// Цель для камеры `cam`: тот же момент содержимого, что у опорной, но в её
/// собственной шкале PTS (офсеты камер сдвигают оси).
fn pair_target(plan: &SamplePlan, cam: usize, t_ref: i64) -> i64 {
    plan.offsets_micros[cam] + (t_ref - plan.offsets_micros[plan.reference])
}

/// Проходит ли скос порог приёмки пары.
fn skew_accepted(plan: &SamplePlan, skew_micros: i64) -> bool {
    skew_micros <= plan.max_skew_micros
}

/// Взять текущий кадр опорной камеры и ближайшие к нему кадры остальных.
///
/// Скос — фактическая разница PTS между кадрами камер, а не расстояние каждой
/// из них до синтетической цели: только он превращается в ошибку глубины.
fn next_sample(players: &mut [VideoPlayer], plan: &SamplePlan) -> Result<SampleOutcome, String> {
    let reference = plan.reference;
    let Some(t_ref) = players[reference].current_pts_micros() else {
        return Err("Опорная камера не сообщает PTS кадра".into());
    };
    let mut skew_micros = 0i64;
    // Офсеты камер сдвигают их собственные оси: цель для каждой камеры — тот же
    // момент содержимого, что у опорной, но в её шкале PTS.
    for cam in 0..players.len() {
        if cam == reference {
            continue;
        }
        let target = pair_target(plan, cam, t_ref);
        match players[cam]
            .frame_nearest(target, plan.search_window_micros)
            .map_err(|e| e.to_string())?
        {
            Advance::Frame { pts_micros } => {
                let Some(pts) = pts_micros else {
                    return Err(format!("Камера {cam} не сообщает PTS кадра"));
                };
                let skew = (pts - target).abs();
                if !skew_accepted(plan, skew) {
                    return Ok(SampleOutcome::Gap {
                        reason: format!("камера {cam}: скос {:.1} мс", skew as f64 / 1e3),
                    });
                }
                skew_micros = skew_micros.max(skew);
            }
            Advance::Gap {
                got_micros,
                target_micros,
            } => {
                return Ok(SampleOutcome::Gap {
                    reason: format!(
                        "камера {cam}: у цели {:.1} мс ближайший кадр {:.1} мс",
                        target_micros as f64 / 1e3,
                        got_micros as f64 / 1e3
                    ),
                });
            }
            Advance::EndOfStream => return Ok(SampleOutcome::EndOfStream),
        }
    }
    let images = players
        .iter()
        .map(|p| p.dynamic_image().clone())
        .collect::<Vec<_>>();
    Ok(SampleOutcome::Sample {
        images,
        skew_micros,
        pts_micros: t_ref,
    })
}

/// Сдвинуть опорную камеру на `step_frames` фактических кадров.
/// `false` — поток закончился.
fn advance_reference(players: &mut [VideoPlayer], plan: &SamplePlan) -> Result<bool, String> {
    for _ in 0..plan.step_frames {
        match players[plan.reference].update_frame() {
            Ok(()) => {}
            Err(VideoError::EndOfStream) => return Ok(false),
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(true)
}

/// Гистограмма фактического скоса: по ней и выбирается `max_pair_skew_ms`.
fn log_skew_stats(skews: &mut [i64]) {
    if skews.is_empty() {
        return;
    }
    skews.sort_unstable();
    let n = skews.len();
    info!(
        "Скос времени между камерами, мс: медиана {:.1}, p95 {:.1}, max {:.1} (n={n})",
        skews[n / 2] as f64 / 1e3,
        skews[(n * 95) / 100] as f64 / 1e3,
        skews[n - 1] as f64 / 1e3
    );
}

/// Полный прогон калибровки по конфигу: чтение видео, детекция ChArUco,
/// покамерная калибровка интринсиков, финальная калибровка рига и отчёт о
/// качестве с метаданными.
pub fn run_calibration(
    config: &CalibrationConfig,
    on_progress: &mut dyn FnMut(f32),
) -> Result<CalibrationBundle, String> {
    let cancel = AtomicBool::new(false);
    let mut adapter = |u: ProgressUpdate| on_progress(u.fraction);
    run_calibration_with_cancel(config, &cancel, &mut adapter).map_err(|e| e.to_string())
}

/// Полный прогон калибровки с текстовым статусом этапов и поддержкой отмены.
pub fn run_calibration_with_cancel(
    config: &CalibrationConfig,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(ProgressUpdate),
) -> Result<CalibrationBundle, RunError> {
    check_cancelled(cancel)?;
    on_progress(ProgressUpdate::new(
        0.0,
        "Проверка конфигурации и открытие видео…",
    ));
    // GUI зовёт раннер напрямую, минуя load_yaml, поэтому проверяем здесь же.
    config
        .validate()
        .map_err(|e| format!("Некорректный конфиг калибровки: {e}"))?;
    if config.cameras.is_empty() {
        return Err("В конфиге калибровки нет ни одной камеры".into());
    }
    // GUI не вызывает config.validate(), поэтому шаг проверяем здесь: нулевой
    // шаг зациклил бы цикл ниже.
    if config.frame_step == 0 {
        return Err("frame_step должен быть больше нуля".into());
    }
    let target = config.build_target()?;
    let (square_size_mm, target_summary, board_size_mm) = calibration_target_info(config);

    let mut img_rigs: Vec<RigView<NoMeta>> = Vec::new();
    // это набор обнаруженных точек на каждой камере ОТДЕЛЬНО
    // они не сопоставлены между собой в отличии от img_rigs
    let mut correspondence_views: Vec<Vec<Option<CorrespondenceView>>> = Vec::new();
    // Для каждого rig-вида — индекс соответствующего correspondence-кадра.
    // Нужен, чтобы выкинуть holdout-виды из train-интринсиков (4.2).
    let mut rig_corr_indices: Vec<usize> = Vec::new();

    let mut video_players: Vec<VideoPlayer> = Vec::new();
    for camera in &config.cameras {
        match VideoPlayer::new(&camera.video_path) {
            Ok(vp) => video_players.push(vp),
            Err(e) => return Err(RunError::Failed(format!("Проблема при создании плеера: {e}"))),
        }
    }

    // 16.1/16.2: порядок камер, дубли путей и ненулевое разрешение.
    check_camera_inputs(&video_players, config.cameras.iter().map(|c| c.video_path.clone()))?;

    // Офсеты применяются при поиске пары ниже; здесь только проверяем, что они
    // не выходят за пределы клипа.
    for (i, camera) in config.cameras.iter().enumerate() {
        let duration = video_players[i].length_in_seconds();
        if camera.start_time_in_seconds < 0.0 || camera.start_time_in_seconds >= duration {
            return Err(RunError::Failed(format!(
                "Офсет камеры {i} ({:.3} с) вне длительности клипа ({:.3} с)",
                camera.start_time_in_seconds, duration
            )));
        }
    }

    let duration_seconds = video_players
        .iter()
        .map(|p| p.length_in_seconds())
        .fold(f64::INFINITY, f64::min);
    let fps_per_camera: Vec<f32> = video_players.iter().map(|p| p.nominal_fps()).collect();
    let total_frames: Vec<u64> = video_players.iter().map(|p| p.total_frames()).collect();
    let plan = SamplePlan::new(
        config.frame_step,
        &fps_per_camera,
        &total_frames,
        config.cameras.iter().map(|c| c.start_time_in_seconds),
        config.sampling.pair_search_frames,
        config.sampling.max_pair_skew_ms,
    )?;

    // Ось времени — фактические кадры опорной камеры: цель по построению
    // не попадает в дырку, а скос пары измеряется и проверяется.
    let offset_ref = plan.offsets_micros[plan.reference];
    let reference_idx = plan.reference;
    if let Err(e) =
        video_players[reference_idx].seek_to_time(config.cameras[reference_idx].start_time_in_seconds)
    {
        return Err(RunError::Failed(format!(
            "Не удалось встать на офсет опорной камеры {reference_idx}: {e}"
        )));
    }
    info!("Опорная камера для оси времени: {reference_idx}");

    let mut sample_idx: usize = 0;
    let mut skipped_gap: usize = 0;
    let mut skipped_static: usize = 0;
    let mut skews: Vec<i64> = Vec::new();
    let mut last_ref_pts: Option<i64> = None;
    let mut last_admitted_per_cam: Vec<Option<CorrespondenceView>> =
        vec![None; config.cameras.len()];
    loop {
        check_cancelled(cancel)?;
        match next_sample(&mut video_players, &plan)? {
            SampleOutcome::EndOfStream => break,
            SampleOutcome::Gap { reason } => {
                skipped_gap += 1;
                debug!("Пропуск сэмпла: {reason}");
            }
            SampleOutcome::Sample {
                images,
                pts_micros,
                skew_micros,
            } => {
                last_ref_pts = Some(pts_micros);
                skews.push(skew_micros);
                let cams_imgs: Vec<image::GrayImage> =
                    images.iter().map(|i| i.to_luma8()).collect();
                if duration_seconds.is_finite() && duration_seconds > 0.0 {
                    let span = (duration_seconds * 1e6 - offset_ref as f64).max(1.0);
                    let done = video_players[reference_idx]
                        .current_pts_micros()
                        .map(|p| (p - offset_ref) as f64)
                        .unwrap_or(0.0);
                    let frac = (done / span).clamp(0.0, 1.0) as f32 * 0.72;
                    on_progress(ProgressUpdate::new(
                        frac,
                        format!(
                            "Детекция мишени: сэмпл {}, видов рига {}",
                            sample_idx + 1,
                            img_rigs.len()
                        ),
                    ));
                }
                // N6: одна детекция на камеру на кадр. Результат раскладывается
                // в датасеты только после фильтра статики (4.4).
                let detected: Vec<Option<CorrespondenceView>> = cams_imgs
                    .iter()
                    .map(|img| detect_target_correspondences(&target, img, &config.detection))
                    .collect();
                // Для фильтра статики берём только валидные наблюдения (>= min_corners_per_view),
                // обновляя последнюю принятую позу по каждой принятой камере отдельно,
                // чтобы однокамерная статика не просачивалась в интринсики.
                let valid_detected: Vec<Option<CorrespondenceView>> = detected
                    .iter()
                    .map(|view| {
                        view.as_ref()
                            .filter(|v| v.len() >= config.dataset.min_corners_per_view)
                            .cloned()
                    })
                    .collect();
                let any_valid = valid_detected.iter().any(|view| view.is_some());
                let too_static = any_valid
                    && config.dataset.min_board_motion_px > 0.0
                    && board_motion_px(&last_admitted_per_cam, &valid_detected)
                        < config.dataset.min_board_motion_px;
                if too_static {
                    skipped_static += 1;
                    debug!(
                        "Пропуск сэмпла: доска статична (смещение меньше {:.2} px)",
                        config.dataset.min_board_motion_px
                    );
                } else {
                    let corr_idx = correspondence_views.len();
                    let rigs_before = img_rigs.len();
                    record_detected_views(
                        &mut img_rigs,
                        &mut correspondence_views,
                        detected,
                        &config.dataset,
                    );
                    if img_rigs.len() > rigs_before {
                        rig_corr_indices.push(corr_idx);
                    }
                    for (slot, valid) in last_admitted_per_cam.iter_mut().zip(valid_detected) {
                        if valid.is_some() {
                            *slot = valid;
                        }
                    }
                }
                sample_idx += 1;
            }
        }
        if !advance_reference(&mut video_players, &plan)? {
            break;
        }
    }
    log_skew_stats(&mut skews);
    let calib_durations: Vec<f64> = video_players.iter().map(|p| p.length_in_seconds()).collect();
    let calib_offsets: Vec<f64> = config
        .cameras
        .iter()
        .map(|c| c.start_time_in_seconds)
        .collect();
    let calib_processed_span = last_ref_pts
        .map(|last| ((last - offset_ref).max(0)) as f64 / 1e6)
        .unwrap_or(0.0);
    let calib_tails =
        log_dropped_tails("Калибровка", &calib_durations, &calib_offsets, calib_processed_span);
    info!(
        "Калибровка: обработано {sample_idx} полных сэмплов (пропущено по гэпам: {skipped_gap}, статичных: {skipped_static})"
    );

    if sample_idx == 0 {
        return Err("Калибровка: не обработано ни одного сэмпла".into());
    }

    // Транспонируем [frame][cam] -> [cam][frame]
    let num_cameras = config.cameras.len();
    let mut cameras_intrinsics = Vec::new();
    let mut camera_views: Vec<Vec<CorrespondenceView>> = Vec::with_capacity(num_cameras);
    for cam_idx in 0..num_cameras {
        check_cancelled(cancel)?;
        on_progress(ProgressUpdate::new(
            0.72 + 0.10 * (cam_idx as f32 / num_cameras.max(1) as f32),
            format!(
                "Калибровка интринсиков: камера {} из {}…",
                cam_idx + 1,
                num_cameras
            ),
        ));
        let ccv: Vec<CorrespondenceView> = correspondence_views
            .iter()
            .filter_map(|frame| frame[cam_idx].clone())
            .collect();
        if ccv.is_empty() {
            return Err(RunError::Failed(format!(
                "Для камеры {cam_idx} нет данных: все обнаружения пусты"
            )));
        }
        let intrinsic = match calibrate_camera(ccv.clone(), &config.solver) {
            Ok(it) => it,
            Err(err) => {
                return Err(RunError::Failed(format!(
                    "Ошибка калибровки для камеры {cam_idx}: {err}"
                )));
            }
        };
        camera_views.push(ccv);
        cameras_intrinsics.push(intrinsic);
    }

    check_cancelled(cancel)?;
    // 4.2: детерминированный holdout-сплит. Каждый 5-й rig-вид откладывается;
    // из train-интринсиков выбрасываются соответствующие per-camera кадры.
    let mut holdout_summary: Option<HoldoutSummary> = None;
    let mut holdout_rig_views: Vec<RigView<NoMeta>> = Vec::new();
    if img_rigs.len() >= 15 {
        on_progress(ProgressUpdate::new(
            0.82,
            format!("Holdout-проверка ({} видов)…", img_rigs.len() / 5),
        ));
        let mut train_rigs: Vec<RigView<NoMeta>> = Vec::new();
        let mut holdout_corr_indices: Vec<usize> = Vec::new();
        for (rig_idx, rig) in img_rigs.iter().enumerate() {
            if rig_idx % 5 == 4 {
                holdout_rig_views.push(rig.clone());
                if let Some(&corr_idx) = rig_corr_indices.get(rig_idx) {
                    holdout_corr_indices.push(corr_idx);
                }
            } else {
                train_rigs.push(rig.clone());
            }
        }
        let train_corr_indices: Vec<usize> = (0..correspondence_views.len())
            .filter(|idx| !holdout_corr_indices.contains(idx))
            .collect();
        match calibrate_split_export(
            train_rigs.clone(),
            &correspondence_views,
            &train_corr_indices,
            config,
        ) {
            Ok(train_export) => {
                holdout_summary = evaluate_holdout_rig(
                    &train_export,
                    &holdout_rig_views,
                    train_rigs.len(),
                );
                if holdout_summary.is_none() {
                    warn!("Holdout: не удалось оценить репроекцию на отложенных видах");
                }
            }
            Err(e) => {
                warn!("Holdout: train-калибровка не удалась, holdout пропущен: {e}");
            }
        }
    }

    check_cancelled(cancel)?;
    on_progress(ProgressUpdate::new(0.90, "Оптимизация геометрии рига…"));
    let export = calibrate_multiple_with_inrinsics(img_rigs.clone(), cameras_intrinsics)
        .map_err(|e| RunError::Failed(e.to_string()))?;

    check_cancelled(cancel)?;
    on_progress(ProgressUpdate::new(0.96, "Метрология в мм и сборка отчёта…"));
    let (metrology_views, metrology_from_holdout) = if holdout_rig_views.len() >= 5 {
        (holdout_rig_views.as_slice(), true)
    } else {
        (img_rigs.as_slice(), false)
    };
    let metrology =
        evaluate_board_metrology(&export, metrology_views, square_size_mm, metrology_from_holdout);

    let created_unix_sec = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let metadata = CalibrationMetadata {
        created_unix_sec,
        target_summary,
        square_size_mm,
        board_size_mm,
        frame_step: config.frame_step,
        cameras: config
            .cameras
            .iter()
            .enumerate()
            .map(|(index, camera)| {
                let (width, height) = video_players[index].size();
                CalibratedCameraMeta {
                    index,
                    video_name: camera
                        .video_path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("")
                        .to_owned(),
                    width,
                    height,
                    fps: video_players[index].nominal_fps(),
                    start_time_in_seconds: camera.start_time_in_seconds,
                }
            })
            .collect(),
    };

    let quality = evaluate_calibration_quality(
        &export,
        &img_rigs,
        &camera_views,
        Some(&metadata),
        sample_idx,
        skipped_gap,
        skipped_static,
        calib_tails,
        holdout_summary,
        metrology,
    );
    check_cancelled(cancel)?;
    info!(
        "Итог калибровки: {} (видов рига: {}, статичных пропущено: {}, rig p95: {} px, holdout p95: {} px)",
        quality.status.label_ru(),
        quality.rig_views_used,
        quality.samples_skipped_static,
        quality
            .rig_reproj
            .as_ref()
            .map(|r| format!("{:.3}", r.p95))
            .unwrap_or_else(|| "н/д".to_owned()),
        quality
            .holdout
            .as_ref()
            .and_then(|h| h.reproj.as_ref())
            .map(|r| format!("{:.3}", r.p95))
            .unwrap_or_else(|| "н/д".to_owned()),
    );

    on_progress(ProgressUpdate::new(1.0, "Калибровка завершена"));
    Ok(CalibrationBundle {
        export,
        metadata: Some(metadata),
        quality: Some(quality),
    })
}

/// Название мишени для метаданных, номинальный шаг и физические габариты `[w, h]` (мм).
fn calibration_target_info(config: &CalibrationConfig) -> (f64, String, Option<[f64; 2]>) {
    if let Some(spec) = &config.charuco_board {
        (
            spec.square_size_mm,
            format!(
                "ChArUco {}x{}, square={} mm, {}",
                spec.rows,
                spec.cols,
                spec.square_size_mm,
                spec.dictionary.name()
            ),
            Some([
                spec.cols as f64 * spec.square_size_mm,
                spec.rows as f64 * spec.square_size_mm,
            ]),
        )
    } else if let Some(spec) = &config.chessboard {
        (
            spec.square_size_mm,
            format!(
                "Chessboard {}x{}, square={} mm",
                spec.inner_rows, spec.inner_cols, spec.square_size_mm
            ),
            Some([
                (spec.inner_cols as f64 + 1.0) * spec.square_size_mm,
                (spec.inner_rows as f64 + 1.0) * spec.square_size_mm,
            ]),
        )
    } else {
        (0.0, "неизвестная мишень".to_owned(), None)
    }
}

/// Калибровка train-сплита: свои интринсики по train-кадрам и rig-экспорт.
fn calibrate_split_export(
    rig_views: Vec<RigView<NoMeta>>,
    correspondence_views: &[Vec<Option<CorrespondenceView>>],
    frame_indices: &[usize],
    config: &CalibrationConfig,
) -> Result<RigExtrinsicsExport, String> {
    let num_cameras = config.cameras.len();
    let mut intrinsics = Vec::with_capacity(num_cameras);
    for cam_idx in 0..num_cameras {
        let ccv: Vec<CorrespondenceView> = frame_indices
            .iter()
            .filter_map(|&frame_idx| {
                correspondence_views
                    .get(frame_idx)
                    .and_then(|frame| frame.get(cam_idx))
                    .and_then(|view| view.clone())
            })
            .collect();
        if ccv.is_empty() {
            return Err(format!("для камеры {cam_idx} в train-сплите нет данных"));
        }
        let intrinsic = calibrate_camera(ccv, &config.solver)
            .map_err(|e| format!("камера {cam_idx}: {e}"))?;
        intrinsics.push(intrinsic);
    }
    calibrate_multiple_with_inrinsics(rig_views, intrinsics).map_err(|e| e.to_string())
}

pub fn run_reconstruction(
    config: &ReconstructionConfig,
    calibration: &CalibrationBundle,
    on_progress: &mut dyn FnMut(f32),
) -> Result<(), String> {
    let cancel = AtomicBool::new(false);
    let mut adapter = |u: ProgressUpdate| on_progress(u.fraction);
    run_reconstruction_with_cancel(config, calibration, &cancel, &mut adapter)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Полный прогон реконструкции с текстовым статусом этапов, ROI-фильтрацией
/// и отменой; при успехе возвращает готовую сводку метрик (`summary.yaml`).
pub fn run_reconstruction_with_cancel(
    config: &ReconstructionConfig,
    calibration: &CalibrationBundle,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(ProgressUpdate),
) -> Result<ReconstructionSummary, RunError> {
    check_cancelled(cancel)?;
    on_progress(ProgressUpdate::new(
        0.0,
        "Проверка конфигурации и открытие видео…",
    ));
    let calibration_data = &calibration.export;
    // GUI зовёт раннер напрямую, минуя load_yaml: без этого NaN в пороге
    // молча выключил бы эпиполярный гейт.
    // Используем `validate_for_run`, чтобы калибровка в памяти работала без пути на диске.
    config
        .validate_for_run()
        .map_err(|e| format!("Некорректный конфиг реконструкции: {e}"))?;
    if calibration_data.cameras.len() != config.cameras.len() {
        return Err("Кол-во камер не совпадает в данных о калибровке и в настройках реконструкции, так быть не должно...".into());
    }
    let num_cameras = calibration_data.cameras.len();

    // GUI не вызывает config.validate(), поэтому шаг проверяем здесь: нулевой
    // шаг зациклил бы цикл ниже.
    if config.params.frame_step == 0 {
        return Err("frame_step должен быть больше нуля".into());
    }

    // Эпиполярная геометрия и триангуляция требуют минимум двух камер.
    if num_cameras < 2 {
        return Err(RunError::Failed(format!(
            "Реконструкция требует минимум 2 камеры, в калибровке их {num_cameras} (см. 15.1)"
        )));
    }

    let mut players: Vec<VideoPlayer> = config
        .cameras
        .iter()
        .map(|cam| VideoPlayer::new(&cam.video_path).map_err(|err| err.to_string()))
        .collect::<Result<_, _>>()?;

    // 16.1/16.2: порядок камер, дубли путей и ненулевое разрешение.
    check_camera_inputs(&players, config.cameras.iter().map(|c| c.video_path.clone()))?;
    // 16.1: рядом логируем имена видео калибровки и реконструкции по камерам.
    log_camera_order(calibration, &config.cameras);
    // 16.2: жёсткая сверка разрешения видео с паспортом калибровки.
    let video_sizes: Vec<(u32, u32)> = players.iter().map(|player| player.size()).collect();
    check_calibration_resolution(calibration, &video_sizes)?;

    // Офсеты применяются через временную сетку ниже; здесь только проверяем
    // их допустимость (кадр 0 берётся уже по сетке).
    for (i, camera) in config.cameras.iter().enumerate() {
        let duration = players[i].length_in_seconds();
        if camera.start_time_in_seconds < 0.0 || camera.start_time_in_seconds >= duration {
            return Err(RunError::Failed(format!(
                "Офсет камеры {i} ({:.3} с) вне длительности клипа ({:.3} с)",
                camera.start_time_in_seconds, duration
            )));
        }
    }

    // --- План выборки (нужен уже для кадра 0) ---
    let duration_seconds = players
        .iter()
        .map(|p| p.length_in_seconds())
        .fold(f64::INFINITY, f64::min);
    let fps_per_camera: Vec<f32> = players.iter().map(|p| p.nominal_fps()).collect();
    let total_frames: Vec<u64> = players.iter().map(|p| p.total_frames()).collect();
    let plan = SamplePlan::new(
        config.params.frame_step,
        &fps_per_camera,
        &total_frames,
        config.cameras.iter().map(|c| c.start_time_in_seconds),
        config.params.sampling.pair_search_frames,
        config.params.sampling.max_pair_skew_ms,
    )?;
    let reference = plan.reference;
    let offset_ref = plan.offsets_micros[reference];
    if let Err(e) = players[reference].seek_to_time(config.cameras[reference].start_time_in_seconds) {
        return Err(RunError::Failed(format!(
            "Не удалось встать на офсет опорной камеры {reference}: {e}"
        )));
    }
    info!("Опорная камера для оси времени: {reference}");

    // --- Первый кадр ---
    // Пропуски по гэпам считаем уже здесь, чтобы они вошли в итоговый skipped_gap (N16).
    let mut skipped_gap: usize = 0;
    let mut skews: Vec<i64> = Vec::new();
    let (first_frames, first_pts_micros) = loop {
        check_cancelled(cancel)?;
        match next_sample(&mut players, &plan)? {
            SampleOutcome::Sample {
                images,
                skew_micros,
                pts_micros,
            } => {
                skews.push(skew_micros);
                break (images, pts_micros);
            }
            SampleOutcome::Gap { reason } => {
                skipped_gap += 1;
                warn!("Кадр 0: пропуск сэмпла из-за разрыва времени: {reason}");
                if !advance_reference(&mut players, &plan)? {
                    return Err(
                        "Клип пуст: ни одного полного сэмпла без разрыва времени".into()
                    );
                }
            }
            SampleOutcome::EndOfStream => return Err("Клип пуст: кадра 0 нет".into()),
        }
    };
    // Следующий сэмпл цикла должен стать кадром `frame_step`, а не повторить нулевой.
    if !advance_reference(&mut players, &plan)? {
        return Err("В клипе опорной камеры нет кадров после нулевого".into());
    }

    check_cancelled(cancel)?;
    on_progress(ProgressUpdate::new(
        0.03,
        "Поиск и матчинг SIFT-сидов на кадре 0…",
    ));
    let match_options = MatchOptions {
        band_px: config.params.seed_band_px,
        ratio: config.params.seed_ratio,
        depth_min_mm: config.params.depth_min_mm,
        depth_max_mm: config.params.depth_max_mm,
    };
    let (seeds_raw, keypoint_counts) =
        match_multiview_seeds(&first_frames, calibration_data, &match_options);
    check_cancelled(cancel)?;

    // 17.4 + 16.1: пустой матчинг — это отказ, а не «успешная пустая реконструкция».
    if seeds_raw.is_empty() {
        let mut message = if num_cameras == 2 {
            format!(
                "Кадр 0: ни одной пары не прошло матчинг/эпиполярный гейт (SIFT слева {}, справа {}). \
                 Проверьте калибровку, порядок камер и разрешение.",
                keypoint_counts[0], keypoint_counts[1]
            )
        } else {
            format!(
                "Кадр 0: ни одного мульти-видового сида (>= 2 камер) не прошло матчинг/эпиполярный гейт \
                 (SIFT по камерам: {:?}). Проверьте калибровку, порядок камер и разрешение.",
                keypoint_counts
            )
        };
        if num_cameras == 2 {
            let swapped_frames = vec![first_frames[1].clone(), first_frames[0].clone()];
            let (swapped_seeds, _) =
                match_multiview_seeds(&swapped_frames, calibration_data, &match_options);
            if !swapped_seeds.is_empty() {
                message.push_str(&format!(
                    " Возможно, камеры перепутаны местами: при обратном порядке найдено {} пар!",
                    swapped_seeds.len()
                ));
            }
        }
        return Err(RunError::Failed(message));
    }

    // 14.1: фильтрация сидов кадра 0 по области интереса ROI (после матчинга,
    // чтобы не ослаблять Lowe-ratio у границы ROI).
    let cam0_model: Option<(Iso3, CameraModel)> = calibration_data
        .cameras
        .first()
        .and_then(|cam| cam.build().ok())
        .zip(calibration_data.cam_se3_rig.first().copied())
        .map(|(model, pose)| (pose, model));
    let mut total_rejected_roi: usize = 0;
    let seeds_before_roi = seeds_raw.len();
    let seeds_raw: Vec<Vec<Option<Point2<f64>>>> = if config.roi.is_empty() {
        seeds_raw
    } else {
        let mut kept = Vec::with_capacity(seeds_raw.len());
        for obs in seeds_raw {
            if let Some(p0) = obs.first().and_then(|p| *p)
                && !config.roi.contains(p0.x as f32, p0.y as f32)
            {
                total_rejected_roi += 1;
                continue;
            }
            kept.push(obs);
        }
        if kept.is_empty() {
            return Err(RunError::Failed(format!(
                "Кадр 0: ни один из {seeds_before_roi} найденных сидов не попал в заданную область интереса ROI."
            )));
        }
        info!(
            "Кадр 0 (ROI): оставлено {} из {} сидов (отсечено {})",
            kept.len(),
            seeds_before_roi,
            total_rejected_roi
        );
        kept
    };

    let undistorted_observations = undistort_observations(&seeds_raw, calibration_data);
    let (mut points_3d, binary_mask) =
        triangulate_points_variable(&undistorted_observations, calibration_data)
            .map_err(|e| RunError::Failed(e.to_string()))?;

    // Идентификаторы сидов проставляем ДО фильтров облака: по ним находим,
    // какие сиды выжили после confidence и коридора глубин кадра 0.
    let mut point_idx = 0usize;
    for (seed_idx, &ok) in binary_mask.iter().enumerate() {
        if ok {
            points_3d[point_idx].track_id = Some(seed_idx);
            point_idx += 1;
        }
    }
    debug_assert_eq!(point_idx, points_3d.len());

    let current_frame: usize = 0;
    let mut cloud = PointCloud {
        points: points_3d,
        timestamp: current_frame,
    };

    let filtered_points: Vec<Vec<Option<Point2<f64>>>> = seeds_raw
        .iter()
        .zip(binary_mask.iter())
        .filter(|(_, ok)| **ok)
        .map(|(obs, _)| obs.clone())
        .collect();

    add_color_to_point_cloud_multiview(&mut cloud, &filtered_points, &first_frames);

    let before = cloud.points.len();
    filter_point_cloud_by_confidence(&mut cloud, config.params.min_confidence);
    // Тот же гейт коридора глубин, что и на сэмплах >= 1, иначе кадр 0
    // стартует с точками, которые поздний гейт всё равно выбросит.
    filter_point_cloud_by_depth(
        &mut cloud,
        config.params.depth_min_mm,
        config.params.depth_max_mm,
    );
    if !config.roi.is_empty() {
        // Для 3+ камер часть сидов могла не иметь наблюдения в камере 0;
        // проверяем проекцию их 3D-точек в камеру 0.
        let before_3d_roi = cloud.points.len();
        filter_point_cloud_by_cam0_roi(
            &mut cloud,
            &seeds_raw,
            cam0_model.as_ref(),
            &config.roi,
        );
        total_rejected_roi += before_3d_roi - cloud.points.len();
    }
    info!(
        "Кадр 0: отфильтровано {} точек, оставлено {}",
        before - cloud.points.len(),
        cloud.points.len()
    );

    if cloud.points.is_empty() {
        let roi_note = if config.roi.is_empty() {
            ""
        } else {
            ", ROI"
        };
        return Err(RunError::Failed(format!(
            "Кадр 0: все {before} триангулированных точек отфильтрованы по confidence \
             (min_confidence = {}){roi_note} или коридору глубин. Прогон дал бы пустые облака.",
            config.params.min_confidence
        )));
    }

    // Выжившие сиды: порядок в cloud.points совпадает с возрастанием seed_idx.
    let survivor_seed_indices: Vec<usize> = cloud
        .points
        .iter()
        .map(|pt| pt.track_id.expect("track_id проставлен до фильтров"))
        .collect();
    // Трек существует только у сида, попавшего в итоговое облако кадра 0;
    // перенумеровываем id, чтобы track_id = индекс трека.
    for (new_id, point) in cloud.points.iter_mut().enumerate() {
        point.track_id = Some(new_id);
    }

    // Сырая эпиполярная невязка сидов до гейта — метрика точности §0.
    // Считаем только по выжившим сидам, чтобы метрика соответствовала облаку.
    let (_, _, seed_residuals) = filter_tracks_by_epipolar(
        &undistorted_observations,
        calibration_data,
        config.params.epipolar_threshold_px,
    );
    let residuals0: Vec<f64> = survivor_seed_indices
        .iter()
        .map(|&seed_idx| seed_residuals[seed_idx])
        .collect();

    std::fs::create_dir_all(&config.output_dir).map_err(|e| e.to_string())?;
    // 17.5: не смешивать облака прошлых прогонов с новыми.
    let removed = clear_previous_clouds(&config.output_dir).map_err(|e| e.to_string())?;
    if removed > 0 {
        info!(
            "Очищено {removed} облаков прошлых прогонов в {}",
            config.output_dir.display()
        );
    }

    // Старая сводка не должна пережить падение нового прогона.
    let summary_path = config.output_dir.join("summary.yaml");
    match std::fs::remove_file(&summary_path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(RunError::Failed(format!(
                "Не удалось удалить старую сводку метрик {}: {e}",
                summary_path.display()
            )));
        }
    }

    // N18: таблица треков пишется потоково, чтобы пережить сбой на любом шаге.
    let mut table_writer = match config.params.tracker {
        TrackerKind::Lk => {
            TrackTableWriter::create(&config.output_dir.join("tracks.csv"), num_cameras)
        }
        TrackerKind::Icgn => {
            TrackTableWriter::create_icgn(&config.output_dir.join("tracks.csv"), num_cameras)
        }
    }
    .map_err(|e| format!("Не удалось создать таблицу треков: {e}"))?;
    let mut table_rows = 0usize;

    // --- Якорь треков: кадр 0 ---
    let first_gray: Vec<image::GrayImage> = first_frames.iter().map(|f| f.to_luma8()).collect();
    let mut tracks: Vec<Track> = survivor_seed_indices
        .iter()
        .enumerate()
        .map(|(new_id, &seed_idx)| {
            Track::new(new_id as u64, seeds_raw[seed_idx].clone())
        })
        .collect();
    info!("Сидов на якоре: {}", tracks.len());

    // Шаблон LK — ПРЕДЫДУЩИЙ сэмпл, а не кадр 0: между соседними сэмплами
    // изменение мало, и LK его переживает. Якорь на кадре 0 требовал бы
    // сравнения с шаблоном пятисекундной давности, а поворот диска меняет
    // внешний вид патчей — точки гибли не от смещения, а от смены текстуры.
    let mut tracker = match config.params.tracker {
        TrackerKind::Lk => TrackerState::Lk {
            anchor_pyramids: build_pyramids(&first_gray, config.params.lk_pyramid_levels),
            total_losses: TrackLosses::default(),
        },
        TrackerKind::Icgn => {
            let prev_dic: Vec<DicImage> = first_gray.iter().map(DicImage::from_gray).collect();
            let seeds: Vec<Vec<Option<Point2<f64>>>> =
                tracks.iter().map(|t| t.anchor.clone()).collect();
            let first_refs: Vec<&DicImage> = prev_dic.iter().collect();
            let tracker = IcgnTracker::new(&first_refs, &seeds, &config.params.icgn);
            info!(
                "IC-GN: сидов {}, окно {}x{}, поиск {}",
                seeds.len(),
                2 * config.params.icgn.window_radius + 1,
                2 * config.params.icgn.window_radius + 1,
                config.params.icgn.search_radius,
            );
            TrackerState::Icgn {
                tracker,
                prev_dic,
                last_zncc: tracks
                    .iter()
                    .map(|t| t.anchor.iter().map(|p| p.map(|_| 1.0f32)).collect())
                    .collect(),
                total_losses: IcgnLosses::default(),
            }
        }
    };

    // Счётчики жизни стартовых треков и связь PLY-вершин с треками.
    let mut track_live_samples: Vec<u64> = vec![1; tracks.len()];
    let mut track_last_pts: Vec<Option<i64>> = vec![Some(first_pts_micros); tracks.len()];
    let ply0_by_track: HashMap<u64, TrackPoint3d> = cloud
        .points
        .iter()
        .filter_map(|pt| {
            pt.track_id.map(|id| {
                (
                    id as u64,
                    TrackPoint3d {
                        p: pt.p,
                        confidence: pt.confidence,
                        sigma_3d_mm: pt.sigma_3d_mm,
                    },
                )
            })
        })
        .collect();
    let mut prev_ply_3d: HashMap<u64, Point3<f64>> = ply0_by_track
        .iter()
        .map(|(&id, pt)| (id, pt.p))
        .collect();

    // Строки сэмпла 0 — до записи PLY: таблица важнее производного облака (N18),
    // при этом 3D-координаты уже готовы после триангуляции и фильтров.
    for track in &tracks {
        let pt3 = ply0_by_track.get(&track.id).copied();
        let initial_zncc: Vec<Option<f32>> = track
            .anchor
            .iter()
            .map(|pos| pos.map(|_| 1.0f32))
            .collect();
        match config.params.tracker {
            TrackerKind::Lk => table_writer
                .write_row(track, 0, Some(first_pts_micros), pt3)
                .map_err(|e| format!("Не удалось записать строку таблицы треков: {e}"))?,
            TrackerKind::Icgn => table_writer
                .write_icgn_row(track, 0, Some(first_pts_micros), pt3, &initial_zncc)
                .map_err(|e| format!("Не удалось записать строку таблицы треков: {e}"))?,
        }
        table_rows += 1;
    }
    table_writer
        .flush()
        .map_err(|e| format!("Не удалось сбросить таблицу треков на диск: {e}"))?;

    let mut per_sample: Vec<PerSampleSummary> = Vec::new();
    let mut all_raw_epipolar: Vec<f32> = residuals0.iter().map(|&v| v as f32).collect();
    let mut all_step_dx: Vec<f32> = Vec::new();
    let mut all_ply_points: Vec<f32> = Vec::new();
    let mut all_ply_to_live_ratio: Vec<f32> = Vec::new();
    let mut last_pts_micros: Option<i64> = Some(first_pts_micros);

    let live_count0 = tracks.len();
    let ply_points0 = cloud.points.len();
    let ratio0 = ply_to_live_ratio(ply_points0, live_count0);
    let q0 = Quantiles::from_f64(&residuals0);
    all_ply_points.push(ply_points0 as f32);
    if live_count0 > 0 {
        all_ply_to_live_ratio.push(ratio0 as f32);
    }
    per_sample.push(PerSampleSummary {
        sample: 0,
        pts_micros: Some(first_pts_micros),
        live_tracks: live_count0,
        rejected_3d_gate: 0,
        ply_points: ply_points0,
        ply_to_live_ratio: ratio0,
        raw_epipolar_median_px: q0.as_ref().map(|q| q.median),
        raw_epipolar_p95_px: q0.as_ref().map(|q| q.p95),
        step_dx_median_mm: None,
        step_dx_p90_mm: None,
        losses: None,
        icgn_losses: None,
    });

    save_point_cloud_with_pts(
        &cloud,
        &config
            .output_dir
            .join(format!("frame_{current_frame:04}.ply")),
        Some(first_pts_micros),
    )
    .map_err(|e| e.to_string())?;

    let mut frame_idx: usize = 1;
    let mut empty_frames: usize = 0;
    let mut total_rejected_3d_gate: usize = 0;

    if duration_seconds.is_finite() && duration_seconds > 0.0 {
        let span = (duration_seconds * 1e6 - offset_ref as f64).max(1.0);
        let done = players[reference]
            .current_pts_micros()
            .map(|p| (p - offset_ref) as f64)
            .unwrap_or(0.0);
        let frac = 0.08 + 0.90 * (done / span).clamp(0.0, 1.0) as f32;
        on_progress(ProgressUpdate::new(
            frac,
            format!("Кадр 0 готов: сидов {}", tracks.len()),
        ));
    }

    loop {
        check_cancelled(cancel)?;
        let (curr_frames, pts_micros) = match next_sample(&mut players, &plan)? {
            SampleOutcome::EndOfStream => break,
            SampleOutcome::Gap { reason } => {
                skipped_gap += 1;
                debug!("Пропуск сэмпла: {reason}");
                if !advance_reference(&mut players, &plan)? {
                    break;
                }
                continue;
            }
            SampleOutcome::Sample {
                images,
                skew_micros,
                pts_micros,
            } => {
                skews.push(skew_micros);
                (images, pts_micros)
            }
        };

        let curr_gray: Vec<image::GrayImage> = curr_frames.iter().map(|f| f.to_luma8()).collect();
        let (step_lk_losses, step_icgn_losses, step_losses_text) = match &mut tracker {
            TrackerState::Lk {
                anchor_pyramids,
                total_losses,
            } => {
                let curr_pyramids = build_pyramids(&curr_gray, config.params.lk_pyramid_levels);

                // Мёртвые треки не участвуют: их LK — чистая трата времени.
                let active: Vec<usize> = tracks
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| !t.state.is_dead())
                    .map(|(i, _)| i)
                    .collect();
                let anchor_points: Vec<Vec<Option<Point2<f64>>>> = active
                    .iter()
                    .map(|&i| tracks[i].current.clone())
                    .collect();
                let predicted: Vec<Vec<Option<Point2<f64>>>> = active
                    .iter()
                    .map(|&i| tracks[i].predicted.clone())
                    .collect();

                let (outcomes, losses) = track_from_anchor(
                    anchor_pyramids.as_slice(),
                    &curr_pyramids,
                    &anchor_points,
                    &predicted,
                    config.params.lk_window,
                    config.params.lk_max_iterations,
                    config.params.anchor_fb_threshold_px,
                    config.params.anchor_lk_error_max,
                );
                total_losses.merge(&losses);

                for (k, &i) in active.iter().enumerate() {
                    let outcome = &outcomes[k];
                    let track = &mut tracks[i];
                    if outcome.ok {
                        track.accept(
                            outcome.pos.clone(),
                            outcome.fb_px.clone(),
                            outcome.error.clone(),
                        );
                    } else {
                        track.reject();
                    }
                }

                // Следующий шаг идёт уже от этого кадра.
                *anchor_pyramids = curr_pyramids;

                (
                    Some(StepLosses::from_track_losses(&losses)),
                    None,
                    losses.summary(),
                )
            }
            TrackerState::Icgn {
                tracker,
                prev_dic,
                last_zncc,
                total_losses,
            } => {
                let curr_dic: Vec<DicImage> = curr_gray.iter().map(DicImage::from_gray).collect();
                let prev_refs: Vec<&DicImage> = prev_dic.iter().collect();
                let curr_refs: Vec<&DicImage> = curr_dic.iter().collect();
                let (outcomes, losses) =
                    tracker.step(
                        frame_idx as u64,
                        &prev_refs,
                        &curr_refs,
                        &config.params.icgn,
                    );
                total_losses.merge(&losses);

                for (i, outcome) in outcomes.iter().enumerate() {
                    let Some(outcome) = outcome else {
                        continue;
                    };
                    let track = &mut tracks[i];
                    if outcome.ok {
                        track.accept(
                            outcome.pos.clone(),
                            vec![None; num_cameras],
                            vec![None; num_cameras],
                        );
                        last_zncc[i] = outcome.zncc.clone();
                    } else {
                        track.reject();
                    }
                }

                *prev_dic = curr_dic;

                (
                    None,
                    Some(IcgnStepLosses::from_losses(&losses)),
                    losses.summary(),
                )
            }
        };

        // Облако строится из живых треков: тождество точки важнее их числа.
        // 14.1: если задан единый ROI на всё видео, трек, вышедший за ROI на
        // камере 0, закрывается навсегда.
        if !config.roi.is_empty() {
            for (idx, track) in tracks.iter_mut().enumerate() {
                if !track.state.is_live() {
                    continue;
                }
                if let Some(p0) = track.current.first().and_then(|p| *p)
                    && !config.roi.contains(p0.x as f32, p0.y as f32)
                {
                    track.reject();
                    if let TrackerState::Icgn { tracker, .. } = &mut tracker {
                        tracker.kill(idx);
                    }
                    total_rejected_roi += 1;
                }
            }
        }

        let live_indices: Vec<usize> = tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.state.is_live())
            .map(|(idx, _)| idx)
            .collect();

        let raw: Vec<Vec<Option<Point2<f64>>>> = live_indices
            .iter()
            .map(|&idx| tracks[idx].current.clone())
            .collect();
        let undistorted = undistort_observations(&raw, calibration_data);

        // Эпиполярный гейт остаётся: LK может уехать вдоль линии, и без него
        // в облако попадают точки, которых нет в этой паре.
        let (undistorted_ok, keep, raw_residuals) = filter_tracks_by_epipolar(
            &undistorted,
            calibration_data,
            config.params.epipolar_threshold_px,
        );
        let raw_ok: Vec<Vec<Option<Point2<f64>>>> =
            keep.iter().map(|&i| raw[i].clone()).collect();

        let (mut points_3d, binary_mask) =
            triangulate_points_variable(&undistorted_ok, calibration_data)
                .map_err(|e| e.to_string())?;

        // Вершина облака соответствует живому треку из `live_indices[keep_idx]`;
        // id проставляем ДО фильтров, чтобы `step_dx` и PLY связывались с треком.
        debug_assert_eq!(
            binary_mask.iter().filter(|&&ok| ok).count(),
            points_3d.len()
        );
        let mut point_idx = 0usize;
        for (&keep_idx, &ok) in keep.iter().zip(binary_mask.iter()) {
            if ok {
                let track_id = tracks[live_indices[keep_idx]].id;
                points_3d[point_idx].track_id = Some(track_id as usize);
                point_idx += 1;
            }
        }
        debug_assert_eq!(point_idx, points_3d.len());

        let mut cloud = PointCloud {
            points: points_3d,
            timestamp: frame_idx,
        };
        let filtered_points: Vec<Vec<Option<Point2<f64>>>> = raw_ok
            .iter()
            .zip(binary_mask.iter())
            .filter(|(_, ok)| **ok)
            .map(|(obs, _)| obs.clone())
            .collect();
        add_color_to_point_cloud_multiview(&mut cloud, &filtered_points, &curr_frames);
        filter_point_cloud_by_confidence(&mut cloud, config.params.min_confidence);
        // Коридор глубин держим и на кадрах > 0: эпиполярный гейт ловит только
        // поперечное отклонение, уехавшая вдоль линии точка проходит его молча.
        filter_point_cloud_by_depth(
            &mut cloud,
            config.params.depth_min_mm,
            config.params.depth_max_mm,
        );
        let mut roi_rejected_3d_tracks: HashSet<u64> = HashSet::new();
        if !config.roi.is_empty() {
            // Для 3+ камер: если камера 0 уже закрыта для трека, проверяем
            // проекцию его 3D-точки обратно в ROI камеры 0.
            cloud.points.retain(|pt| {
                let Some(tid) = pt.track_id else {
                    return false;
                };
                let obs0 = tracks
                    .get(tid)
                    .and_then(|t| t.current.first().copied().flatten());
                let ok = point_in_cam0_roi(obs0, Some(&pt.p), cam0_model.as_ref(), &config.roi);
                if !ok {
                    roi_rejected_3d_tracks.insert(tid as u64);
                }
                ok
            });
            total_rejected_roi += roi_rejected_3d_tracks.len();
        }

        // §0: карта валидных 3D-вершин текущего облака для таблицы треков и |ΔX|.
        let mut curr_ply_by_track: HashMap<u64, TrackPoint3d> =
            HashMap::with_capacity(cloud.points.len());
        let mut step_dx: Vec<f64> = Vec::new();
        let mut curr_ply_3d: HashMap<u64, Point3<f64>> = HashMap::with_capacity(cloud.points.len());
        for pt in &cloud.points {
            let Some(track_id) = pt.track_id else {
                continue;
            };
            let track_id = track_id as u64;
            if let Some(prev) = prev_ply_3d.get(&track_id) {
                step_dx.push((pt.p - prev).norm());
            }
            curr_ply_3d.insert(track_id, pt.p);
            curr_ply_by_track.insert(
                track_id,
                TrackPoint3d {
                    p: pt.p,
                    confidence: pt.confidence,
                    sigma_3d_mm: pt.sigma_3d_mm,
                },
            );
        }
        prev_ply_3d = curr_ply_3d;

        // 12.6: трек, не давший 3D-вершины, закрывается навсегда — иначе он
        // продолжает жить в 2D и писать строки без измерения.
        let mut passed_3d: Vec<usize> = Vec::with_capacity(live_indices.len());
        let mut rejected_3d_step = 0usize;
        for &idx in &live_indices {
            if curr_ply_by_track.contains_key(&tracks[idx].id) {
                track_live_samples[idx] += 1;
                track_last_pts[idx] = Some(pts_micros);
                passed_3d.push(idx);
            } else {
                tracks[idx].reject();
                if let TrackerState::Icgn { tracker, .. } = &mut tracker {
                    tracker.kill(idx);
                }
                // Не дублируем учёт трека, который уже отсечён по 3D-ROI выше.
                if !roi_rejected_3d_tracks.contains(&tracks[idx].id) {
                    rejected_3d_step += 1;
                }
            }
        }
        total_rejected_3d_gate += rejected_3d_step;
        debug_assert_eq!(passed_3d.len(), cloud.points.len());

        // N18: строки живых треков, прошедших 3D-гейт (у каждого есть вершина),
        // пишем и сбрасываем на диск ДО записи PLY.
        for &idx in &passed_3d {
            let track = &tracks[idx];
            let pt3 = curr_ply_by_track.get(&track.id).copied();
            match &tracker {
                TrackerState::Lk { .. } => table_writer
                    .write_row(track, frame_idx as u64, Some(pts_micros), pt3)
                    .map_err(|e| format!("Не удалось записать строку таблицы треков: {e}"))?,
                TrackerState::Icgn { last_zncc, .. } => table_writer
                    .write_icgn_row(
                        track,
                        frame_idx as u64,
                        Some(pts_micros),
                        pt3,
                        &last_zncc[idx],
                    )
                    .map_err(|e| format!("Не удалось записать строку таблицы треков: {e}"))?,
            }
            table_rows += 1;
        }
        table_writer
            .flush()
            .map_err(|e| format!("Не удалось сбросить таблицу треков на диск: {e}"))?;

        save_point_cloud_with_pts(
            &cloud,
            &config
                .output_dir
                .join(format!("frame_{frame_idx:04}.ply")),
            Some(pts_micros),
        )
        .map_err(|e| e.to_string())?;

        if cloud.points.is_empty() {
            empty_frames += 1;
        }

        all_raw_epipolar.extend(raw_residuals.iter().map(|&v| v as f32));
        all_step_dx.extend(step_dx.iter().map(|&v| v as f32));

        let live_count = passed_3d.len();
        let ply_points = cloud.points.len();
        let ply_ratio = ply_to_live_ratio(ply_points, live_count);
        all_ply_points.push(ply_points as f32);
        if live_count > 0 {
            all_ply_to_live_ratio.push(ply_ratio as f32);
        }
        let raw_q = Quantiles::from_f64(&raw_residuals);
        let dx_q = Quantiles::from_f64(&step_dx);
        per_sample.push(PerSampleSummary {
            sample: frame_idx as u64,
            pts_micros: Some(pts_micros),
            live_tracks: live_count,
            rejected_3d_gate: rejected_3d_step,
            ply_points,
            ply_to_live_ratio: ply_ratio,
            raw_epipolar_median_px: raw_q.as_ref().map(|q| q.median),
            raw_epipolar_p95_px: raw_q.as_ref().map(|q| q.p95),
            step_dx_median_mm: dx_q.as_ref().map(|q| q.median),
            step_dx_p90_mm: dx_q.as_ref().map(|q| q.p90),
            losses: step_lk_losses,
            icgn_losses: step_icgn_losses,
        });
        last_pts_micros = Some(pts_micros);

        debug!(
            "сэмпл {frame_idx}: живых {}, мёртвых {}; {}",
            tracks.iter().filter(|t| t.state.is_live()).count(),
            tracks.iter().filter(|t| t.state.is_dead()).count(),
            step_losses_text,
        );
        frame_idx += 1;

        if duration_seconds.is_finite() && duration_seconds > 0.0 {
            let span = (duration_seconds * 1e6 - offset_ref as f64).max(1.0);
            let done = players[reference]
                .current_pts_micros()
                .map(|p| (p - offset_ref) as f64)
                .unwrap_or(0.0);
            let frac = 0.08 + 0.90 * (done / span).clamp(0.0, 1.0) as f32;
            on_progress(ProgressUpdate::new(
                frac,
                format!("Трекинг: сэмпл {frame_idx}, живых точек {live_count}"),
            ));
        }

        if !advance_reference(&mut players, &plan)? {
            break;
        }
    }
    check_cancelled(cancel)?;
    on_progress(ProgressUpdate::new(0.99, "Сохранение сводки метрик…"));
    log_skew_stats(&mut skews);
    table_writer
        .flush()
        .map_err(|e| format!("Не удалось сбросить таблицу треков на диск: {e}"))?;

    if frame_idx <= 1 && skipped_gap > 0 {
        return Err(RunError::Failed(format!(
            "Ни одного общего сэмпла: все {skipped_gap} целей попали в разрывы времени (N9)"
        )));
    }
    if frame_idx > 1 && empty_frames == frame_idx - 1 {
        return Err(RunError::Failed(format!(
            "Все {} кадров после нулевого пусты — прогон бессмысленен (17.4)",
            frame_idx - 1
        )));
    }

    let alive = tracks.iter().filter(|t| t.state.is_live()).count();
    let duration_sec = match last_pts_micros {
        Some(last) if last >= first_pts_micros => Some((last - first_pts_micros) as f64 / 1e6),
        _ => None,
    };
    let recon_durations: Vec<f64> = players.iter().map(|p| p.length_in_seconds()).collect();
    let recon_offsets: Vec<f64> = config
        .cameras
        .iter()
        .map(|c| c.start_time_in_seconds)
        .collect();
    let recon_processed_span = last_pts_micros
        .map(|last| ((last - offset_ref).max(0)) as f64 / 1e6)
        .unwrap_or(0.0);
    let dropped_tail_seconds = log_dropped_tails(
        "Реконструкция",
        &recon_durations,
        &recon_offsets,
        recon_processed_span,
    );
    let (track_length_samples, track_length_sec) = build_track_lifetimes(
        &track_live_samples,
        Some(first_pts_micros),
        &track_last_pts,
    );
    let tracker_name = match config.params.tracker {
        TrackerKind::Lk => "lk",
        TrackerKind::Icgn => "icgn",
    };
    let (losses_total, icgn_losses_total) = match &tracker {
        TrackerState::Lk { total_losses, .. } => (
            Some(LossSummary::from_track_losses(total_losses, num_cameras)),
            None,
        ),
        TrackerState::Icgn { total_losses, .. } => (
            None,
            Some(IcgnLossSummary::from_losses(total_losses, num_cameras)),
        ),
    };
    let summary = ReconstructionSummary {
        schema_version: 1,
        tracker: tracker_name.to_owned(),
        samples_processed: frame_idx as u64,
        samples_skipped_gap: skipped_gap as u64,
        empty_clouds: empty_frames as u64,
        duration_sec,
        dropped_tail_seconds,
        initial_seeds: tracks.len(),
        final_live_tracks: alive,
        total_rejected_3d_gate,
        total_rejected_roi,
        track_length_samples,
        track_length_sec,
        ply_points_per_sample: Quantiles::from_f32(&all_ply_points),
        ply_to_live_ratio: Quantiles::from_f32(&all_ply_to_live_ratio),
        step_displacement_mm: Quantiles::from_f32(&all_step_dx),
        raw_epipolar_px: Quantiles::from_f32(&all_raw_epipolar),
        losses_total,
        icgn_losses_total,
        per_sample,
    };
    summary
        .save_to_yaml(&summary_path)
        .map_err(|e| format!("Не удалось записать сводку метрик: {e}"))?;

    info!(
        "Сводка §0: длина треков p50/p90 = {} / {} сэмплов ({} / {} с); \
         PLY p50 = {}; PLY/live p50 = {}; |ΔX| p50/p90 = {} / {} мм; \
         сырая эпиполярка p50/p95 = {} / {} px; сводка: {}",
        fmt_metric(&summary.track_length_samples, |q| q.median),
        fmt_metric(&summary.track_length_samples, |q| q.p90),
        fmt_metric(&summary.track_length_sec, |q| q.median),
        fmt_metric(&summary.track_length_sec, |q| q.p90),
        fmt_metric(&summary.ply_points_per_sample, |q| q.median),
        fmt_metric(&summary.ply_to_live_ratio, |q| q.median),
        fmt_metric(&summary.step_displacement_mm, |q| q.median),
        fmt_metric(&summary.step_displacement_mm, |q| q.p90),
        fmt_metric(&summary.raw_epipolar_px, |q| q.median),
        fmt_metric(&summary.raw_epipolar_px, |q| q.p95),
        summary_path.display(),
    );

    match &tracker {
        TrackerState::Lk { total_losses, .. } => {
            info!("Причины потерь треков: {}", total_losses.summary());
        }
        TrackerState::Icgn { total_losses, .. } => {
            info!("Причины потерь IC-GN: {}", total_losses.summary());
        }
    }
    info!(
        "Треки: всего {}, живых {}, мёртвых {}; строк в таблице {}",
        tracks.len(),
        alive,
        tracks.len() - alive,
        table_rows
    );
    info!("3D-гейт закрыл треков: {total_rejected_3d_gate}");
    let total_targets = frame_idx + skipped_gap;
    if total_targets > 0 && skipped_gap as f64 / total_targets as f64 > 0.05 {
        warn!(
            "Пропущено {} из {} сэмплов по разрывам времени ({:.1}%)",
            skipped_gap,
            total_targets,
            100.0 * skipped_gap as f64 / total_targets as f64
        );
    }
    on_progress(ProgressUpdate::new(1.0, "Реконструкция завершена"));

    if empty_frames > 0 {
        warn!(
            "Пустых облаков: {empty_frames} из {} (кадры без триангулированных точек)",
            frame_idx - 1
        );
    }

    info!(
        "Пайплайн завершён. Сэмплов: {frame_idx} (пустых: {empty_frames}, пропущено по гэпам: {skipped_gap})"
    );
    Ok(summary)
}

/// Быстрый предпросмотр SIFT-сидов на кадре 0 без создания файлов вывода и запуска трекинга.
///
/// Не требует заполненного `output_dir`: предназначен для интерактивной проверки
/// ROI, калибровки и подбора коридора глубин в GUI.
pub fn preview_frame0_seeds(
    config: &ReconstructionConfig,
    calibration: &CalibrationBundle,
) -> Result<SeedPreview, String> {
    let calibration_data = &calibration.export;
    config.validate_params_and_cameras()?;
    if calibration_data.cameras.len() != config.cameras.len() {
        return Err(format!(
            "Число камер не совпадает: в калибровке {}, выбрано видео {}",
            calibration_data.cameras.len(),
            config.cameras.len()
        ));
    }
    let num_cameras = calibration_data.cameras.len();

    let mut players: Vec<VideoPlayer> = config
        .cameras
        .iter()
        .map(|cam| VideoPlayer::new(&cam.video_path).map_err(|err| err.to_string()))
        .collect::<Result<_, _>>()?;
    check_camera_inputs(&players, config.cameras.iter().map(|c| c.video_path.clone()))?;
    let video_sizes: Vec<(u32, u32)> = players.iter().map(|p| p.size()).collect();
    check_calibration_resolution(calibration, &video_sizes)?;

    for (i, camera) in config.cameras.iter().enumerate() {
        let duration = players[i].length_in_seconds();
        if camera.start_time_in_seconds < 0.0 || camera.start_time_in_seconds >= duration {
            return Err(format!(
                "Офсет камеры {i} ({:.3} с) вне длительности клипа ({:.3} с)",
                camera.start_time_in_seconds, duration
            ));
        }
    }

    let fps_per_camera: Vec<f32> = players.iter().map(|p| p.nominal_fps()).collect();
    let total_frames: Vec<u64> = players.iter().map(|p| p.total_frames()).collect();
    let plan = SamplePlan::new(
        config.params.frame_step.max(1),
        &fps_per_camera,
        &total_frames,
        config.cameras.iter().map(|c| c.start_time_in_seconds),
        config.params.sampling.pair_search_frames,
        config.params.sampling.max_pair_skew_ms,
    )?;
    let reference = plan.reference;
    players[reference]
        .seek_to_time(config.cameras[reference].start_time_in_seconds)
        .map_err(|e| format!("Не удалось встать на офсет опорной камеры {reference}: {e}"))?;

    let first_frames = loop {
        match next_sample(&mut players, &plan)? {
            SampleOutcome::Sample { images, .. } => break images,
            SampleOutcome::Gap { .. } => {
                if !advance_reference(&mut players, &plan)? {
                    return Err(
                        "Клип пуст: ни одного полного сэмпла без разрыва времени".to_owned(),
                    );
                }
            }
            SampleOutcome::EndOfStream => return Err("Клип пуст: кадра 0 нет".to_owned()),
        }
    };

    let match_options = MatchOptions {
        band_px: config.params.seed_band_px,
        ratio: config.params.seed_ratio,
        depth_min_mm: config.params.depth_min_mm,
        depth_max_mm: config.params.depth_max_mm,
    };
    let (seeds_raw, keypoint_counts) =
        match_multiview_seeds(&first_frames, calibration_data, &match_options);
    let raw_matches = seeds_raw.len();

    let swapped_hint = if raw_matches == 0 && num_cameras == 2 {
        let swapped_frames = vec![first_frames[1].clone(), first_frames[0].clone()];
        let (swapped_seeds, _) =
            match_multiview_seeds(&swapped_frames, calibration_data, &match_options);
        (!swapped_seeds.is_empty()).then_some(swapped_seeds.len())
    } else {
        None
    };

    if seeds_raw.is_empty() {
        return Ok(SeedPreview {
            keypoint_counts,
            raw_matches: 0,
            inside_roi: 0,
            passed_filters: 0,
            points: Vec::new(),
            depth_quantiles_mm: None,
            swapped_hint,
        });
    }

    let cam0_model: Option<(Iso3, CameraModel)> = calibration_data
        .cameras
        .first()
        .and_then(|cam| cam.build().ok())
        .zip(calibration_data.cam_se3_rig.first().copied())
        .map(|(model, pose)| (pose, model));

    let undistorted = undistort_observations(&seeds_raw, calibration_data);
    let (triangulated, binary_mask) =
        triangulate_points_variable(&undistorted, calibration_data).map_err(|e| e.to_string())?;

    let mut points = Vec::with_capacity(seeds_raw.len());
    let mut inside_roi = 0usize;
    let mut passed_filters = 0usize;
    let mut depths_in_roi = Vec::new();
    let mut tri_idx = 0usize;

    for (obs, &ok) in seeds_raw.iter().zip(binary_mask.iter()) {
        let pt3 = if ok {
            let p = &triangulated[tri_idx];
            tri_idx += 1;
            Some(p)
        } else {
            None
        };

        let cam0_px = match obs.first().and_then(|p| *p) {
            Some(p) => Some([p.x as f32, p.y as f32]),
            None => pt3.and_then(|p| project_to_cam0(&p.p, cam0_model.as_ref())),
        };
        let Some(cam0_px) = cam0_px else {
            continue;
        };

        let in_roi = config.roi.allows(cam0_px[0], cam0_px[1]);
        if in_roi {
            inside_roi += 1;
        }
        let (depth_mm, confidence, passed_geom) = match pt3 {
            Some(p) => {
                let z = p.p.z;
                let depth_ok = (config.params.depth_min_mm <= 0.0
                    || z >= config.params.depth_min_mm)
                    && (config.params.depth_max_mm <= 0.0 || z <= config.params.depth_max_mm);
                let conf_ok = p.confidence >= config.params.min_confidence;
                if in_roi && conf_ok && z.is_finite() && z > 0.0 {
                    depths_in_roi.push(z);
                }
                (Some(z), p.confidence, depth_ok && conf_ok)
            }
            None => (None, 0.0, false),
        };
        let passed = in_roi && passed_geom;
        if passed {
            passed_filters += 1;
        }
        points.push(SeedPreviewPoint {
            cam0_px,
            in_roi,
            passed,
            depth_mm,
            confidence,
        });
    }

    Ok(SeedPreview {
        keypoint_counts,
        raw_matches,
        inside_roi,
        passed_filters,
        points,
        depth_quantiles_mm: Quantiles::from_f64(&depths_in_roi),
        swapped_hint,
    })
}

fn project_to_cam0(
    world: &Point3<f64>,
    cam0_model: Option<&(Iso3, CameraModel)>,
) -> Option<[f32; 2]> {
    let (cam0_se3_rig, model) = cam0_model?;
    let pc = *cam0_se3_rig * *world;
    if pc.z <= 0.0 {
        return None;
    }
    let px = model.project_point(&pc)?;
    Some([px.x as f32, px.y as f32])
}

fn point_in_cam0_roi(
    obs_cam0: Option<Point2<f64>>,
    pt3: Option<&Point3<f64>>,
    cam0_model: Option<&(Iso3, CameraModel)>,
    roi: &RoiRegion,
) -> bool {
    if roi.is_empty() {
        return true;
    }
    if let Some(p0) = obs_cam0 {
        return roi.contains(p0.x as f32, p0.y as f32);
    }
    if let Some(world) = pt3
        && let Some([x, y]) = project_to_cam0(world, cam0_model)
    {
        return roi.contains(x, y);
    }
    false
}

fn filter_point_cloud_by_cam0_roi(
    cloud: &mut PointCloud,
    observations: &[Vec<Option<Point2<f64>>>],
    cam0_model: Option<&(Iso3, CameraModel)>,
    roi: &RoiRegion,
) {
    if roi.is_empty() {
        return;
    }
    cloud.points.retain(|pt| {
        let obs0 = pt
            .track_id
            .and_then(|id| observations.get(id))
            .and_then(|obs| obs.first().copied().flatten());
        point_in_cam0_roi(obs0, Some(&pt.p), cam0_model, roi)
    });
}

/// Проверки перед прогоном: камеры должны смотреть разные файлы и иметь
/// ненулевое разрешение (16.1/16.2). Совпадение разрешений между камерами не
/// требуется: каждая камера при реконструкции сверяется со своим
/// `CalibrationMetadata.cameras[i].(width, height)` в `check_calibration_resolution`.
/// Порядок камер логируется — он обязан совпадать с порядком в конфиге
/// калибровки.
fn check_camera_inputs(
    players: &[VideoPlayer],
    paths: impl Iterator<Item = std::path::PathBuf>,
) -> Result<(), String> {
    let paths: Vec<_> = paths.collect();
    if paths.len() != players.len() {
        return Err("Число видео не совпадает с числом плееров".into());
    }
    for (i, path) in paths.iter().enumerate() {
        info!("Камера {i}: {}", path.display());
    }
    for i in 0..paths.len() {
        for j in (i + 1)..paths.len() {
            if paths[i] == paths[j] {
                return Err(format!(
                    "Один и тот же файл выбран для камер {i} и {j}: {}",
                    paths[i].display()
                ));
            }
        }
    }
    for (index, (width, height)) in players.iter().map(|player| player.size()).enumerate() {
        if width == 0 || height == 0 {
            return Err(format!(
                "Камера {index}: нулевое разрешение видео {width}x{height}"
            ));
        }
    }
    Ok(())
}

/// 16.2: сверка разрешения видео с паспортом калибровки.
///
/// Если метаданных калибровки нет (старый файл), проверка пропускается.
fn check_calibration_resolution(
    calibration: &CalibrationBundle,
    video_sizes: &[(u32, u32)],
) -> Result<(), String> {
    let Some(metadata) = &calibration.metadata else {
        return Ok(());
    };
    if metadata.cameras.len() != video_sizes.len() {
        return Err(format!(
            "В метаданных калибровки {} камер, а видео для реконструкции {} — число камер не совпадает",
            metadata.cameras.len(),
            video_sizes.len()
        ));
    }
    for (index, (meta, &(width, height))) in
        metadata.cameras.iter().zip(video_sizes.iter()).enumerate()
    {
        if (width, height) != (meta.width, meta.height) {
            return Err(format!(
                "Камера {index}: разрешение видео {width}x{height} не совпадает с разрешением калибровки {}x{} (16.2)",
                meta.width, meta.height
            ));
        }
    }
    Ok(())
}

/// 16.1: рядом логируем имена видео калибровки и реконструкции по камерам.
fn log_camera_order(calibration: &CalibrationBundle, cameras: &[crate::config::CameraConfig]) {
    for (index, camera) in cameras.iter().enumerate() {
        let reconstruction_name = camera
            .video_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        let calibration_name = calibration
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.cameras.get(index))
            .map(|camera_meta| camera_meta.video_name.as_str())
            .unwrap_or("нет данных");
        info!(
            "Камера {index}: реконструкция «{reconstruction_name}», калибровка «{calibration_name}»"
        );
    }
}

/// Удаляет облака прошлых прогонов (`frame_NNNN.ply`) в каталоге результатов (17.5).
fn clear_previous_clouds(dir: &Path) -> std::io::Result<usize> {
    let mut removed = 0;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("frame_") && name.ends_with(".ply") {
            std::fs::remove_file(entry.path())?;
            removed += 1;
        }
    }
    Ok(removed)
}

/// Снимает дисторсию со всех видимых наблюдений, батчем по каждой камере.
fn undistort_observations(
    observations: &[Vec<Option<Point2<f64>>>],
    export: &RigExtrinsicsExport,
) -> Vec<Vec<Option<Point2<f64>>>> {
    let num_cameras = export.cameras.len();
    let mut result = vec![vec![None; num_cameras]; observations.len()];
    for cam in 0..num_cameras {
        let mut point_indices: Vec<usize> = Vec::new();
        let mut pixels: Vec<Point2<f64>> = Vec::new();
        for (point_idx, obs) in observations.iter().enumerate() {
            if let Some(point) = obs.get(cam).and_then(|p| *p) {
                point_indices.push(point_idx);
                pixels.push(point);
            }
        }
        if pixels.is_empty() {
            continue;
        }
        let undistorted = undistort_points(&pixels, &export.cameras[cam]);
        for (&point_idx, point) in point_indices.iter().zip(undistorted.iter()) {
            result[point_idx][cam] = Some(*point);
        }
    }
    result
}

/// Гейт коридора глубин по оси камеры 0, мм (`<= 0` в поле — граница не задана).
fn filter_point_cloud_by_depth(
    cloud: &mut PointCloud,
    depth_min_mm: f64,
    depth_max_mm: f64,
) {
    if depth_min_mm <= 0.0 && depth_max_mm <= 0.0 {
        return;
    }
    cloud.points.retain(|p| {
        let z = p.p.z;
        (depth_min_mm <= 0.0 || z >= depth_min_mm)
            && (depth_max_mm <= 0.0 || z <= depth_max_mm)
    });
}

/// Отношение числа вершин PLY к числу живых треков (`0.0`, если треков нет).
fn ply_to_live_ratio(ply_points: usize, live_tracks: usize) -> f64 {
    if live_tracks == 0 {
        0.0
    } else {
        ply_points as f64 / live_tracks as f64
    }
}

/// Значение метрики для info-строки; `"n/a"`, если данных не было.
fn fmt_metric(q: &Option<Quantiles>, pick: impl Fn(&Quantiles) -> f64) -> String {
    q.as_ref()
        .map(|q| format!("{:.3}", pick(q)))
        .unwrap_or_else(|| "n/a".to_string())
}

/// 7.8: считает, сколько секунд каждой камеры осталось необработанным после
/// остановки по самой короткой камере (min-length семантика по PTS).
fn compute_dropped_tails(
    durations_sec: &[f64],
    offsets_sec: &[f64],
    processed_span_sec: f64,
) -> Vec<f64> {
    let span = if processed_span_sec.is_finite() {
        processed_span_sec.max(0.0)
    } else {
        0.0
    };
    durations_sec
        .iter()
        .zip(offsets_sec.iter())
        .map(|(&dur, &off)| {
            if !dur.is_finite() || !off.is_finite() {
                return 0.0;
            }
            ((dur - off).max(0.0) - span).max(0.0)
        })
        .collect()
}

fn log_dropped_tails(
    stage: &str,
    durations_sec: &[f64],
    offsets_sec: &[f64],
    processed_span_sec: f64,
) -> Vec<f64> {
    let tails = compute_dropped_tails(durations_sec, offsets_sec, processed_span_sec);
    for (cam, &tail) in tails.iter().enumerate() {
        if tail > 0.1 {
            let avail = (durations_sec[cam] - offsets_sec[cam]).max(0.0);
            info!(
                "{stage}: хвост камеры {cam} отброшен — осталось {tail:.2} с \
                 (доступно после офсета {avail:.2} с, обработано {processed_span_sec:.2} с)"
            );
        }
    }
    tails
}

#[cfg(test)]
mod tests {
    use super::clear_previous_clouds;
    use super::{
        ProgressUpdate, SamplePlan, check_calibration_resolution, pair_target,
        run_calibration_with_cancel, run_reconstruction_with_cancel, skew_accepted,
    };
    use crate::config::{CalibrationConfig, ReconstructionConfig};
    use lib_cv::calibration::{
        CalibratedCameraMeta, CalibrationBundle, CalibrationMetadata,
    };
    use std::sync::atomic::AtomicBool;
    use vision_calibration::rig_extrinsics::RigExtrinsicsExport;

    fn minimal_export() -> RigExtrinsicsExport {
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
    intrinsics: {fx: 1000.0, fy: 1000.0, cx: 640.0, cy: 400.0}
cam_se3_rig:
  - rotation: [0.0, 0.0, 0.0, 1.0]
    translation: [0.0, 0.0, 0.0]
  - rotation: [0.0, 0.0, 0.0, 1.0]
    translation: [-100.0, 0.0, 0.0]
rig_se3_target: []
mean_reproj_error: 0.0
per_cam_reproj_errors: [0.0, 0.0]
"#;
        serde_yml::from_str(yaml).expect("минимальный экспорт")
    }

    fn calibration_bundle(width: u32, height: u32) -> CalibrationBundle {
        let camera_meta = |index: usize| CalibratedCameraMeta {
            index,
            video_name: format!("calib_cam{index}.avi"),
            width,
            height,
            fps: 30.0,
            start_time_in_seconds: 0.0,
        };
        CalibrationBundle {
            export: minimal_export(),
            metadata: Some(CalibrationMetadata {
                created_unix_sec: 0,
                target_summary: "ChArUco 11x8, square=20 mm, DICT_6X6_100".to_owned(),
                square_size_mm: 20.0,
                board_size_mm: Some([160.0, 220.0]),
                frame_step: 5,
                cameras: vec![camera_meta(0), camera_meta(1)],
            }),
            quality: None,
        }
    }

    /// 16.2: разрешение видео должно совпадать с паспортом калибровки.
    #[test]
    fn resolution_check_rejects_mismatch_with_calibration_metadata_16_2() {
        let calibration = calibration_bundle(1280, 800);
        assert!(
            check_calibration_resolution(&calibration, &[(1280, 800), (1280, 800)]).is_ok(),
            "совпадающие разрешения должны проходить"
        );
        let err = check_calibration_resolution(&calibration, &[(640, 480), (1280, 800)])
            .expect_err("несовпадение разрешения должно отклоняться");
        assert!(err.contains("640x480"), "нет разрешения видео: {err}");
        assert!(err.contains("1280x800"), "нет разрешения калибровки: {err}");

        let mut without_metadata = calibration;
        without_metadata.metadata = None;
        assert!(
            check_calibration_resolution(&without_metadata, &[(640, 480), (1280, 800)]).is_ok(),
            "старый файл без метаданных не должен проверяться по разрешению"
        );
    }

    /// 17.5: чистим только облака прошлых прогонов, посторонние файлы не трогаем.
    #[test]
    fn clears_only_previous_clouds() {
        let dir = std::env::temp_dir().join(format!(
            "forma_veridica_clear_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        std::fs::write(dir.join("frame_0000.ply"), b"old").expect("write");
        std::fs::write(dir.join("frame_0007.ply"), b"old").expect("write");
        std::fs::write(dir.join("keep.txt"), b"keep").expect("write");

        let removed = clear_previous_clouds(&dir).expect("clear");

        assert_eq!(removed, 2);
        assert!(!dir.join("frame_0000.ply").exists());
        assert!(!dir.join("frame_0007.ply").exists());
        assert!(dir.join("keep.txt").exists());
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn reference_camera_is_always_the_first() {
        let plan = SamplePlan::new(
            5,
            &[30.0, 30.0],
            &[1000, 900],
            [0.0, 0.0],
            1.5,
            25.0,
        )
        .expect("план");
        // Ось времени всегда по камере 0, даже если у второй кадров меньше.
        assert_eq!(plan.reference, 0);
        assert_eq!(plan.step_frames, 5);
        // 1.5 кадра при 30 fps — это 50 мс.
        assert_eq!(plan.search_window_micros, 50_000);
        assert_eq!(plan.max_skew_micros, 25_000);
    }

    #[test]
    fn unknown_frame_counts_fall_back_to_first_camera() {
        let plan = SamplePlan::new(1, &[25.0, 50.0], &[0, 0], [0.0, 0.0], 1.0, 20.0)
            .expect("план");
        assert_eq!(plan.reference, 0);
        // Окно считается по самой медленной камере: 1 кадр при 25 fps = 40 мс.
        assert_eq!(plan.search_window_micros, 40_000);
    }

    #[test]
    fn rejects_bad_search_and_skew() {
        for pair_search in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                SamplePlan::new(1, &[30.0], &[10], [0.0], pair_search, 25.0).is_err(),
                "pair_search_frames = {pair_search} должен отвергаться"
            );
        }
        for max_skew in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                SamplePlan::new(1, &[30.0], &[10], [0.0], 1.5, max_skew).is_err(),
                "max_pair_skew_ms = {max_skew} должен отвергаться"
            );
        }
    }

    #[test]
    fn pair_target_applies_camera_offsets() {
        // При равном числе кадров `min_by_key` отдаёт первый минимум — камера 0.
        let plan = SamplePlan::new(1, &[30.0, 30.0], &[1000, 1000], [0.0667, 0.0333], 1.5, 25.0)
            .expect("план");
        assert_eq!(plan.reference, 0);
        let t_ref = 1_000_000;
        // Для опорной камеры цель — она сама.
        assert_eq!(pair_target(&plan, 0, t_ref), t_ref);
        // Для второй — тот же момент содержимого в её шкале PTS.
        assert_eq!(pair_target(&plan, 1, t_ref), 1_000_000 - 66_700 + 33_300);
    }

    #[test]
    fn pair_target_shifts_by_camera_offsets() {
        let plan = SamplePlan::new(1, &[30.0, 60.0], &[1000, 500], [0.1, 0.25], 1.5, 25.0)
            .expect("план");
        assert_eq!(plan.reference, 0);
        let t_ref = 2_000_000;
        // Для опорной камеры цель — она сама, для второй — та же минута
        // содержимого в её шкале PTS.
        assert_eq!(pair_target(&plan, 0, t_ref), t_ref);
        assert_eq!(pair_target(&plan, 1, t_ref), 250_000 + (t_ref - 100_000));
    }

    #[test]
    fn skew_threshold_is_inclusive() {
        let plan = SamplePlan::new(1, &[30.0], &[10], [0.0], 1.5, 25.0).expect("план");
        assert!(skew_accepted(&plan, 25_000));
        assert!(skew_accepted(&plan, 24_999));
        assert!(!skew_accepted(&plan, 25_001));
    }

    #[test]
    fn search_window_is_never_narrower_than_the_skew_threshold() {
        // 1.5 кадра при 30 fps = 50 мс, порог 80 мс → окно должно вырасти до 80 мс.
        let plan = SamplePlan::new(1, &[30.0], &[10], [0.0], 1.5, 80.0).expect("план");
        assert_eq!(plan.search_window_micros, 80_000);
        assert_eq!(plan.max_skew_micros, 80_000);
    }

    #[test]
    fn rejects_unknown_frame_rate() {
        assert!(SamplePlan::new(1, &[0.0, 0.0], &[10, 10], [0.0, 0.0], 1.5, 25.0).is_err());
    }

    #[test]
    fn compute_dropped_tails_reports_longer_camera_remainder_7_8() {
        // Камера 0: 10 с (офсет 2 с -> 8 с доступно); камера 1: 15 с (офсет 3 с -> 12 с доступно).
        // Остановились после 8.0 с общего прогона -> хвост камеры 1 равен 4.0 с.
        let tails = super::compute_dropped_tails(&[10.0, 15.0], &[2.0, 3.0], 8.0);
        assert_eq!(tails.len(), 2);
        assert!(tails[0].abs() < 1e-9);
        assert!((tails[1] - 4.0).abs() < 1e-9);
    }

    #[test]
    fn cancel_flag_aborts_runs_immediately() {
        let cancel = AtomicBool::new(true);
        let calib_cfg = CalibrationConfig::new_chessboard(
            calib_targets::printable::ChessboardTargetSpec::new(8, 11, 1.5),
        );
        let mut progress = |_u: ProgressUpdate| {};
        let err = run_calibration_with_cancel(&calib_cfg, &cancel, &mut progress)
            .expect_err("отменённая калибровка должна сразу вернуть Cancelled");
        assert!(err.is_cancelled());

        let recon_cfg = ReconstructionConfig::default();
        let bundle = calibration_bundle(1280, 800);
        let err = run_reconstruction_with_cancel(&recon_cfg, &bundle, &cancel, &mut progress)
            .expect_err("отменённая реконструкция должна сразу вернуть Cancelled");
        assert!(err.is_cancelled());
    }

    #[test]
    fn calibration_target_info_returns_board_dimensions_mm() {
        let chess = CalibrationConfig::new_chessboard(
            calib_targets::printable::ChessboardTargetSpec::new(8, 11, 1.5),
        );
        let (step, _, size) = super::calibration_target_info(&chess);
        assert!((step - 1.5).abs() < 1e-12);
        // 11x8 внутренних углов -> 12x9 квадратов по 1.5 мм = 18.0 x 13.5 мм.
        let size = size.expect("габариты шахматки");
        assert!((size[0] - 18.0).abs() < 1e-9);
        assert!((size[1] - 13.5).abs() < 1e-9);

        let charuco = CalibrationConfig::new_charuco(
            calib_targets::printable::CharucoTargetSpec::new(
                11,
                8,
                20.0,
                0.55,
                calib_targets::aruco::builtins::DICT_6X6_100,
            ),
        );
        let (c_step, _, c_size) = super::calibration_target_info(&charuco);
        assert!((c_step - 20.0).abs() < 1e-12);
        let c_size = c_size.expect("габариты ChArUco");
        assert!((c_size[0] - 160.0).abs() < 1e-9);
        assert!((c_size[1] - 220.0).abs() < 1e-9);
    }

    #[test]
    fn reconstruction_validate_for_run_allows_in_memory_calibration() {
        let mut cfg = ReconstructionConfig::default();
        cfg.cameras.push(crate::config::CameraConfig::new(std::path::Path::new("/tmp/a.avi")));
        cfg.cameras.push(crate::config::CameraConfig::new(std::path::Path::new("/tmp/b.avi")));
        cfg.output_dir = std::path::PathBuf::from("/tmp/out");
        // Пустой calibration_path: load_yaml/validate отклонит, но in-memory run примет.
        assert!(cfg.validate().is_err());
        assert!(cfg.validate_for_run().is_ok());
    }
}
