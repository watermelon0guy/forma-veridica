use calib_targets::charuco::CharucoBoard;
use lib_cv::calibration::{
    calibrate_camera, calibrate_multiple_with_inrinsics, update_correspondes_views, update_rigs,
};
use lib_cv::reconstruction::{
    MatchOptions, PointCloud, add_color_to_point_cloud, filter_matches_by_epipolar,
    filter_point_cloud_by_confidence, gather_points_2d_from_matches,
    match_with_epipolar_constraint, min_visible_match_set, save_point_cloud,
    triangulate_points_multiple, undistort_points,
};
use lib_cv::tracking::{Track, TrackLosses, TrackTable, build_pyramids, track_from_anchor};
use lib_cv::video::{Advance, VideoError, VideoPlayer};
use log::{debug, info, warn};
use nalgebra::Point2;
use std::path::Path;
use vision_calibration::core::{CorrespondenceView, NoMeta, RigView};
use vision_calibration::rig_extrinsics::RigExtrinsicsExport;

use crate::config::{CalibrationConfig, ReconstructionConfig};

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
/// покамерная калибровка интринсиков и финальная калибровка рига.
pub fn run_calibration(
    config: &CalibrationConfig,
    on_progress: &mut dyn FnMut(f32),
) -> Result<RigExtrinsicsExport, String> {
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
    let charuco_board = CharucoBoard::new(config.charuco_board.to_board_spec())
        .map_err(|e| format!("Неправильные данные Charuco-доски в конфиге: {e}"))?;

    let mut img_rigs: Vec<RigView<NoMeta>> = Vec::new();
    // это набор обнаруженных точек на каждой камере ОТДЕЛЬНО
    // они не сопоставлены между собой в отличии от img_rigs
    let mut correspondence_views: Vec<Vec<Option<CorrespondenceView>>> = Vec::new();

    let mut video_players: Vec<VideoPlayer> = Vec::new();
    for camera in &config.cameras {
        match VideoPlayer::new(&camera.video_path) {
            Ok(vp) => video_players.push(vp),
            Err(e) => return Err(format!("Проблема при создании плеера: {e}")),
        }
    }

    // 16.1/16.2: порядок камер, identity и совпадение разрешения.
    check_camera_inputs(&video_players, config.cameras.iter().map(|c| c.video_path.clone()))?;

    // Офсеты применяются при поиске пары ниже; здесь только проверяем, что они
    // не выходят за пределы клипа.
    for (i, camera) in config.cameras.iter().enumerate() {
        let duration = video_players[i].length_in_seconds();
        if camera.start_time_in_seconds < 0.0 || camera.start_time_in_seconds >= duration {
            return Err(format!(
                "Офсет камеры {i} ({:.3} с) вне длительности клипа ({:.3} с)",
                camera.start_time_in_seconds, duration
            ));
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
        return Err(format!(
            "Не удалось встать на офсет опорной камеры {reference_idx}: {e}"
        ));
    }
    info!("Опорная камера для оси времени: {reference_idx}");

    let mut sample_idx: usize = 0;
    let mut skipped_gap: usize = 0;
    let mut skews: Vec<i64> = Vec::new();
    loop {
        match next_sample(&mut video_players, &plan)? {
            SampleOutcome::EndOfStream => break,
            SampleOutcome::Gap { reason } => {
                skipped_gap += 1;
                debug!("Пропуск сэмпла: {reason}");
            }
            SampleOutcome::Sample {
                images,
                skew_micros,
                ..
            } => {
                skews.push(skew_micros);
                let cams_imgs: Vec<image::GrayImage> =
                    images.iter().map(|i| i.to_luma8()).collect();
                if duration_seconds.is_finite() && duration_seconds > 0.0 {
                    let span = (duration_seconds * 1e6 - offset_ref as f64).max(1.0);
                    let done = video_players[reference_idx]
                        .current_pts_micros()
                        .map(|p| (p - offset_ref) as f64)
                        .unwrap_or(0.0);
                    on_progress((done / span).clamp(0.0, 1.0) as f32);
                }
                update_rigs(
                    &mut img_rigs,
                    &cams_imgs,
                    &charuco_board,
                    &config.detection,
                    &config.dataset,
                );
                update_correspondes_views(
                    &mut correspondence_views,
                    &cams_imgs,
                    &charuco_board,
                    &config.detection,
                    &config.dataset,
                );
                sample_idx += 1;
            }
        }
        if !advance_reference(&mut video_players, &plan)? {
            break;
        }
    }
    log_skew_stats(&mut skews);
    info!(
        "Калибровка: обработано {sample_idx} полных сэмплов (пропущено по гэпам: {skipped_gap})"
    );

    if sample_idx == 0 {
        return Err("Калибровка: не обработано ни одного сэмпла".into());
    }

    // Транспонируем [frame][cam] -> [cam][frame]
    let num_cameras = config.cameras.len();
    let mut cameras_intrinsics = Vec::new();
    for cam_idx in 0..num_cameras {
        let ccv: Vec<CorrespondenceView> = correspondence_views
            .iter()
            .filter_map(|frame| frame[cam_idx].clone())
            .collect();
        if ccv.is_empty() {
            return Err(format!(
                "Для камеры {cam_idx} нет данных: все обнаружения пусты"
            ));
        }
        let intrinsic = match calibrate_camera(ccv, &config.solver) {
            Ok(it) => it,
            Err(err) => return Err(format!("Ошибка калибровки для камеры {cam_idx}: {err}")),
        };
        cameras_intrinsics.push(intrinsic);
    }

    calibrate_multiple_with_inrinsics(img_rigs, cameras_intrinsics).map_err(|e| e.to_string())
}

pub fn run_reconstruction(
    config: &ReconstructionConfig,
    calibration_data: &RigExtrinsicsExport,
    on_progress: &mut dyn FnMut(f32),
) -> Result<(), String> {
    // GUI зовёт раннер напрямую, минуя load_yaml: без этого NaN в пороге
    // молча выключил бы эпиполярный гейт.
    config
        .validate()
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

    // 15.1: эпиполярная геометрия строится для пары камер; при N > 2
    // filter_matches_by_epipolar/триангуляция паникуют. Отказываем явно.
    if num_cameras != 2 {
        return Err(format!(
            "Реконструкция поддерживает ровно 2 камеры, в калибровке их {num_cameras} (см. 15.1)"
        ));
    }

    let mut players: Vec<VideoPlayer> = config
        .cameras
        .iter()
        .map(|cam| VideoPlayer::new(&cam.video_path).map_err(|err| err.to_string()))
        .collect::<Result<_, _>>()?;

    // 16.1/16.2: порядок камер, identity и совпадение разрешения.
    check_camera_inputs(&players, config.cameras.iter().map(|c| c.video_path.clone()))?;

    // Офсеты применяются через временную сетку ниже; здесь только проверяем
    // их допустимость (кадр 0 берётся уже по сетке).
    for (i, camera) in config.cameras.iter().enumerate() {
        let duration = players[i].length_in_seconds();
        if camera.start_time_in_seconds < 0.0 || camera.start_time_in_seconds >= duration {
            return Err(format!(
                "Офсет камеры {i} ({:.3} с) вне длительности клипа ({:.3} с)",
                camera.start_time_in_seconds, duration
            ));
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
        return Err(format!(
            "Не удалось встать на офсет опорной камеры {reference}: {e}"
        ));
    }
    info!("Опорная камера для оси времени: {reference}");

    // --- Первый кадр ---
    let mut skews: Vec<i64> = Vec::new();
    let (first_frames, first_pts_micros) = match next_sample(&mut players, &plan)? {
        SampleOutcome::Sample {
            images,
            skew_micros,
            pts_micros,
        } => {
            skews.push(skew_micros);
            (images, pts_micros)
        }
        SampleOutcome::Gap { reason } => return Err(format!("Кадр 0 недоступен: {reason}")),
        SampleOutcome::EndOfStream => return Err("Клип пуст: кадра 0 нет".into()),
    };
    // Следующий сэмпл цикла должен стать кадром `frame_step`, а не повторить нулевой.
    if !advance_reference(&mut players, &plan)? {
        return Err("В клипе опорной камеры нет кадров после нулевого".into());
    }

    let match_options = MatchOptions {
        band_px: config.params.seed_band_px,
        ratio: config.params.seed_ratio,
        depth_min_mm: config.params.depth_min_mm,
        depth_max_mm: config.params.depth_max_mm,
    };
    let (all_matches, all_keypoints) =
        match_with_epipolar_constraint(&first_frames, &calibration_data, &match_options);

    let filtered_matches = min_visible_match_set(&all_matches, all_keypoints[0].len());

    // 17.4: пустой матчинг — это отказ, а не «успешная пустая реконструкция».
    if filtered_matches.is_empty() {
        return Err(format!(
            "Кадр 0: ни одной пары не прошло матчинг/эпиполярный гейт (SIFT слева {}, справа {}). \
             Проверьте калибровку, порядок камер и разрешение.",
            all_keypoints[0].len(),
            all_keypoints.get(1).map(|k| k.len()).unwrap_or(0)
        ));
    }

    let points_2d_raw = gather_points_2d_from_matches(&filtered_matches, &all_keypoints);

    // Matching already did epipolar filtering internally,
    // go straight to undistort + triangulate
    let mut undistorted: Vec<Vec<_>> = Vec::with_capacity(num_cameras);
    for cam_i in 0..num_cameras {
        let undist = undistort_points(&points_2d_raw[cam_i], &calibration_data.cameras[cam_i]);
        undistorted.push(undist);
    }

    let (points_3d, binary_mask) =
        triangulate_points_multiple(&undistorted, &calibration_data).map_err(|e| e.to_string())?;

    let current_frame: usize = 0;
    let mut cloud = PointCloud {
        points: points_3d,
        timestamp: current_frame,
    };

    let filtered_points = apply_mask(&points_2d_raw[0], &binary_mask);

    add_color_to_point_cloud(&mut cloud, &filtered_points, &first_frames[0]);

    let before = cloud.points.len();
    filter_point_cloud_by_confidence(&mut cloud, config.params.min_confidence);
    info!(
        "Кадр 0: отфильтровано {} точек, оставлено {}",
        before - cloud.points.len(),
        cloud.points.len()
    );

    if cloud.points.is_empty() {
        return Err(format!(
            "Кадр 0: все {before} триангулированных точек отфильтрованы по confidence \
             (min_confidence = {}). Прогон дал бы пустые облака.",
            config.params.min_confidence
        ));
    }

    std::fs::create_dir_all(&config.output_dir).map_err(|e| e.to_string())?;
    // 17.5: не смешивать облака прошлых прогонов с новыми.
    let removed = clear_previous_clouds(&config.output_dir).map_err(|e| e.to_string())?;
    if removed > 0 {
        info!(
            "Очищено {removed} облаков прошлых прогонов в {}",
            config.output_dir.display()
        );
    }
    save_point_cloud(
        &cloud,
        &config
            .output_dir
            .join(format!("frame_{current_frame:04}.ply")),
    )
    .map_err(|e| e.to_string())?;

    // --- Якорь треков: кадр 0 ---
    // Трекинг идёт от якоря с предсказанием, а не цепочкой «кадр→кадр»:
    // ошибка не копится, а идентичность точки сохраняется.
    let anchor_gray: Vec<image::GrayImage> = first_frames.iter().map(|f| f.to_luma8()).collect();
    // Шаблон трекинга — ПРЕДЫДУЩИЙ сэмпл, а не кадр 0: между соседними сэмплами
    // изменение мало, и LK его переживает. Якорь на кадре 0 требовал бы
    // сравнения с шаблоном пятисекундной давности, а поворот диска меняет
    // внешний вид патчей — точки гибли не от смещения, а от смены текстуры.
    let mut anchor_pyramids = build_pyramids(&anchor_gray, config.params.lk_pyramid_levels);
    let mut tracks: Vec<Track> = points_2d_raw[0]
        .iter()
        .zip(points_2d_raw[1].iter())
        .enumerate()
        .map(|(i, (p0, p1))| Track::new(i as u64, [*p0, *p1]))
        .collect();
    info!("Сидов на якоре: {}", tracks.len());
    let mut table = TrackTable::new();
    // Копилка причин отказа LK: без неё «трек пропал» — это факт без причины.
    let mut total_losses = TrackLosses::default();
    for track in &tracks {
        table.push(track, 0, Some(first_pts_micros));
    }

    let mut frame_idx: usize = 1;
    let mut empty_frames: usize = 0;
    let mut skipped_gap: usize = 0;

    if duration_seconds.is_finite() && duration_seconds > 0.0 {
        let span = (duration_seconds * 1e6 - offset_ref as f64).max(1.0);
        let done = players[reference]
            .current_pts_micros()
            .map(|p| (p - offset_ref) as f64)
            .unwrap_or(0.0);
        on_progress((done / span).clamp(0.0, 1.0) as f32);
    }

    loop {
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
        let curr_pyramids = build_pyramids(&curr_gray, config.params.lk_pyramid_levels);

        // Мёртвые треки не участвуют: их LK — чистая трата времени.
        let active: Vec<usize> = tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.state.is_dead())
            .map(|(i, _)| i)
            .collect();
        let anchor_points: Vec<Vec<Point2<f64>>> = (0..num_cameras)
            .map(|cam| active.iter().map(|&i| tracks[i].current[cam]).collect())
            .collect();
        let predicted: Vec<Vec<Point2<f64>>> = (0..num_cameras)
            .map(|cam| active.iter().map(|&i| tracks[i].predicted[cam]).collect())
            .collect();

        let (outcomes, losses) = track_from_anchor(
            &anchor_pyramids,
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
                track.accept(outcome.pos, outcome.fb_px, outcome.error);
            } else {
                track.reject();
            }
        }

        // Следующий шаг идёт уже от этого кадра.
        anchor_pyramids = curr_pyramids;

        // Облако строится из живых треков: тождество точки важнее их числа.
        let live: Vec<&Track> = tracks.iter().filter(|t| t.state.is_live()).collect();
        let raw: Vec<Vec<Point2<f64>>> = (0..num_cameras)
            .map(|cam| live.iter().map(|t| t.current[cam]).collect())
            .collect();
        let undistorted: Vec<Vec<Point2<f64>>> = (0..num_cameras)
            .map(|cam| undistort_points(&raw[cam], &calibration_data.cameras[cam]))
            .collect();

        // Эпиполярный гейт остаётся: LK может уехать вдоль линии, и без него
        // в облако попадают точки, которых нет в этой паре.
        let (undistorted_ok, keep) = filter_matches_by_epipolar(
            &undistorted,
            calibration_data,
            config.params.epipolar_threshold_px,
        );
        let raw_ok: Vec<Vec<Point2<f64>>> = (0..num_cameras)
            .map(|cam| keep.iter().map(|&i| raw[cam][i]).collect())
            .collect();

        let (points_3d, binary_mask) = triangulate_points_multiple(&undistorted_ok, &calibration_data)
            .map_err(|e| e.to_string())?;

        let mut cloud = PointCloud {
            points: points_3d,
            timestamp: frame_idx,
        };
        let filtered_points = apply_mask(&raw_ok[0], &binary_mask);
        add_color_to_point_cloud(&mut cloud, &filtered_points, &curr_frames[0]);
        filter_point_cloud_by_confidence(&mut cloud, config.params.min_confidence);
        // Коридор глубин держим и на кадрах > 0: эпиполярный гейт ловит только
        // поперечное отклонение, уехавшая вдоль линии точка проходит его молча.
        if config.params.depth_min_mm > 0.0 || config.params.depth_max_mm > 0.0 {
            let (lo, hi) = (config.params.depth_min_mm, config.params.depth_max_mm);
            cloud.points.retain(|p| {
                let z = p.p.z;
                (lo <= 0.0 || z >= lo) && (hi <= 0.0 || z <= hi)
            });
        }

        save_point_cloud(
            &cloud,
            &config
                .output_dir
                .join(format!("frame_{frame_idx:04}.ply")),
        )
        .map_err(|e| e.to_string())?;

        if cloud.points.is_empty() {
            empty_frames += 1;
        }

        // Строка таблицы = измерение. Потерянная точка своего измерения не
        // имеет, поэтому в таблицу попадают только живые треки.
        for track in &tracks {
            if track.state.is_live() {
                table.push(track, frame_idx as u64, Some(pts_micros));
            }
        }

        debug!(
            "сэмпл {frame_idx}: живых {}, мёртвых {}; {}",
            tracks.iter().filter(|t| t.state.is_live()).count(),
            tracks.iter().filter(|t| t.state.is_dead()).count(),
            losses.summary(),
        );
        frame_idx += 1;

        if duration_seconds.is_finite() && duration_seconds > 0.0 {
            let span = (duration_seconds * 1e6 - offset_ref as f64).max(1.0);
            let done = players[reference]
                .current_pts_micros()
                .map(|p| (p - offset_ref) as f64)
                .unwrap_or(0.0);
            on_progress((done / span).clamp(0.0, 1.0) as f32);
        }

        if !advance_reference(&mut players, &plan)? {
            break;
        }
    }
    log_skew_stats(&mut skews);

    info!("Причины потерь треков: {}", total_losses.summary());
    let alive = tracks.iter().filter(|t| t.state.is_live()).count();
    info!(
        "Треки: всего {}, живых {}, мёртвых {}; строк в таблице {}",
        tracks.len(),
        alive,
        tracks.len() - alive,
        table.len()
    );
    table
        .write_to(&config.output_dir.join("tracks.csv"))
        .map_err(|e| format!("Не удалось записать таблицу треков: {e}"))?;
    if frame_idx <= 1 && skipped_gap > 0 {
        return Err(format!(
            "Ни одного общего сэмпла: все {skipped_gap} целей попали в разрывы времени (N9)"
        ));
    }
    let total_targets = frame_idx + skipped_gap;
    if total_targets > 0 && skipped_gap as f64 / total_targets as f64 > 0.05 {
        warn!(
            "Пропущено {} из {} сэмплов по разрывам времени ({:.1}%)",
            skipped_gap,
            total_targets,
            100.0 * skipped_gap as f64 / total_targets as f64
        );
    }
    on_progress(1.0);

    if empty_frames > 0 {
        warn!(
            "Пустых облаков: {empty_frames} из {} (кадры без триангулированных точек)",
            frame_idx - 1
        );
    }
    if frame_idx > 1 && empty_frames == frame_idx - 1 {
        return Err(format!(
            "Все {} кадров после нулевого пусты — прогон бессмысленен (17.4)",
            frame_idx - 1
        ));
    }

    info!(
        "Пайплайн завершён. Сэмплов: {frame_idx} (пустых: {empty_frames}, пропущено по гэпам: {skipped_gap})"
    );
    Ok(())
}

/// Проверки перед прогоном: камеры должны смотреть разные файлы и иметь
/// одинаковое разрешение (16.1/16.2). Порядок камер логируется — он обязан
/// совпадать с порядком в конфиге калибровки.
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
    let sizes: Vec<(u32, u32)> = players.iter().map(|p| p.size()).collect();
    if sizes.windows(2).any(|w| w[0] != w[1]) {
        return Err(format!("Разрешения видео не совпадают: {sizes:?}"));
    }
    Ok(())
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

fn apply_mask<T: Copy>(list: &[T], mask: &[bool]) -> Vec<T> {
    list.iter()
        .enumerate()
        .filter(|(i, _)| mask[*i])
        .map(|(_, p)| *p)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::clear_previous_clouds;
    use super::{SamplePlan, pair_target, skew_accepted};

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
}
