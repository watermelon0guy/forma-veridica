//! Таблица треков: тождество материальной точки во времени.
//!
//! Трекинг идёт **цепочкой от предыдущего сэмпла**: шаблон LK — кадр, на котором
//! трек мерился в прошлый раз, а стартовая точка — его позиция оттуда. Якорный
//! режим (сравнение с кадром 0) пробовали и выбросили: на смене внешнего вида
//! объекта шаблон нулевого кадра перестаёт совпадать, и на exp_4 оставалось
//! 12 живых треков из 7379 против 5448 при цепочке.
//!
//! Плата за цепочку — накопление ошибки вдоль прогона: соответствие всегда
//! локальное (один шаг), с кадром 0 оно больше никак не сверяется.
//!
//! Состояние трека — `Live` или `Dead`: гейты не «придерживают» точку, один
//! провал измерения закрывает трек навсегда.

use std::fmt::Write as _;
use std::io::Write as _;

use nalgebra::{Point2, Point3};
use optical_flow_lk::{TrackParams, TrackStatus, build_pyramid, calc_optical_flow_ex};

/// Состояние трека. Провал измерения — сразу `Dead`: потерянная точка потеряна,
/// второго шанса у неё нет.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackState {
    Live,
    Dead,
}

impl TrackState {
    pub fn is_live(&self) -> bool {
        matches!(self, Self::Live)
    }

    pub fn is_dead(&self) -> bool {
        matches!(self, Self::Dead)
    }
}

/// Один материальный след: точка, которую мы опознали на якорном кадре и ведём.
#[derive(Debug, Clone)]
pub struct Track {
    /// `(якорный сэмпл, индекс сида)` — выдаётся один раз и не переиспользуется.
    pub id: u64,
    /// Координаты на якорном кадре по камерам (`None` — камера закрыта навсегда).
    pub anchor: Vec<Option<Point2<f64>>>,
    /// Текущие координаты (искажённые пиксели) по камерам.
    pub current: Vec<Option<Point2<f64>>>,
    /// Предсказание для следующего шага — позиция с прошлого успешного кадра.
    pub predicted: Vec<Option<Point2<f64>>>,
    pub state: TrackState,
    /// Невязка прямой-обратной проверки, px (по камерам).
    pub fb_px: Vec<Option<f32>>,
    /// Средний фотометрический остаток LK (по камерам).
    pub lk_error: Vec<Option<f32>>,
}

impl Track {
    /// Создаёт трек по позициям на якоре. Если видно менее двух камер,
    /// трек сразу мёртв: триангуляция по одной камере не определена.
    pub fn new(id: u64, positions: Vec<Option<Point2<f64>>>) -> Self {
        let visible = positions.iter().filter(|p| p.is_some()).count();
        let state = if visible >= 2 {
            TrackState::Live
        } else {
            TrackState::Dead
        };
        let predicted = positions.clone();
        let initial_quality: Vec<Option<f32>> =
            positions.iter().map(|p| p.map(|_| 0.0f32)).collect();
        Self {
            id,
            anchor: positions.clone(),
            current: positions,
            predicted,
            state,
            fb_px: initial_quality.clone(),
            lk_error: initial_quality,
        }
    }

    /// Сколько камер сейчас видят трек.
    pub fn visible_cameras(&self) -> usize {
        self.current.iter().filter(|p| p.is_some()).count()
    }

    /// Принять измерение на текущем кадре.
    ///
    /// Камера, которая уже была закрыта, остаётся `None` навсегда; камера с
    /// `pos[c] == None` закрывается навсегда. Трек жив, пока видят минимум
    /// две камеры; иначе он сразу `Dead`.
    pub fn accept(
        &mut self,
        pos: Vec<Option<Point2<f64>>>,
        fb_px: Vec<Option<f32>>,
        lk_error: Vec<Option<f32>>,
    ) {
        // Мёртвый трек не воскресает: идентичность точки не должна
        // переиспользоваться после того, как она потеряна.
        if self.state.is_dead() {
            return;
        }
        let num_cameras = self.anchor.len();
        let surviving = (0..num_cameras)
            .filter(|&cam| {
                self.current[cam].is_some() && pos.get(cam).and_then(|p| *p).is_some()
            })
            .count();
        if surviving < 2 {
            // При гибели трека (< 2 камер) не портим последнее валидное измерение.
            self.reject();
            return;
        }
        for cam in 0..num_cameras {
            if self.current[cam].is_none() {
                // Камера уже закрыта — никаких воскрешений.
                continue;
            }
            match pos.get(cam).and_then(|p| *p) {
                Some(point) => {
                    self.current[cam] = Some(point);
                    self.predicted[cam] = Some(point);
                    self.fb_px[cam] = fb_px.get(cam).copied().flatten();
                    self.lk_error[cam] = lk_error.get(cam).copied().flatten();
                }
                None => {
                    self.anchor[cam] = None;
                    self.current[cam] = None;
                    self.predicted[cam] = None;
                    self.fb_px[cam] = None;
                    self.lk_error[cam] = None;
                }
            }
        }
        self.state = TrackState::Live;
    }

    /// Отметить провал измерения: трек сразу мёртв.
    ///
    /// Отсрочки и повторных попыток нет намеренно. Позиция потерянной точки
    /// заморожена на последнем удачном измерении, и попытка «дотянуть» её
    /// следующим сэмплом либо возвращает точку с чужой идентичностью, либо
    /// пишет в таблицу строки, которые не являются измерениями.
    pub fn reject(&mut self) {
        self.state = TrackState::Dead;
    }
}

/// Пирамиды кадров всех камер — общая подготовка для LK.
pub fn build_pyramids(frames: &[image::GrayImage], levels: usize) -> Vec<Vec<image::GrayImage>> {
    frames
        .iter()
        .map(|frame| build_pyramid(frame, levels))
        .collect()
}

/// Измерение одного трека на текущем кадре.
#[derive(Debug, Clone)]
pub struct TrackOutcome {
    pub pos: Vec<Option<Point2<f64>>>,
    /// Невязка прямой-обратной проверки, px.
    pub fb_px: Vec<Option<f32>>,
    /// Средний фотометрический остаток LK.
    pub error: Vec<Option<f32>>,
    /// Прошло ли измерение все проверки.
    pub ok: bool,
}

/// Границы корзин гистограмм: значение попадает в корзину первой границы,
/// которая его строго больше; последняя корзина — «больше всех границ».
const FB_EDGES: [f32; 6] = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0];
const ERROR_EDGES: [f32; 6] = [2.0, 5.0, 10.0, 20.0, 30.0, 60.0];
const BUCKETS: usize = 7;

fn bucket(value: f32, edges: &[f32; 6]) -> usize {
    edges.iter().position(|&edge| value < edge).unwrap_or(BUCKETS - 1)
}

/// Коды причины отказа измерения (трек × камера).
const REASON_NONE: u8 = 0;
const REASON_FORWARD: u8 = 1;
const REASON_BACKWARD: u8 = 2;
const REASON_FB: u8 = 3;
const REASON_ERROR: u8 = 4;

/// Во что упирается LK: счётчики за шаг.
///
/// Без них «трек пропал» не отвечает на вопрос «почему», а чинить гейты
/// приходится наугад: остаток LK, fb и статусы проходов срабатывают на
/// совершенно разных вещах (шум текстуры, размытие, смена экспозиции).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TrackLosses {
    /// Сколько измерений сделано (трек × камера).
    pub measurements: usize,
    /// Прямой проход не дошёл до `Tracked`.
    pub forward_lost: usize,
    /// Обратный проход не дошёл до `Tracked`.
    pub backward_lost: usize,
    /// Невязка прямой-обратной проверки больше порога.
    pub fb_over: usize,
    /// Остаток LK больше порога.
    pub error_over: usize,
    /// Трек погиб из-за требования «измерен во всех камерах».
    pub partial_cameras: usize,
    /// (измерений, провалов) по камерам — динамической длины `num_cameras`.
    pub by_camera: Vec<(usize, usize)>,
    /// Гистограмма fb по всем измерениям.
    pub fb_hist: [usize; BUCKETS],
    /// Гистограмма остатка LK по всем измерениям.
    pub error_hist: [usize; BUCKETS],
}

impl TrackLosses {
    /// Сложить счётчики (для накопления по сэмплам).
    pub fn merge(&mut self, other: &Self) {
        self.measurements += other.measurements;
        self.forward_lost += other.forward_lost;
        self.backward_lost += other.backward_lost;
        self.fb_over += other.fb_over;
        self.error_over += other.error_over;
        self.partial_cameras += other.partial_cameras;
        if self.by_camera.len() < other.by_camera.len() {
            self.by_camera.resize(other.by_camera.len(), (0, 0));
        }
        for (dst, src) in self.by_camera.iter_mut().zip(other.by_camera.iter()) {
            dst.0 += src.0;
            dst.1 += src.1;
        }
        for (dst, src) in self.fb_hist.iter_mut().zip(other.fb_hist.iter()) {
            *dst += src;
        }
        for (dst, src) in self.error_hist.iter_mut().zip(other.error_hist.iter()) {
            *dst += src;
        }
    }

    fn hist_line(hist: &[usize; BUCKETS], edges: &[f32; 6]) -> String {
        let mut line = String::new();
        for (i, &edge) in edges.iter().enumerate() {
            let _ = write!(line, " ≤{edge}:{}", hist[i]);
        }
        let _ = write!(line, " >{}:{}", edges[edges.len() - 1], hist[BUCKETS - 1]);
        line
    }

    fn cameras_line(by_camera: &[(usize, usize)]) -> String {
        let mut line = String::new();
        for (cam, &(measured, failed)) in by_camera.iter().enumerate() {
            if measured == 0 {
                continue;
            }
            let share = 100.0 * failed as f64 / measured as f64;
            let _ = write!(line, " кам{cam}: {failed}/{measured} ({share:.1}%)");
        }
        line
    }

    /// Однострочная сводка для лога.
    pub fn summary(&self) -> String {
        format!(
            "измерений {}, провал: статус вперёд {}, назад {}, fb {}, остаток LK {}, \
             частично по камерам {}; fb{}\u{2009}; остаток{}; провалы по камерам:{}",
            self.measurements,
            self.forward_lost,
            self.backward_lost,
            self.fb_over,
            self.error_over,
            self.partial_cameras,
            Self::hist_line(&self.fb_hist, &FB_EDGES),
            Self::hist_line(&self.error_hist, &ERROR_EDGES),
            Self::cameras_line(&self.by_camera),
        )
    }
}

/// Прогнать LK **от предыдущего сэмпла** к текущему с предсказанием, затем
/// обратно для проверки согласованности.
///
/// `anchor_pyramids` — кадры предыдущего сэмпла (на первом шаге — кадр 0, где
/// выбраны сиды), `anchor_points` — позиции треков `[track_idx][cam_idx]` на
/// нём, `predicted` — с чего начинать поиск в том же формате. LK по каждой
/// камере гоняется только по трекам с `Some` в этой камере. Провал камеры
/// закрывает только её (`outcome.pos[cam] = None`); трек жив, пока измерен
/// минимум двумя камерами.
pub fn track_from_anchor(
    anchor_pyramids: &[Vec<image::GrayImage>],
    current_pyramids: &[Vec<image::GrayImage>],
    anchor_points: &[Vec<Option<Point2<f64>>>],
    predicted: &[Vec<Option<Point2<f64>>>],
    window: usize,
    iterations: usize,
    fb_threshold_px: f32,
    max_lk_error: f32,
) -> (Vec<TrackOutcome>, TrackLosses) {
    let num_cameras = anchor_pyramids.len().min(current_pyramids.len());
    let count = anchor_points.len();
    let mut losses = TrackLosses {
        by_camera: vec![(0, 0); num_cameras],
        ..TrackLosses::default()
    };
    let mut outcomes: Vec<TrackOutcome> = (0..count)
        .map(|_| TrackOutcome {
            pos: vec![None; num_cameras],
            fb_px: vec![None; num_cameras],
            error: vec![None; num_cameras],
            ok: false,
        })
        .collect();
    if count == 0 {
        return (outcomes, losses);
    }
    let mut failed_cameras = vec![0usize; count];

    for cam in 0..num_cameras {
        let mut track_indices: Vec<usize> = Vec::new();
        let mut anchor_f32: Vec<(f32, f32)> = Vec::new();
        let mut predicted_f32: Vec<(f32, f32)> = Vec::new();
        for (track_idx, track_obs) in anchor_points.iter().enumerate() {
            let Some(anchor) = track_obs.get(cam).and_then(|p| *p) else {
                continue;
            };
            let pred = predicted
                .get(track_idx)
                .and_then(|p| p.get(cam))
                .and_then(|p| *p)
                .unwrap_or(anchor);
            track_indices.push(track_idx);
            anchor_f32.push((anchor.x as f32, anchor.y as f32));
            predicted_f32.push((pred.x as f32, pred.y as f32));
        }
        if track_indices.is_empty() {
            continue;
        }

        let lk_params = TrackParams {
            window_size: window,
            max_iterations: iterations,
            min_eigen_threshold: optical_flow_lk::DEFAULT_MIN_EIGEN_THRESHOLD,
        };
        let forward = calc_optical_flow_ex(
            &anchor_pyramids[cam],
            &current_pyramids[cam],
            &anchor_f32,
            Some(&predicted_f32),
            lk_params,
        );
        let forward_pos: Vec<(f32, f32)> = forward.iter().map(|r| r.pos).collect();
        // Обратный проход сеется позицией якоря — так же, как в самом крейте
        // (`calc_optical_flow_fb`) и как OPTFLOW_USE_INITIAL_FLOW в OpenCV.
        // Нулевая инициализация требует, чтобы LK сам прошёл всё смещение
        // обратно, а радиус захвата ограничен окном × 2^(уровни-1): при шаге
        // 167 мс это ~24 px против 25 px смещения, и честная проверка убивала
        // почти все треки. Проверка сильна не этим, а независимым гейтом.
        let backward = calc_optical_flow_ex(
            &current_pyramids[cam],
            &anchor_pyramids[cam],
            &forward_pos,
            Some(&anchor_f32),
            lk_params,
        );

        for (local_i, &track_idx) in track_indices.iter().enumerate() {
            let f = &forward[local_i];
            let b = &backward[local_i];
            let dx = b.pos.0 - anchor_f32[local_i].0;
            let dy = b.pos.1 - anchor_f32[local_i].1;
            let fb = (dx * dx + dy * dy).sqrt();
            losses.measurements += 1;
            losses.by_camera[cam].0 += 1;
            losses.fb_hist[bucket(fb, &FB_EDGES)] += 1;
            losses.error_hist[bucket(f.error, &ERROR_EDGES)] += 1;

            // Остаток LK — единственный признак, который реагирует на поворот
            // текстуры; fb при этом остаётся маленьким. Порядок проверок задаёт
            // приоритет причины: первая сработавшая и считается виновной.
            let error_ok = max_lk_error <= 0.0 || f.error <= max_lk_error;
            let reason = if f.status != TrackStatus::Tracked {
                REASON_FORWARD
            } else if b.status != TrackStatus::Tracked {
                REASON_BACKWARD
            } else if fb > fb_threshold_px {
                REASON_FB
            } else if !error_ok {
                REASON_ERROR
            } else {
                REASON_NONE
            };
            match reason {
                REASON_FORWARD => losses.forward_lost += 1,
                REASON_BACKWARD => losses.backward_lost += 1,
                REASON_FB => losses.fb_over += 1,
                REASON_ERROR => losses.error_over += 1,
                _ => {}
            }
            let outcome = &mut outcomes[track_idx];
            if reason == REASON_NONE {
                outcome.pos[cam] = Some(Point2::new(f.pos.0 as f64, f.pos.1 as f64));
                outcome.fb_px[cam] = Some(fb);
                outcome.error[cam] = Some(f.error);
            } else {
                failed_cameras[track_idx] += 1;
                losses.by_camera[cam].1 += 1;
            }
        }
    }

    for (i, outcome) in outcomes.iter_mut().enumerate() {
        let surviving = outcome.pos.iter().filter(|p| p.is_some()).count();
        outcome.ok = surviving >= 2;
        // Частичный провал: часть камер измерена, часть нет. Для N = 2 это
        // по-прежнему случай гибели трека; для N >= 3 трек может выжить.
        if failed_cameras[i] > 0 && surviving > 0 {
            losses.partial_cameras += 1;
        }
    }
    (outcomes, losses)
}

/// Пишет таблицу треков в CSV. Это главный артефакт прогона: строка на
/// (трек, сэмпл), PLY на кадр — производная проекция этой таблицы.
pub struct TrackTable {
    num_cameras: usize,
    rows: Vec<String>,
}

/// 3D-измерение трека для таблицы `tracks.csv` (13.3).
#[derive(Debug, Clone, Copy)]
pub struct TrackPoint3d {
    pub p: Point3<f64>,
    pub confidence: f32,
    pub sigma_3d_mm: Option<f32>,
}

fn write_point3d_csv(row: &mut String, point_3d: Option<TrackPoint3d>) {
    match point_3d {
        Some(pt) => {
            let _ = write!(
                row,
                "{:.4},{:.4},{:.4},{:.4},",
                pt.p.x, pt.p.y, pt.p.z, pt.confidence
            );
            if let Some(sigma) = pt.sigma_3d_mm {
                let _ = write!(row, "{sigma:.5}");
            }
        }
        None => row.push_str(",,,,"),
    }
}

/// Общий префикс строки: id, сэмпл, PTS, координаты по камерам, состояние.
fn write_row_prefix(
    row: &mut String,
    track: &Track,
    sample: u64,
    pts_micros: Option<i64>,
) {
    let _ = write!(
        row,
        "{},{},{},",
        track.id,
        sample,
        pts_micros.unwrap_or(-1),
    );
    for cam in 0..track.current.len() {
        match track.current.get(cam).and_then(|p| *p) {
            Some(p) => {
                let _ = write!(row, "{:.3},{:.3},", p.x, p.y);
            }
            None => row.push_str(",,"),
        }
    }
    let _ = write!(row, "{:?},", track.state);
}

fn push_optional_f32(row: &mut String, value: Option<f32>, digits: usize) {
    row.push(',');
    if let Some(value) = value {
        if digits == 3 {
            let _ = write!(row, "{value:.3}");
        } else {
            let _ = write!(row, "{value:.4}");
        }
    }
}

/// Форматирование одной строки `tracks.csv` (LK). Одна функция на оба писателя,
/// чтобы потоковый и буферный варианты не разъехались по формату.
fn format_track_row(
    track: &Track,
    sample: u64,
    pts_micros: Option<i64>,
    point_3d: Option<TrackPoint3d>,
) -> String {
    let mut row = String::with_capacity(200);
    write_row_prefix(&mut row, track, sample, pts_micros);
    write_point3d_csv(&mut row, point_3d);
    let num_cameras = track.current.len();
    for cam in 0..num_cameras {
        push_optional_f32(
            &mut row,
            track.fb_px.get(cam).copied().flatten(),
            3,
        );
    }
    for cam in 0..num_cameras {
        push_optional_f32(
            &mut row,
            track.lk_error.get(cam).copied().flatten(),
            3,
        );
    }
    row.push('\n');
    row
}

fn lk_header_for(num_cameras: usize) -> String {
    let mut header = String::from("track_id,sample,pts_micros,");
    for cam in 0..num_cameras {
        let _ = write!(header, "u{cam},v{cam},");
    }
    header.push_str("state,x_mm,y_mm,z_mm,confidence,sigma_3d_mm");
    for cam in 0..num_cameras {
        let _ = write!(header, ",fb{cam}");
    }
    for cam in 0..num_cameras {
        let _ = write!(header, ",lk_err{cam}");
    }
    header.push('\n');
    header
}

fn icgn_header_for(num_cameras: usize) -> String {
    let mut header = String::from("track_id,sample,pts_micros,");
    for cam in 0..num_cameras {
        let _ = write!(header, "u{cam},v{cam},");
    }
    header.push_str("state,x_mm,y_mm,z_mm,confidence,sigma_3d_mm");
    for cam in 0..num_cameras {
        let _ = write!(header, ",zncc{cam}");
    }
    header.push('\n');
    header
}

/// Потоковый писатель таблицы треков (N18).
///
/// В отличие от `TrackTable`, строки сразу уходят в файл: сбой на любом
/// следующем шаге прогона не теряет уже измеренные треки.
pub struct TrackTableWriter {
    writer: std::io::BufWriter<std::fs::File>,
}

impl TrackTableWriter {
    /// Создать/усечь файл, записать заголовок для `num_cameras` камер и
    /// сбросить его на диск.
    pub fn create(path: &std::path::Path, num_cameras: usize) -> std::io::Result<Self> {
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        writer.write_all(lk_header_for(num_cameras).as_bytes())?;
        writer.flush()?;
        Ok(Self { writer })
    }

    /// Создать таблицу треков IC-GN: те же колонки идентификатора, сэмпла и
    /// координат, вместо fb/остатка LK — ZNCC по камерам.
    pub fn create_icgn(path: &std::path::Path, num_cameras: usize) -> std::io::Result<Self> {
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        writer.write_all(icgn_header_for(num_cameras).as_bytes())?;
        writer.flush()?;
        Ok(Self { writer })
    }

    /// Записать строку измерения трека.
    pub fn write_row(
        &mut self,
        track: &Track,
        sample: u64,
        pts_micros: Option<i64>,
        point_3d: Option<TrackPoint3d>,
    ) -> std::io::Result<()> {
        self.writer
            .write_all(format_track_row(track, sample, pts_micros, point_3d).as_bytes())
    }

    /// Записать строку измерения трека IC-GN.
    pub fn write_icgn_row(
        &mut self,
        track: &Track,
        sample: u64,
        pts_micros: Option<i64>,
        point_3d: Option<TrackPoint3d>,
        zncc: &[Option<f32>],
    ) -> std::io::Result<()> {
        let mut row = String::with_capacity(180);
        write_row_prefix(&mut row, track, sample, pts_micros);
        write_point3d_csv(&mut row, point_3d);
        let num_cameras = track.current.len();
        for cam in 0..num_cameras {
            push_optional_f32(&mut row, zncc.get(cam).copied().flatten(), 4);
        }
        row.push('\n');
        self.writer.write_all(row.as_bytes())
    }

    /// Сбросить буфер на диск.
    pub fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

impl Default for TrackTable {
    fn default() -> Self {
        Self::new(2)
    }
}

impl TrackTable {
    pub fn new(num_cameras: usize) -> Self {
        Self {
            num_cameras,
            rows: Vec::new(),
        }
    }

    pub fn push(&mut self, track: &Track, sample: u64, pts_micros: Option<i64>) {
        self.rows.push(format_track_row(track, sample, pts_micros, None));
    }

    pub fn push_with_3d(
        &mut self,
        track: &Track,
        sample: u64,
        pts_micros: Option<i64>,
        point_3d: Option<TrackPoint3d>,
    ) {
        self.rows
            .push(format_track_row(track, sample, pts_micros, point_3d));
    }

    /// Заголовок LK для произвольного числа камер.
    pub fn header_for(num_cameras: usize) -> String {
        lk_header_for(num_cameras)
    }

    /// Заголовок LK для двух камер (исторический формат).
    pub fn header() -> &'static str {
        "track_id,sample,pts_micros,u0,v0,u1,v1,state,x_mm,y_mm,z_mm,confidence,sigma_3d_mm,fb0,fb1,lk_err0,lk_err1\n"
    }

    pub fn write_to(&self, path: &std::path::Path) -> std::io::Result<()> {
        let header = Self::header_for(self.num_cameras);
        let mut text = String::with_capacity(header.len() + self.rows.len() * 80);
        text.push_str(&header);
        for row in &self.rows {
            text.push_str(row);
        }
        std::fs::write(path, text)
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(x: f64, y: f64) -> Point2<f64> {
        Point2::new(x, y)
    }

    fn p2(x: f64, y: f64) -> Option<Point2<f64>> {
        Some(point(x, y))
    }

    fn opts(values: &[f32]) -> Vec<Option<f32>> {
        values.iter().map(|&v| Some(v)).collect()
    }

    #[test]
    fn a_failed_measurement_kills_the_track_at_once() {
        let mut track = Track::new(1, vec![p2(0.0, 0.0), p2(1.0, 1.0)]);
        assert_eq!(track.state, TrackState::Live);

        track.reject();
        assert_eq!(track.state, TrackState::Dead);
        // Повторные провалы состояние не меняют.
        track.reject();
        assert_eq!(track.state, TrackState::Dead);
    }

    #[test]
    fn track_needs_at_least_two_cameras_at_start() {
        let track = Track::new(1, vec![p2(0.0, 0.0), None, None]);
        assert_eq!(track.state, TrackState::Dead);
        assert_eq!(track.visible_cameras(), 1);
    }

    #[test]
    fn dead_track_does_not_come_back() {
        let mut track = Track::new(1, vec![p2(0.0, 0.0), p2(1.0, 1.0)]);
        track.reject();

        // «Удачное» измерение после потери игнорируется: идентичность точки
        // не переиспользуется.
        track.accept(
            vec![p2(2.0, 3.0), p2(4.0, 5.0)],
            opts(&[0.2, 0.3]),
            opts(&[1.0, 2.0]),
        );
        assert_eq!(track.state, TrackState::Dead);
        assert_eq!(track.current[0], Some(point(0.0, 0.0)));
    }

    #[test]
    fn rejection_does_not_move_the_point() {
        let mut track = Track::new(1, vec![p2(0.0, 0.0), p2(1.0, 1.0)]);
        track.accept(
            vec![p2(7.0, 8.0), p2(9.0, 10.0)],
            opts(&[0.0, 0.0]),
            opts(&[0.0, 0.0]),
        );
        track.reject();
        // Координаты остаются последним измерением — выдумывать их нельзя.
        assert_eq!(track.current[0], Some(point(7.0, 8.0)));
        assert_eq!(track.predicted[0], Some(point(7.0, 8.0)));
    }

    #[test]
    fn histograms_follow_the_edges() {
        // Граница — строгое неравенство: ровно 1.0 px уже «больше порога 1.0».
        assert_eq!(bucket(0.05, &FB_EDGES), 0);
        assert_eq!(bucket(0.1, &FB_EDGES), 1);
        assert_eq!(bucket(0.99, &FB_EDGES), 3);
        assert_eq!(bucket(1.0, &FB_EDGES), 4);
        assert_eq!(bucket(5.0, &FB_EDGES), 6);
        assert_eq!(bucket(f32::INFINITY, &FB_EDGES), 6);
    }

    #[test]
    fn losses_merge_adds_every_counter() {
        let mut total = TrackLosses::default();
        let one = TrackLosses {
            measurements: 3,
            fb_over: 1,
            error_over: 2,
            partial_cameras: 1,
            by_camera: vec![(1, 0), (2, 1)],
            fb_hist: [1, 0, 0, 0, 0, 0, 2],
            error_hist: [0, 1, 0, 0, 0, 2, 0],
            ..TrackLosses::default()
        };
        total.merge(&one);
        total.merge(&one);
        assert_eq!(total.measurements, 6);
        assert_eq!(total.fb_over, 2);
        assert_eq!(total.error_over, 4);
        assert_eq!(total.partial_cameras, 2);
        assert_eq!(total.fb_hist[0], 2);
        assert_eq!(total.fb_hist[6], 4);
        assert_eq!(total.error_hist[5], 4);
        assert_eq!(total.by_camera, vec![(2, 0), (4, 2)]);
    }

    #[test]
    fn losses_merge_extends_short_by_camera() {
        let mut total = TrackLosses::default();
        let other = TrackLosses {
            by_camera: vec![(1, 0), (2, 1), (3, 2)],
            ..TrackLosses::default()
        };
        total.merge(&other);
        assert_eq!(total.by_camera, vec![(1, 0), (2, 1), (3, 2)]);
    }

    #[test]
    fn table_writes_a_row_per_sample() {
        let mut table = TrackTable::new(2);
        let track = Track::new(42, vec![p2(10.0, 20.0), p2(30.0, 40.0)]);
        table.push(&track, 0, Some(0));
        table.push(&track, 5, Some(166_667));
        assert_eq!(table.len(), 2);

        let dir = std::env::temp_dir().join(format!("fv_track_table_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("tracks.csv");
        table.write_to(&path).expect("write");

        let text = std::fs::read_to_string(&path).expect("read");
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3, "заголовок и две строки");
        assert!(lines[0].starts_with("track_id,sample,pts_micros"));
        assert!(lines[1].starts_with("42,0,0,10.000,20.000,30.000,40.000"));
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn table_writer_matches_in_memory_table_and_survives_early_stop() {
        let dir = std::env::temp_dir().join(format!("fv_track_writer_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let stream_path = dir.join("stream.csv");
        let table_path = dir.join("table.csv");

        let mut live = Track::new(7, vec![p2(10.0, 20.0), p2(30.0, 40.0)]);
        live.accept(
            vec![p2(10.5, 20.5), p2(30.5, 40.5)],
            opts(&[0.1, 0.2]),
            opts(&[1.0, 2.0]),
        );
        let mut dead = Track::new(8, vec![p2(50.0, 60.0), p2(70.0, 80.0)]);
        dead.reject();

        let p3 = Point3::new(1.25, -2.5, 145.75);
        let rows: [(&Track, u64, Option<i64>, Option<TrackPoint3d>); 3] = [
            (
                &live,
                0,
                Some(1_000),
                Some(TrackPoint3d {
                    p: p3,
                    confidence: 0.95,
                    sigma_3d_mm: Some(0.015),
                }),
            ),
            (&dead, 0, Some(1_000), None),
            (
                &live,
                1,
                Some(2_000),
                Some(TrackPoint3d {
                    p: p3,
                    confidence: 0.91,
                    sigma_3d_mm: None,
                }),
            ),
        ];
        let mut table = TrackTable::new(2);
        let mut writer = TrackTableWriter::create(&stream_path, 2).expect("create writer");
        for (track, sample, pts_micros, pt3) in rows {
            table.push_with_3d(track, sample, pts_micros, pt3);
            writer
                .write_row(track, sample, pts_micros, pt3)
                .expect("write row");
        }
        writer.flush().expect("flush");

        // N18: строки сэмплов 0 и 1 уже на диске, хотя писатель ещё жив.
        let streamed = std::fs::read_to_string(&stream_path).expect("read stream");
        assert!(streamed.contains(
            "7,0,1000,10.500,20.500,30.500,40.500,Live,1.2500,-2.5000,145.7500,0.9500,0.01500,"
        ));
        assert!(streamed.contains("7,1,2000,"));
        assert!(streamed.contains("8,0,1000,50.000,60.000,70.000,80.000,Dead,,,,,,"));
        let expected_cols = TrackTable::header().trim_end().split(',').count();
        for line in streamed.lines() {
            assert_eq!(line.split(',').count(), expected_cols, "строка: {line}");
        }

        table.write_to(&table_path).expect("write table");
        let in_memory = std::fs::read_to_string(&table_path).expect("read table");
        assert_eq!(streamed, in_memory, "формат потокового писателя изменился");
        assert!(streamed.starts_with(TrackTable::header()));

        drop(writer);
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn lk_header_for_two_cameras_is_byte_identical_to_legacy() {
        let legacy = "track_id,sample,pts_micros,u0,v0,u1,v1,state,x_mm,y_mm,z_mm,confidence,sigma_3d_mm,fb0,fb1,lk_err0,lk_err1\n";
        assert_eq!(TrackTable::header_for(2), legacy);
        assert_eq!(TrackTable::header(), legacy);
    }

    #[test]
    fn icgn_table_writes_fifteen_columns_with_optional_3d() {
        let dir = std::env::temp_dir().join(format!(
            "fv_icgn_track_writer_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("tracks.csv");

        let mut track = Track::new(7, vec![p2(10.0, 20.0), p2(30.0, 40.0)]);
        track.accept(
            vec![p2(10.5, 20.25), p2(30.5, 40.75)],
            vec![None, None],
            vec![None, None],
        );
        let mut writer = TrackTableWriter::create_icgn(&path, 2).expect("create writer");
        writer
            .write_icgn_row(
                &track,
                2,
                Some(2_000_000),
                Some(TrackPoint3d {
                    p: Point3::new(1.5, -2.0, 150.25),
                    confidence: 0.925,
                    sigma_3d_mm: Some(0.021),
                }),
                &[Some(0.98), Some(0.97)],
            )
            .expect("write row with 3d");
        writer
            .write_icgn_row(
                &track,
                3,
                Some(2_200_000),
                None,
                &[Some(0.96), Some(0.95)],
            )
            .expect("write row without 3d");
        writer.flush().expect("flush");
        drop(writer);

        let text = std::fs::read_to_string(&path).expect("read");
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3, "заголовок и две строки");
        assert_eq!(
            lines[0],
            "track_id,sample,pts_micros,u0,v0,u1,v1,state,x_mm,y_mm,z_mm,confidence,sigma_3d_mm,zncc0,zncc1"
        );
        assert_eq!(
            lines[1],
            "7,2,2000000,10.500,20.250,30.500,40.750,Live,1.5000,-2.0000,150.2500,0.9250,0.02100,0.9800,0.9700"
        );
        assert_eq!(
            lines[2],
            "7,3,2200000,10.500,20.250,30.500,40.750,Live,,,,,,0.9600,0.9500"
        );
        for line in &lines {
            assert_eq!(line.split(',').count(), 15, "строка: {line}");
        }
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn fresh_two_camera_lk_row_is_byte_identical_to_legacy() {
        let track = Track::new(42, vec![p2(10.0, 20.0), p2(30.0, 40.0)]);
        let row = format_track_row(&track, 0, Some(0), None);
        assert_eq!(
            row,
            "42,0,0,10.000,20.000,30.000,40.000,Live,,,,,,0.000,0.000,0.000,0.000\n"
        );
    }

    #[test]
    fn three_camera_track_closes_lost_camera_forever_and_dies_below_two() {
        let mut track = Track::new(
            1,
            vec![p2(0.0, 0.0), p2(1.0, 1.0), p2(2.0, 2.0)],
        );
        assert_eq!(track.state, TrackState::Live);
        assert_eq!(track.visible_cameras(), 3);

        // Шаг 2: камера 2 потеряна — закрывается навсегда, трек жив на (0, 1).
        track.accept(
            vec![p2(10.0, 10.0), p2(11.0, 11.0), None],
            vec![Some(0.1), Some(0.2), None],
            vec![Some(1.0), Some(2.0), None],
        );
        assert_eq!(track.state, TrackState::Live);
        assert_eq!(track.visible_cameras(), 2);
        assert_eq!(track.current[2], None);
        assert_eq!(track.anchor[2], None);
        assert_eq!(track.predicted[2], None);
        assert_eq!(track.fb_px[2], None);
        assert_eq!(track.lk_error[2], None);

        // Шаг 3: камера 2 «восстановилась», но не воскресает.
        track.accept(
            vec![p2(20.0, 20.0), p2(21.0, 21.0), p2(22.0, 22.0)],
            vec![Some(0.3), Some(0.4), Some(0.5)],
            vec![Some(3.0), Some(4.0), Some(5.0)],
        );
        assert_eq!(track.state, TrackState::Live);
        assert_eq!(track.visible_cameras(), 2);
        assert_eq!(track.current[0], Some(point(20.0, 20.0)));
        assert_eq!(track.current[2], None);
        assert_eq!(track.fb_px[2], None);
        assert_eq!(track.anchor[2], None);

        // Шаг 4: провал камеры 1 — осталась одна камера, трек мёртв,
        // а последнее валидное измерение (шаг 3) сохраняется нетронутым.
        track.accept(
            vec![p2(30.0, 30.0), None, p2(32.0, 32.0)],
            vec![Some(0.6), None, Some(0.7)],
            vec![Some(6.0), None, Some(7.0)],
        );
        assert_eq!(track.state, TrackState::Dead);
        assert_eq!(track.current[0], Some(point(20.0, 20.0)));
        assert_eq!(track.current[1], Some(point(21.0, 21.0)));
        assert_eq!(track.current[2], None);
    }

    #[test]
    fn tracks_csv_three_cameras_has_dynamic_columns_and_empty_cells() {
        let dir = std::env::temp_dir().join(format!(
            "fv_track_csv_n3_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let lk_path = dir.join("lk.csv");
        let icgn_path = dir.join("icgn.csv");

        let mut track = Track::new(
            5,
            vec![p2(10.0, 20.0), p2(30.0, 40.0), p2(50.0, 60.0)],
        );
        // Камера 2 потеряна: её ячейки должны быть пустыми.
        track.accept(
            vec![p2(10.5, 20.5), p2(30.5, 40.5), None],
            vec![Some(0.1), Some(0.2), None],
            vec![Some(1.0), Some(2.0), None],
        );
        assert_eq!(track.state, TrackState::Live);

        let mut writer = TrackTableWriter::create(&lk_path, 3).expect("create lk writer");
        writer
            .write_row(&track, 4, Some(4_000), None)
            .expect("write lk row");
        writer.flush().expect("flush");
        drop(writer);
        let lk_text = std::fs::read_to_string(&lk_path).expect("read lk");
        let lk_lines: Vec<_> = lk_text.lines().collect();
        assert_eq!(
            lk_lines[0],
            "track_id,sample,pts_micros,u0,v0,u1,v1,u2,v2,state,x_mm,y_mm,z_mm,confidence,sigma_3d_mm,fb0,fb1,fb2,lk_err0,lk_err1,lk_err2"
        );
        let lk_cols = lk_lines[0].split(',').count();
        for line in &lk_lines {
            assert_eq!(line.split(',').count(), lk_cols, "строка LK: {line}");
        }
        let fields: Vec<_> = lk_lines[1].split(',').collect();
        assert_eq!(fields[7], "");
        assert_eq!(fields[8], "");
        assert_eq!(fields[17], "");
        assert_eq!(fields[20], "");

        let mut writer =
            TrackTableWriter::create_icgn(&icgn_path, 3).expect("create icgn writer");
        writer
            .write_icgn_row(
                &track,
                4,
                Some(4_000),
                None,
                &[Some(0.9), Some(0.8), None],
            )
            .expect("write icgn row");
        writer.flush().expect("flush");
        drop(writer);
        let icgn_text = std::fs::read_to_string(&icgn_path).expect("read icgn");
        let icgn_lines: Vec<_> = icgn_text.lines().collect();
        assert_eq!(
            icgn_lines[0],
            "track_id,sample,pts_micros,u0,v0,u1,v1,u2,v2,state,x_mm,y_mm,z_mm,confidence,sigma_3d_mm,zncc0,zncc1,zncc2"
        );
        let icgn_cols = icgn_lines[0].split(',').count();
        for line in &icgn_lines {
            assert_eq!(line.split(',').count(), icgn_cols, "строка IC-GN: {line}");
        }
        let fields: Vec<_> = icgn_lines[1].split(',').collect();
        assert_eq!(fields[7], "");
        assert_eq!(fields[8], "");
        assert_eq!(fields[17], "");

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
