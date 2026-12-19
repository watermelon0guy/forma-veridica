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
    /// Координаты на якорном кадре (искажённые пиксели, как их видит LK).
    pub anchor: [Point2<f64>; 2],
    /// Текущие координаты (искажённые пиксели).
    pub current: [Point2<f64>; 2],
    /// Предсказание для следующего шага — позиция с прошлого успешного кадра.
    pub predicted: [Point2<f64>; 2],
    pub state: TrackState,
    /// Невязка прямой-обратной проверки, px (по камерам).
    pub fb_px: [f32; 2],
    /// Средний фотометрический остаток LK (по камерам).
    pub lk_error: [f32; 2],
}

impl Track {
    pub fn new(id: u64, anchor: [Point2<f64>; 2]) -> Self {
        Self {
            id,
            anchor,
            current: anchor,
            predicted: anchor,
            state: TrackState::Live,
            fb_px: [0.0; 2],
            lk_error: [0.0; 2],
        }
    }

    /// Принять измерение на текущем кадре.
    pub fn accept(&mut self, pos: [Point2<f64>; 2], fb_px: [f32; 2], lk_error: [f32; 2]) {
        // Мёртвый трек не воскресает: идентичность точки не должна
        // переиспользоваться после того, как она потеряна.
        if self.state.is_dead() {
            return;
        }
        self.current = pos;
        self.predicted = pos;
        self.fb_px = fb_px;
        self.lk_error = lk_error;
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
#[derive(Debug, Clone, Copy)]
pub struct TrackOutcome {
    pub pos: [Point2<f64>; 2],
    /// Невязка прямой-обратной проверки, px.
    pub fb_px: [f32; 2],
    /// Средний фотометрический остаток LK.
    pub error: [f32; 2],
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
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
    /// (измерений, провалов) по камерам — чтобы видеть, слабее ли одна оптика.
    pub by_camera: [(usize, usize); 4],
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

    fn cameras_line(by_camera: &[(usize, usize); 4]) -> String {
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
/// выбраны сиды), `anchor_points` — позиции треков на нём, `predicted` — с чего
/// начинать поиск. Возвращает по одному измерению на трек, в том же порядке,
/// что и точки.
pub fn track_from_anchor(
    anchor_pyramids: &[Vec<image::GrayImage>],
    current_pyramids: &[Vec<image::GrayImage>],
    anchor_points: &[Vec<Point2<f64>>],
    predicted: &[Vec<Point2<f64>>],
    window: usize,
    iterations: usize,
    fb_threshold_px: f32,
    max_lk_error: f32,
) -> (Vec<TrackOutcome>, TrackLosses) {
    let num_cameras = anchor_pyramids.len().min(current_pyramids.len());
    let count = anchor_points.first().map(|p| p.len()).unwrap_or(0);
    let mut losses = TrackLosses::default();
    let mut outcomes: Vec<TrackOutcome> = (0..count)
        .map(|_| TrackOutcome {
            pos: [Point2::new(0.0, 0.0); 2],
            fb_px: [f32::INFINITY; 2],
            error: [f32::INFINITY; 2],
            ok: false,
        })
        .collect();
    if count == 0 {
        return (outcomes, losses);
    }
    // Общая проверка: трек жив, только если он измерен ВО ВСЕХ камерах.
    let mut per_camera_ok = vec![true; count];
    let mut failed_cameras = vec![0usize; count];

    for cam in 0..num_cameras {
        let Some(anchor) = anchor_points.get(cam) else {
            continue;
        };
        let anchor_f32: Vec<(f32, f32)> = anchor.iter().map(|p| (p.x as f32, p.y as f32)).collect();
        let predicted_f32: Option<Vec<(f32, f32)>> = predicted
            .get(cam)
            .map(|p| p.iter().map(|q| (q.x as f32, q.y as f32)).collect());

        let lk_params = TrackParams {
            window_size: window,
            max_iterations: iterations,
            min_eigen_threshold: optical_flow_lk::DEFAULT_MIN_EIGEN_THRESHOLD,
        };
        let forward = calc_optical_flow_ex(
            &anchor_pyramids[cam],
            &current_pyramids[cam],
            &anchor_f32,
            predicted_f32.as_deref(),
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

        for (i, outcome) in outcomes.iter_mut().enumerate() {
            let f = &forward[i];
            let b = &backward[i];
            let dx = b.pos.0 - anchor_f32[i].0;
            let dy = b.pos.1 - anchor_f32[i].1;
            let fb = (dx * dx + dy * dy).sqrt();
            outcome.pos[cam] = Point2::new(f.pos.0 as f64, f.pos.1 as f64);
            outcome.fb_px[cam] = fb;
            outcome.error[cam] = f.error;
            losses.measurements += 1;
            if let Some(entry) = losses.by_camera.get_mut(cam) {
                entry.0 += 1;
            }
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
            if reason != REASON_NONE {
                per_camera_ok[i] = false;
                failed_cameras[i] += 1;
                if let Some(entry) = losses.by_camera.get_mut(cam) {
                    entry.1 += 1;
                }
            }
        }
    }

    for (i, outcome) in outcomes.iter_mut().enumerate() {
        outcome.ok = per_camera_ok[i] && num_cameras == anchor_points.len();
        // Частичный провал: в одной камере измерено, в другой нет — трек всё
        // равно гибнет, но причина другая, и её надо видеть отдельно.
        if !outcome.ok && failed_cameras[i] > 0 && failed_cameras[i] < num_cameras {
            losses.partial_cameras += 1;
        }
    }
    (outcomes, losses)
}

/// Пишет таблицу треков в CSV. Это главный артефакт прогона: строка на
/// (трек, сэмпл), PLY на кадр — производная проекция этой таблицы.
pub struct TrackTable {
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

/// Форматирование одной строки `tracks.csv` (LK). Одна функция на оба писателя,
/// чтобы потоковый и буферный варианты не разъехались по формату.
fn format_track_row(
    track: &Track,
    sample: u64,
    pts_micros: Option<i64>,
    point_3d: Option<TrackPoint3d>,
) -> String {
    let mut row = String::with_capacity(200);
    let _ = write!(
        row,
        "{},{},{},{:.3},{:.3},{:.3},{:.3},{:?},",
        track.id,
        sample,
        pts_micros.unwrap_or(-1),
        track.current[0].x,
        track.current[0].y,
        track.current[1].x,
        track.current[1].y,
        track.state,
    );
    write_point3d_csv(&mut row, point_3d);
    let _ = writeln!(
        row,
        ",{:.3},{:.3},{:.3},{:.3}",
        track.fb_px[0],
        track.fb_px[1],
        track.lk_error[0],
        track.lk_error[1],
    );
    row
}

/// Потоковый писатель таблицы треков (N18).
///
/// В отличие от `TrackTable`, строки сразу уходят в файл: сбой на любом
/// следующем шаге прогона не теряет уже измеренные треки.
pub struct TrackTableWriter {
    writer: std::io::BufWriter<std::fs::File>,
}

impl TrackTableWriter {
    /// Создать/усечь файл, записать заголовок и сбросить его на диск.
    pub fn create(path: &std::path::Path) -> std::io::Result<Self> {
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        writer.write_all(TrackTable::header().as_bytes())?;
        writer.flush()?;
        Ok(Self { writer })
    }

    /// Создать таблицу треков IC-GN: те же колонки идентификатора, сэмпла и
    /// координат, вместо fb/остатка LK — ZNCC по камерам.
    pub fn create_icgn(path: &std::path::Path) -> std::io::Result<Self> {
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        writer.write_all(ICGN_HEADER.as_bytes())?;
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
        zncc: [f32; 2],
    ) -> std::io::Result<()> {
        let mut row = String::with_capacity(180);
        let _ = write!(
            row,
            "{},{},{},{:.3},{:.3},{:.3},{:.3},{:?},",
            track.id,
            sample,
            pts_micros.unwrap_or(-1),
            track.current[0].x,
            track.current[0].y,
            track.current[1].x,
            track.current[1].y,
            track.state,
        );
        write_point3d_csv(&mut row, point_3d);
        let _ = writeln!(row, ",{:.4},{:.4}", zncc[0], zncc[1]);
        self.writer.write_all(row.as_bytes())
    }

    /// Сбросить буфер на диск.
    pub fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

const ICGN_HEADER: &str =
    "track_id,sample,pts_micros,u0,v0,u1,v1,state,x_mm,y_mm,z_mm,confidence,sigma_3d_mm,zncc0,zncc1\n";

impl Default for TrackTable {
    fn default() -> Self {
        Self::new()
    }
}

impl TrackTable {
    pub fn new() -> Self {
        Self {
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

    pub fn header() -> &'static str {
        "track_id,sample,pts_micros,u0,v0,u1,v1,state,x_mm,y_mm,z_mm,confidence,sigma_3d_mm,fb0,fb1,lk_err0,lk_err1\n"
    }

    pub fn write_to(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut text = String::with_capacity(Self::header().len() + self.rows.len() * 80);
        text.push_str(Self::header());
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

    #[test]
    fn a_failed_measurement_kills_the_track_at_once() {
        let mut track = Track::new(1, [point(0.0, 0.0), point(1.0, 1.0)]);
        assert_eq!(track.state, TrackState::Live);

        track.reject();
        assert_eq!(track.state, TrackState::Dead);
        // Повторные провалы состояние не меняют.
        track.reject();
        assert_eq!(track.state, TrackState::Dead);
    }

    #[test]
    fn dead_track_does_not_come_back() {
        let mut track = Track::new(1, [point(0.0, 0.0), point(1.0, 1.0)]);
        track.reject();

        // «Удачное» измерение после потери игнорируется: идентичность точки
        // не переиспользуется.
        track.accept(
            [point(2.0, 3.0), point(4.0, 5.0)],
            [0.2, 0.3],
            [1.0, 2.0],
        );
        assert_eq!(track.state, TrackState::Dead);
        assert_eq!(track.current[0], point(0.0, 0.0));
    }

    #[test]
    fn rejection_does_not_move_the_point() {
        let mut track = Track::new(1, [point(0.0, 0.0), point(1.0, 1.0)]);
        track.accept(
            [point(7.0, 8.0), point(9.0, 10.0)],
            [0.0, 0.0],
            [0.0, 0.0],
        );
        track.reject();
        // Координаты остаются последним измерением — выдумывать их нельзя.
        assert_eq!(track.current[0], point(7.0, 8.0));
        assert_eq!(track.predicted[0], point(7.0, 8.0));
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
    }

    #[test]
    fn table_writes_a_row_per_sample() {
        let mut table = TrackTable::new();
        let track = Track::new(42, [point(10.0, 20.0), point(30.0, 40.0)]);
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
        let dir = std::env::temp_dir().join(format!(
            "fv_track_writer_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let stream_path = dir.join("stream.csv");
        let table_path = dir.join("table.csv");

        let mut live = Track::new(7, [point(10.0, 20.0), point(30.0, 40.0)]);
        live.accept(
            [point(10.5, 20.5), point(30.5, 40.5)],
            [0.1, 0.2],
            [1.0, 2.0],
        );
        let mut dead = Track::new(8, [point(50.0, 60.0), point(70.0, 80.0)]);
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
        let mut table = TrackTable::new();
        let mut writer = TrackTableWriter::create(&stream_path).expect("create writer");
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
    fn icgn_table_writes_fifteen_columns_with_optional_3d() {
        let dir = std::env::temp_dir().join(format!(
            "fv_icgn_track_writer_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("tracks.csv");

        let mut track = Track::new(7, [point(10.0, 20.0), point(30.0, 40.0)]);
        track.accept(
            [point(10.5, 20.25), point(30.5, 40.75)],
            [0.0; 2],
            [0.0; 2],
        );
        let mut writer = TrackTableWriter::create_icgn(&path).expect("create writer");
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
                [0.98, 0.97],
            )
            .expect("write row with 3d");
        writer
            .write_icgn_row(&track, 3, Some(2_200_000), None, [0.96, 0.95])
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
}
