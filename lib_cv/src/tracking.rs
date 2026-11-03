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

use nalgebra::Point2;
use optical_flow_lk::{TrackStatus, build_pyramid, calc_optical_flow_ex};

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
) -> Vec<TrackOutcome> {
    let num_cameras = anchor_pyramids.len().min(current_pyramids.len());
    let count = anchor_points.first().map(|p| p.len()).unwrap_or(0);
    let mut outcomes: Vec<TrackOutcome> = (0..count)
        .map(|_| TrackOutcome {
            pos: [Point2::new(0.0, 0.0); 2],
            fb_px: [f32::INFINITY; 2],
            error: [f32::INFINITY; 2],
            ok: false,
        })
        .collect();
    if count == 0 {
        return outcomes;
    }
    // Общая проверка: трек жив, только если он измерен ВО ВСЕХ камерах.
    let mut per_camera_ok = vec![true; count];

    for cam in 0..num_cameras {
        let Some(anchor) = anchor_points.get(cam) else {
            continue;
        };
        let anchor_f32: Vec<(f32, f32)> = anchor.iter().map(|p| (p.x as f32, p.y as f32)).collect();
        let predicted_f32: Option<Vec<(f32, f32)>> = predicted
            .get(cam)
            .map(|p| p.iter().map(|q| (q.x as f32, q.y as f32)).collect());

        let forward = calc_optical_flow_ex(
            &anchor_pyramids[cam],
            &current_pyramids[cam],
            &anchor_f32,
            predicted_f32.as_deref(),
            window,
            iterations,
            optical_flow_lk::DEFAULT_MIN_EIGEN_THRESHOLD,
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
            window,
            iterations,
            optical_flow_lk::DEFAULT_MIN_EIGEN_THRESHOLD,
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
            // Остаток LK — единственный признак, который реагирует на поворот
            // текстуры; fb при этом остаётся маленьким.
            let error_ok = max_lk_error <= 0.0 || f.error <= max_lk_error;
            let ok = f.status == TrackStatus::Tracked
                && b.status == TrackStatus::Tracked
                && fb <= fb_threshold_px
                && error_ok;
            if !ok {
                per_camera_ok[i] = false;
            }
        }
    }

    for (i, outcome) in outcomes.iter_mut().enumerate() {
        outcome.ok = per_camera_ok[i] && num_cameras == anchor_points.len();
    }
    outcomes
}

/// Пишет таблицу треков в CSV. Это главный артефакт прогона: строка на
/// (трек, сэмпл), PLY на кадр — производная проекция этой таблицы.
pub struct TrackTable {
    rows: Vec<String>,
}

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
        let mut row = String::with_capacity(160);
        let _ = write!(
            row,
            "{},{},{},{:.3},{:.3},{:.3},{:.3},{:?},{:.3},{:.3},{:.3},{:.3}\n",
            track.id,
            sample,
            pts_micros.unwrap_or(-1),
            track.current[0].x,
            track.current[0].y,
            track.current[1].x,
            track.current[1].y,
            track.state,
            track.fb_px[0],
            track.fb_px[1],
            track.lk_error[0],
            track.lk_error[1],
        );
        self.rows.push(row);
    }

    pub fn header() -> &'static str {
        "track_id,sample,pts_micros,u0,v0,u1,v1,state,fb0,fb1,lk_err0,lk_err1\n"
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
}
