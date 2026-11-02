use std::path::Path;

use ffmpeg::codec::{Context as CodecContext, decoder::Video as VideoDecoder};
use ffmpeg::format::{context::Input, pixel::Pixel};
use ffmpeg::frame::Video as VideoFrame;
use ffmpeg::media::Type;
use ffmpeg::packet::Packet;
use ffmpeg::software::scaling::{Context as ScalingContext, flag::Flags as ScalingFlags};
use ffmpeg::util::error::EAGAIN;
use image::DynamicImage;

// Crate называется `ffmpeg-next`, в коде используем короткий алиас `ffmpeg`.
extern crate ffmpeg_next as ffmpeg;

/// Насколько далеко вперёд имеет смысл прыгать сиком, а не докручивать декодером.
const SEEK_FORWARD_THRESHOLD_MICROS: i64 = 2_000_000;

/// Исход попытки получить кадр. Конец потока — не ошибка (N9/17.4).
#[derive(Debug, Clone, PartialEq)]
pub enum Advance {
    /// Кадр отдан; его PTS доступен через `current_pts_micros()`.
    Frame { pts_micros: Option<i64> },
    /// Поток закончился.
    EndOfStream,
    /// Ближайший доступный кадр оказался дальше цели больше чем на допуск
    /// (дефицит пакетов или гэп во времени).
    Gap { got_micros: i64, target_micros: i64 },
}

/// Ошибки чтения видео. Отдельный тип нужен, чтобы отличать штатный конец
/// потока от реальной поломки (N9/17.4): раньше `runner` ловил `Err` как «EOF».
#[derive(Debug)]
pub enum VideoError {
    Ffmpeg(ffmpeg::Error),
    Other(String),
}

impl std::fmt::Display for VideoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ffmpeg(e) => write!(f, "{e}"),
            Self::Other(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for VideoError {}

impl From<ffmpeg::Error> for VideoError {
    fn from(e: ffmpeg::Error) -> Self {
        Self::Ffmpeg(e)
    }
}

impl From<String> for VideoError {
    fn from(s: String) -> Self {
        Self::Other(s)
    }
}

impl From<&str> for VideoError {
    fn from(s: &str) -> Self {
        Self::Other(s.to_owned())
    }
}

pub struct VideoPlayer {
    input: Input,
    video_stream_index: usize,
    decoder: VideoDecoder,
    scaler: ScalingContext,
    size: (u32, u32),
    current_frame: u64,
    pub current_time_in_seconds: f64,
    total_frames: u64,
    duration_seconds: f64,
    frame_rate: f32,
    color_image: DynamicImage,
    /// Длительность одного тика `time_base` в секундах (для перевода PTS).
    time_base_seconds: f64,
    /// `stream.start_time()` в микросекундах: PTS потока может начинаться не с нуля.
    start_time_micros: i64,
    /// PTS текущего кадра в микросекундах от начала потока (фактический, не запрошенный).
    current_pts_micros: Option<i64>,
    /// Декодеру уже отправлен EOF — повторно отправлять нельзя.
    eof_sent: bool,
    /// Кадр, оказавшийся перед целью: нужен, чтобы выбрать ближайший (VFR).
    pending: Option<(i64, DynamicImage)>,
}

impl VideoPlayer {
    pub fn new(path: &Path) -> Result<Self, VideoError> {
        let input = ffmpeg::format::input(path)?;
        let stream = input
            .streams()
            .best(Type::Video)
            .ok_or(VideoError::Other("Не удалось найти видеопоток".into()))?;
        let video_stream_index = stream.index();
        let time_base_seconds = f64::from(stream.time_base());
        let start_time_micros = (stream.start_time() as f64 * time_base_seconds * 1e6) as i64;

        let decoder = CodecContext::from_parameters(stream.parameters())?
            .decoder()
            .video()?;

        let size = (decoder.width(), decoder.height());

        let scaler = ScalingContext::get(
            decoder.format(),
            size.0,
            size.1,
            Pixel::RGB24,
            size.0,
            size.1,
            ScalingFlags::AREA,
        )?;

        let frame_rate = {
            let rate = stream.rate();
            let rate = if rate.numerator() > 0 && rate.denominator() > 0 {
                rate
            } else {
                stream.avg_frame_rate()
            };
            if rate.denominator() > 0 {
                rate.numerator() as f32 / rate.denominator() as f32
            } else {
                0.0
            }
        };

        let total_frames = stream.frames().max(0) as u64;
        // У MKV/WebM и некоторых MP4 duration потока не заполнен — берём из контейнера.
        let duration_seconds = if stream.duration() > 0 {
            stream.duration() as f64 * f64::from(stream.time_base())
        } else {
            input.duration() as f64 / 1_000_000.0
        };

        let mut player = Self {
            input,
            video_stream_index,
            decoder,
            scaler,
            size,
            current_frame: 0,
            current_time_in_seconds: 0.0,
            total_frames,
            duration_seconds,
            frame_rate,
            color_image: DynamicImage::default(),
            time_base_seconds,
            start_time_micros,
            current_pts_micros: None,
            eof_sent: false,
            pending: None,
        };

        player.update_frame()?;
        Ok(player)
    }

    /// Шаг вперёд на `amount` кадров (по номинальной частоте), с точностью до PTS.
    pub fn rewind_forward(&mut self, amount: u64) -> Result<(), VideoError> {
        let interval = self.frame_interval_micros();
        let base = self.current_pts_micros.ok_or_else(|| {
            VideoError::Other("Неизвестен PTS текущего кадра".into())
        })?;
        let target = base + amount as i64 * interval;
        match self.frame_nearest(target, interval / 2)? {
            Advance::Frame { .. } | Advance::Gap { .. } => Ok(()),
            Advance::EndOfStream => Err(VideoError::Other(format!(
                "Видео закончилось: цель {target} мкс от начала"
            ))),
        }
    }

    /// Шаг назад на `amount` кадров; кадр 0 достижим (7.7).
    pub fn rewind_backward(&mut self, amount: u64) -> Result<(), VideoError> {
        let interval = self.frame_interval_micros();
        let base = self.current_pts_micros.ok_or_else(|| {
            VideoError::Other("Неизвестен PTS текущего кадра".into())
        })?;
        let target = (base - amount as i64 * interval).max(0);
        match self.frame_nearest(target, interval / 2)? {
            Advance::Frame { .. } | Advance::Gap { .. } => Ok(()),
            Advance::EndOfStream => Err(VideoError::Other(
                "Не удалось вернуться к предыдущему кадру".into(),
            )),
        }
    }

    /// Длительность кадра по номинальной частоте (для шага и допуска).
    fn frame_interval_micros(&self) -> i64 {
        if self.frame_rate > 0.0 {
            (1e6 / self.frame_rate as f64) as i64
        } else {
            33_333
        }
    }

    pub fn seek_to_time(&mut self, seconds: f64) -> Result<(), VideoError> {
        if !(0.0..self.duration_seconds).contains(&seconds) {
            return Err(format!("Время {seconds} находится за пределами видео").into());
        }
        let target = (seconds * 1e6) as i64;
        let tolerance = self.frame_interval_micros();
        match self.frame_nearest(target, tolerance)? {
            Advance::Frame { .. } | Advance::Gap { .. } => Ok(()),
            Advance::EndOfStream => Err(format!("В момент {seconds} с кадров нет").into()),
        }
    }

    pub fn seek_to_frame(&mut self, frame: u64) -> Result<(), VideoError> {
        if self.frame_rate <= 0.0 {
            return Err(VideoError::Other(
                "Неизвестна частота кадров, индекс кадра неприменим".into(),
            ));
        }
        let target = (frame as f64 / self.frame_rate as f64 * 1e6) as i64;
        let tolerance = self.frame_interval_micros();
        match self.frame_nearest(target, tolerance)? {
            Advance::Frame { .. } | Advance::Gap { .. } => Ok(()),
            Advance::EndOfStream => Err(format!("Кадра {frame} нет в видео").into()),
        }
    }

    pub fn update_frame(&mut self) -> Result<(), VideoError> {
        let Some((rgb_frame, pts)) = self.decode_next_frame()? else {
            return Err(VideoError::Other("Видео закончилось".into()));
        };
        self.color_image = rgb_frame_to_dynamic_image(&rgb_frame)?;
        self.current_pts_micros = pts;
        if let Some(pts) = pts {
            // Время кадра — фактическое, из PTS, а не запрошенное (7.1/N3).
            self.current_time_in_seconds = pts as f64 / 1e6;
            if self.frame_rate > 0.0 {
                self.current_frame = (self.current_time_in_seconds * self.frame_rate as f64) as u64;
            }
        }
        Ok(())
    }

    /// Перевод тиков потока в микросекунды с учётом ненулевого `start_time`.
    fn ticks_to_micros(&self, ticks: i64) -> i64 {
        ((ticks as f64 * self.time_base_seconds * 1e6) as i64) - self.start_time_micros
    }

    /// Фактический PTS текущего кадра в микросекундах от начала потока.
    pub fn current_pts_micros(&self) -> Option<i64> { self.current_pts_micros }

    /// Номинальная частота кадров (для шага по умолчанию; при VFR — только номинал).
    pub fn nominal_fps(&self) -> f32 { self.frame_rate }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    pub fn length_in_seconds(&self) -> f64 {
        self.duration_seconds
    }

    pub fn update_current_time_from_frame(&mut self) {
        self.current_time_in_seconds = self.current_frame as f64 / self.frame_rate as f64;
    }

    pub fn update_current_frame_from_time_in_seconds(&mut self, seconds: f64) {
        self.current_frame = (seconds * self.frame_rate as f64) as u64;
        if self.current_frame >= self.total_frames {
            self.current_frame = self.total_frames.saturating_sub(1);
        }
    }

    pub fn current_frame(&self) -> u64 {
        self.current_frame
    }

    pub fn dynamic_image(&self) -> &DynamicImage {
        &self.color_image
    }

    pub fn _frame_rate(&self) -> f32 {
        self.frame_rate
    }

    pub fn total_frames(&self) -> u64 {
        self.total_frames
    }

    /// Перейти к ключевому кадру **не позже** `timestamp_micros` и сбросить декодер.
    /// Верхняя граница `..target + 1` обязательна: с окном `target ± 1 с` демуксер
    /// мог отдать ключевой кадр ПОСЛЕ цели (N9), а не только до неё.
    fn seek(&mut self, timestamp_micros: i64) -> Result<(), VideoError> {
        let target = (timestamp_micros + self.start_time_micros).max(0);
        let result = self.input.seek(target, ..target + 1);
        // avformat_seek_file может сбросить демуксер даже при ошибке,
        // поэтому буферы декодера сбрасываем всегда.
        self.decoder.flush();
        self.eof_sent = false;
        self.current_pts_micros = None;
        result?;
        Ok(())
    }

    /// Отдать кадр, **ближайший** к `target` по PTS (может быть и до цели).
    ///
    /// Именно «ближайший», а не «первый не раньше»: на VFR-потоке шаг по
    /// номинальной частоте не попадает в границы кадров, и выбор «первого после»
    /// систематически съезжает вперёд — на exp_4 это давало ~1 лишний кадр за шаг
    /// (86 сэмплов вместо 103).
    pub fn frame_nearest(
        &mut self,
        target_micros: i64,
        tolerance_micros: i64,
    ) -> Result<Advance, VideoError> {
        let need_seek = match self.current_pts_micros {
            None => true,
            Some(cur) => target_micros < cur || target_micros - cur > SEEK_FORWARD_THRESHOLD_MICROS,
        };
        if need_seek {
            self.seek(target_micros)?;
        }
        self.pending = None;

        loop {
            match self.decode_next_frame()? {
                Some((rgb_frame, pts)) => match pts {
                    // До цели — держим как кандидата «снизу» и читаем дальше.
                    Some(p) if p < target_micros => {
                        self.pending = Some((p, rgb_frame_to_dynamic_image(&rgb_frame)?));
                    }
                    Some(p) => {
                        let take_previous = self
                            .pending
                            .as_ref()
                            .is_some_and(|(pp, _)| target_micros - pp <= p - target_micros);
                        if take_previous {
                            let (pp, image) = self.pending.take().expect("проверено выше");
                            self.color_image = image;
                            self.current_pts_micros = Some(pp);
                            self.current_time_in_seconds = pp as f64 / 1e6;
                            self.sync_frame_counter();
                            return Ok(self.classify(pp, target_micros, tolerance_micros));
                        }
                        self.pending = None;
                        self.color_image = rgb_frame_to_dynamic_image(&rgb_frame)?;
                        self.current_pts_micros = Some(p);
                        self.current_time_in_seconds = p as f64 / 1e6;
                        self.sync_frame_counter();
                        return Ok(self.classify(p, target_micros, tolerance_micros));
                    }
                    // PTS неизвестен (битый поток) — отдаём кадр как есть.
                    None => {
                        self.pending = None;
                        self.color_image = rgb_frame_to_dynamic_image(&rgb_frame)?;
                        return Ok(Advance::Frame { pts_micros: None });
                    }
                },
                None => {
                    // Поток кончился: если остался кандидат «снизу» — он и есть ближайший.
                    if let Some((pp, image)) = self.pending.take() {
                        self.color_image = image;
                        self.current_pts_micros = Some(pp);
                        self.current_time_in_seconds = pp as f64 / 1e6;
                        self.sync_frame_counter();
                        return Ok(self.classify(pp, target_micros, tolerance_micros));
                    }
                    return Ok(Advance::EndOfStream);
                }
            }
        }
    }

    fn classify(&self, pts: i64, target: i64, tolerance: i64) -> Advance {
        if (pts - target).abs() > tolerance {
            Advance::Gap {
                got_micros: pts,
                target_micros: target,
            }
        } else {
            Advance::Frame { pts_micros: Some(pts) }
        }
    }

    fn sync_frame_counter(&mut self) {
        if self.frame_rate > 0.0 {
            self.current_frame = (self.current_time_in_seconds * self.frame_rate as f64) as u64;
        }
    }

    /// Единственный примитив выборки: отдать первый кадр с `pts >= target`.
    ///
    /// Сик делается только если цель позади головы чтения или далеко впереди —
    /// на монотонном проходе контейнер не трогается вовсе (было ~11.8k seek'ов
    /// за прогон). Именно это свойство закрывает N9: кадр отдаётся, когда его
    /// PTS действительно дошёл до цели, а не «первый после ключевого».
    pub fn frame_at_or_after(
        &mut self,
        target_micros: i64,
        tolerance_micros: i64,
    ) -> Result<Advance, VideoError> {
        let need_seek = match self.current_pts_micros {
            None => true,
            Some(cur) => target_micros < cur || target_micros - cur > SEEK_FORWARD_THRESHOLD_MICROS,
        };
        if need_seek {
            self.seek(target_micros)?;
        }

        loop {
            match self.decode_next_frame()? {
                Some((rgb_frame, pts)) => {
                    self.color_image = rgb_frame_to_dynamic_image(&rgb_frame)?;
                    self.current_pts_micros = pts;
                    if let Some(pts) = pts {
                        self.current_time_in_seconds = pts as f64 / 1e6;
                        if self.frame_rate > 0.0 {
                            self.current_frame =
                                (self.current_time_in_seconds * self.frame_rate as f64) as u64;
                        }
                        if pts >= target_micros {
                            return if pts - target_micros > tolerance_micros {
                                Ok(Advance::Gap {
                                    got_micros: pts,
                                    target_micros,
                                })
                            } else {
                                Ok(Advance::Frame {
                                    pts_micros: Some(pts),
                                })
                            };
                        }
                    } else {
                        // PTS неизвестен (битый поток) — отдаём кадр как есть.
                        return Ok(Advance::Frame { pts_micros: None });
                    }
                }
                None => return Ok(Advance::EndOfStream),
            }
        }
    }

    /// Декодировать следующий кадр и переконвертировать его в RGB24.
    fn decode_next_frame(&mut self) -> Result<Option<(VideoFrame, Option<i64>)>, VideoError> {
        let mut decoded = VideoFrame::empty();
        loop {
            match self.decoder.receive_frame(&mut decoded) {
                Ok(()) => {
                    // PTS кадра, а не пакета: best_effort_timestamp в шкале потока.
                    let pts = decoded.timestamp().map(|ticks| self.ticks_to_micros(ticks));
                    let mut rgb_frame = VideoFrame::empty();
                    self.scaler.run(&decoded, &mut rgb_frame)?;
                    return Ok(Some((rgb_frame, pts)));
                }
                // Декодеру нужны данные: читаем следующий пакет видеопотока.
                Err(ffmpeg::Error::Other { errno }) if errno == EAGAIN => {}
                // Декодер опустошён и достигнут конец потока — это штатный конец.
                Err(ffmpeg::Error::Eof) => return Ok(None),
                Err(e) => return Err(format!("Проблема в декодировании кадра: {e}").into()),
            }

            match self.next_video_packet()? {
                Some(packet) => self.decoder.send_packet(&packet)?,
                // Видеопоток закончился — дренируем декодер от оставшихся кадров.
                None => {
                    if self.eof_sent {
                        return Ok(None);
                    }
                    self.decoder.send_eof()?;
                    self.eof_sent = true;
                }
            }
        }
    }

    /// Прочитать следующий пакет, принадлежащий нашему видеопотоку.
    fn next_video_packet(&mut self) -> Result<Option<Packet>, VideoError> {
        for (stream, packet) in self.input.packets() {
            if stream.index() == self.video_stream_index {
                return Ok(Some(packet));
            }
        }
        Ok(None)
    }
}

/// Копирует данные RGB24-кадра в DynamicImage с учётом stride (linesize)
/// строки, который может быть больше `width * 3`.
fn rgb_frame_to_dynamic_image(
    frame: &VideoFrame,
) -> Result<DynamicImage, VideoError> {
    let width = frame.width();
    let height = frame.height();
    let stride = frame.stride(0);
    let bytes_per_row = width as usize * 3;

    let mut pixels = Vec::with_capacity(bytes_per_row * height as usize);
    for row in 0..height as usize {
        let start = row * stride;
        pixels.extend_from_slice(&frame.data(0)[start..start + bytes_per_row]);
    }

    let rgb_image = image::RgbImage::from_raw(width, height, pixels)
        .ok_or("Проблема при создании RgbImage из raw данных")?;

    Ok(DynamicImage::ImageRgb8(rgb_image))
}
