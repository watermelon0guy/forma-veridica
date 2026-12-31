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

/// `AV_NOPTS_VALUE`: у потоков без оценённого старта `stream.start_time()` отдаёт его.
const AV_NOPTS_VALUE: i64 = i64::MIN;

/// Ошибки чтения видео. Отдельный тип нужен, чтобы отличать штатный конец
/// потока от реальной поломки (N9/17.4).
#[derive(Debug)]
pub enum VideoError {
    /// Штатный конец потока — не поломка.
    EndOfStream,
    Ffmpeg(ffmpeg::Error),
    Decode(ffmpeg::Error),
    Other(String),
}

impl std::fmt::Display for VideoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EndOfStream => write!(f, "видео закончилось"),
            Self::Ffmpeg(e) | Self::Decode(e) => write!(f, "{e}"),
            Self::Other(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for VideoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ffmpeg(e) | Self::Decode(e) => Some(e),
            _ => None,
        }
    }
}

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

/// Исход попытки получить кадр. Конец потока — не ошибка (N9/17.4).
#[derive(Debug, Clone, PartialEq)]
pub enum Advance {
    /// Кадр отдан; его PTS доступен через `current_pts_micros()`.
    Frame { pts_micros: Option<i64> },
    /// Поток закончился.
    EndOfStream,
    /// Ближайший доступный кадр оказался дальше цели больше чем на допуск
    /// (реальный разрыв во времени, а не «поток медленнее номинала»).
    Gap { got_micros: i64, target_micros: i64 },
}

/// Перевод тиков `time_base` в микросекунды без переполнения.
fn rescale_to_micros(ticks: i64, num: i64, den: i64) -> i64 {
    if den == 0 || num <= 0 || ticks == AV_NOPTS_VALUE {
        return 0;
    }
    let value = (ticks as i128) * (num as i128) * 1_000_000 / (den as i128);
    value.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// Длительность и число кадров по метаданным потока с запасными вариантами.
///
/// `stream_duration`/`container_duration_us` могут быть `AV_NOPTS_VALUE`
/// (`i64::MIN`), поэтому проверяем строгое `> 0`, а не только ненулевость.
fn resolve_duration_and_frames(
    stream_duration: i64,
    time_base: f64,
    container_duration_us: i64,
    stream_frames: i64,
    frame_rate: f32,
) -> (f64, u64) {
    let duration_seconds = if stream_duration > 0 && time_base.is_finite() && time_base > 0.0 {
        stream_duration as f64 * time_base
    } else if container_duration_us > 0 {
        container_duration_us as f64 / 1_000_000.0
    } else if stream_frames > 0 && frame_rate.is_finite() && frame_rate > 0.0 {
        stream_frames as f64 / frame_rate as f64
    } else {
        0.0
    };

    let total_frames = if stream_frames > 0 {
        stream_frames as u64
    } else if duration_seconds > 0.0 && frame_rate.is_finite() && frame_rate > 0.0 {
        (duration_seconds * frame_rate as f64).round().max(0.0) as u64
    } else {
        0
    };

    (duration_seconds, total_frames)
}

/// Уже известный плееру кадр: тот, что на экране, или декодированный про запас.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Known {
    Current,
    Lookahead,
}

/// Куда встают известные кадры относительно цели: какой из них кандидат «снизу»
/// (не позже цели) и годится ли запасной как кандидат «сверху».
///
/// Запасной кадр всегда позже текущего, поэтому «снизу» он вытесняет текущий, а
/// «сверху» — нет: тогда текущий остаётся кандидатом, и ближайший выбирается из двух.
fn place_known(current: Option<i64>, lookahead: Option<i64>, target: i64) -> (Option<Known>, bool) {
    let current_below = current.filter(|cur| *cur <= target).map(|_| Known::Current);
    match lookahead {
        Some(pts) if pts < target => (Some(Known::Lookahead), false),
        Some(_) => (current_below, true),
        None => (current_below, false),
    }
}

pub struct VideoPlayer {
    input: Input,
    video_stream_index: usize,
    decoder: VideoDecoder,
    scaler: ScalingContext,
    size: (u32, u32),
    /// Счётчик отданных кадров (не вычисляется из PTS: усечение даёт коллизии).
    current_frame: u64,
    pub current_time_in_seconds: f64,
    total_frames: u64,
    duration_seconds: f64,
    frame_rate: f32,
    color_image: DynamicImage,
    /// Числитель `time_base` потока (перевод PTS целочисленный).
    time_base_num: i64,
    /// Знаменатель `time_base` потока.
    time_base_den: i64,
    /// `stream.start_time()` в микросекундах: PTS может начинаться не с нуля.
    start_time_micros: i64,
    /// PTS текущего кадра в микросекундах от начала потока (фактический).
    current_pts_micros: Option<i64>,
    /// Декодеру уже отправлен EOF — повторно отправлять нельзя.
    eof_sent: bool,
    /// Сколько кадров декодировано всего.
    decoded_frames: u64,
    /// Уже декодированный кадр, не понадобившийся в прошлом вызове.
    lookahead: Option<(i64, VideoFrame)>,
}

impl VideoPlayer {
    pub fn new(path: &Path) -> Result<Self, VideoError> {
        let input = ffmpeg::format::input(path)?;
        let stream = input
            .streams()
            .best(Type::Video)
            .ok_or(VideoError::Other("Не удалось найти видеопоток".into()))?;
        let video_stream_index = stream.index();

        let tb = stream.time_base();
        let time_base_num = i64::from(tb.numerator());
        let time_base_den = i64::from(tb.denominator());
        let raw_start = stream.start_time();
        let start_time_micros = if raw_start == AV_NOPTS_VALUE {
            log::warn!("Поток без корректного start_time, считаю его нулевым");
            0
        } else {
            rescale_to_micros(raw_start, time_base_num, time_base_den)
        };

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

        // У MKV/WebM и некоторых MP4 duration потока не заполнен — берём из контейнера.
        let (duration_seconds, total_frames) = resolve_duration_and_frames(
            stream.duration(),
            f64::from(stream.time_base()),
            input.duration(),
            stream.frames(),
            frame_rate,
        );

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
            time_base_num,
            time_base_den,
            start_time_micros,
            current_pts_micros: None,
            eof_sent: false,
            decoded_frames: 0,
            lookahead: None,
        };

        player.update_frame()?;
        Ok(player)
    }

    /// Шаг вперёд на `amount` кадров (по номинальной частоте), с точностью до PTS.
    pub fn rewind_forward(&mut self, amount: u64) -> Result<(), VideoError> {
        let interval = self.frame_interval_micros();
        let base = self
            .current_pts_micros
            .ok_or_else(|| VideoError::Other("Неизвестен PTS текущего кадра".into()))?;
        let target = base + amount as i64 * interval;
        match self.frame_nearest(target, interval)? {
            Advance::Frame { .. } | Advance::Gap { .. } => Ok(()),
            Advance::EndOfStream => Err(VideoError::EndOfStream),
        }
    }

    /// Шаг назад на `amount` кадров; левее кадра 0 цель клампится в начало видео.
    pub fn rewind_backward(&mut self, amount: u64) -> Result<(), VideoError> {
        let interval = self.frame_interval_micros();
        let base = self
            .current_pts_micros
            .ok_or_else(|| VideoError::Other("Неизвестен PTS текущего кадра".into()))?;
        let target = (base - amount as i64 * interval).max(0);
        match self.frame_nearest(target, interval)? {
            Advance::Frame { .. } | Advance::Gap { .. } => Ok(()),
            Advance::EndOfStream => Err(VideoError::EndOfStream),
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

    /// Перемотать плеер к кадру, ближайшему к `seconds` в полуинтервале `[0, duration)`.
    /// Если декодер уже стоит на последнем кадре потока и запрошенное время лежит
    /// правее него в `[0, duration)`, возвращает `Ok(())`, оставаясь на последнем кадре.
    pub fn seek_to_time(&mut self, seconds: f64) -> Result<(), VideoError> {
        // Без известной длительности допустима только позиция 0: плеер уже на кадре 0.
        if self.duration_seconds <= 0.0 {
            if seconds == 0.0 {
                return Ok(());
            }
            return Err(format!("Время {seconds} находится за пределами видео").into());
        }
        if !(0.0..self.duration_seconds).contains(&seconds) {
            return Err(format!("Время {seconds} находится за пределами видео").into());
        }
        let target = (seconds * 1e6) as i64;
        let tolerance = self.frame_interval_micros();
        match self.frame_nearest(target, tolerance)? {
            Advance::Frame { .. } | Advance::Gap { .. } => Ok(()),
            // Если декодер уже стоит на последнем кадре потока, а цель лежит в [0, duration),
            // это ближайший доступный кадр — повторный seek у края не должен давать ошибку.
            Advance::EndOfStream if self.current_pts_micros.is_some() => Ok(()),
            Advance::EndOfStream => Err(format!("В момент {seconds} с кадров нет").into()),
        }
    }

    pub fn seek_to_frame(&mut self, frame: u64) -> Result<(), VideoError> {
        if self.frame_rate <= 0.0 {
            return Err(VideoError::Other(
                "Неизвестна частота кадров, индекс кадра неприменим".into(),
            ));
        }
        if self.total_frames > 0 && frame >= self.total_frames {
            return Err(format!(
                "Кадр {frame} вне диапазона видео (всего {} кадров)",
                self.total_frames
            )
            .into());
        }
        if self.duration_seconds > 0.0
            && (frame as f64 / self.frame_rate as f64) >= self.duration_seconds
        {
            return Err(format!("Кадр {frame} вне диапазона видео по времени").into());
        }
        let target = (frame as f64 / self.frame_rate as f64 * 1e6) as i64;
        let tolerance = self.frame_interval_micros();
        match self.frame_nearest(target, tolerance)? {
            Advance::Frame { .. } | Advance::Gap { .. } => Ok(()),
            Advance::EndOfStream if self.current_pts_micros.is_some() => Ok(()),
            Advance::EndOfStream => Err(VideoError::EndOfStream),
        }
    }

    pub fn update_frame(&mut self) -> Result<(), VideoError> {
        // Запасной кадр — это и есть следующий по порядку: декодер уже ушёл за
        // него, и чтение мимо перескочило бы кадр (N14).
        let (rgb_frame, pts) = match self.lookahead.take() {
            Some((pts, frame)) => (frame, Some(pts)),
            None => match self.decode_next_frame()? {
                Some(next) => next,
                None => return Err(VideoError::EndOfStream),
            },
        };
        let image = rgb_frame_to_dynamic_image(&rgb_frame)?;
        self.set_current(image, pts);
        Ok(())
    }

    /// Единственная точка изменения состояния текущего кадра: держит картинку,
    /// PTS, время и счётчик согласованными (в том числе при PTS = None).
    fn set_current(&mut self, image: DynamicImage, pts_micros: Option<i64>) {
        self.color_image = image;
        self.current_pts_micros = pts_micros;
        self.decoded_frames += 1;
        self.current_frame = self.decoded_frames;
        if let Some(pts) = pts_micros {
            self.current_time_in_seconds = pts as f64 / 1e6;
        }
    }

    fn classify(&self, pts: i64, target: i64, tolerance: i64) -> Advance {
        if (pts - target).abs() > tolerance {
            Advance::Gap {
                got_micros: pts,
                target_micros: target,
            }
        } else {
            Advance::Frame {
                pts_micros: Some(pts),
            }
        }
    }

    /// Отдать кадр, **ближайший** к `target` по PTS (может быть и до цели).
    ///
    /// «Ближайший», а не «первый не раньше»: на VFR шаг по номинальной частоте
    /// не попадает в границы кадров, и выбор «первого после» систематически
    /// съезжает вперёд (~1 лишний кадр за шаг на exp_4).
    ///
    /// Декодированный кадр, который сейчас не понадобился, сохраняется в
    /// `lookahead` и отдаётся следующим вызовом — без повторного декодирования.
    pub fn frame_nearest(
        &mut self,
        target_micros: i64,
        tolerance_micros: i64,
    ) -> Result<Advance, VideoError> {
        // Кадр, который уже стоит на месте, не трогаем — но только если он
        // заведомо БЛИЖАЙШИЙ: проверяем половину собственного интервала камеры,
        // а не переданный радиус поиска. Иначе при допуске шире половины шага
        // (нужно для поиска пары) тот же кадр отдавался бы на каждую цель.
        if self.lookahead.is_none() {
            if let Some(cur) = self.current_pts_micros {
                if (target_micros - cur).abs() <= self.frame_interval_micros() / 2 {
                    return Ok(Advance::Frame {
                        pts_micros: Some(cur),
                    });
                }
            }
        }

        let need_seek = match self.current_pts_micros {
            None => true,
            Some(cur) => target_micros < cur || target_micros - cur > SEEK_FORWARD_THRESHOLD_MICROS,
        };
        if need_seek {
            self.seek(target_micros)?;
        }

        // Кандидат «снизу» (последний до цели) и «сверху» (первый после).
        // `None` вместо кадра означает «текущий кадр»: он тоже участвует в
        // выборе, иначе при дырке во времени отдавался бы более далёкий
        // следующий кадр, а скос пары завышался бы на пол-интервала.
        //
        // Запасной кадр текущего не отменяет (N13): если он позже цели, «снизу»
        // остаётся текущий, и выбор между ними делается по расстоянию.
        let lookahead_pts = self.lookahead.as_ref().map(|(pts, _)| *pts);
        let (known_below, lookahead_above) =
            place_known(self.current_pts_micros, lookahead_pts, target_micros);
        let mut below: Option<(i64, Option<VideoFrame>)> = match known_below {
            Some(Known::Current) => self.current_pts_micros.map(|cur| (cur, None)),
            Some(Known::Lookahead) => self.lookahead.take().map(|(pts, frame)| (pts, Some(frame))),
            None => None,
        };
        let mut above: Option<(i64, Option<VideoFrame>)> = if lookahead_above {
            self.lookahead.take().map(|(pts, frame)| (pts, Some(frame)))
        } else {
            None
        };

        let mut reached_end = false;
        while above.is_none() {
            match self.decode_next_frame()? {
                Some((frame, Some(pts))) => {
                    if pts < target_micros {
                        below = Some((pts, Some(frame)));
                    } else {
                        above = Some((pts, Some(frame)));
                    }
                }
                // PTS неизвестен (битый поток) — отдаём кадр как есть.
                Some((frame, None)) => {
                    let image = rgb_frame_to_dynamic_image(&frame)?;
                    self.set_current(image, None);
                    return Ok(Advance::Frame { pts_micros: None });
                }
                None => {
                    reached_end = true;
                    break;
                }
            }
        }

        let choose_above = match (&below, &above) {
            (Some((pb, _)), Some((pa, _))) => target_micros - pb > pa - target_micros,
            (Some(_), None) => false,
            (None, Some(_)) => true,
            (None, None) => return Ok(Advance::EndOfStream),
        };

        let (pts, frame) = if choose_above {
            let (pa, frame) = above.take().expect("проверено выше");
            (pa, frame.expect("сверху всегда реальный кадр"))
        } else {
            let (pb, frame) = below.take().expect("проверено выше");
            if let Some((pa, above_frame)) = above.take() {
                // Декодирован, но не нужен сейчас — не декодируем его снова.
                if let Some(f) = above_frame {
                    self.lookahead = Some((pa, f));
                }
            }
            match frame {
                Some(f) => (pb, f),
                // Текущий кадр уже стоит на месте: картинку не трогаем. Но если
                // декодер исчерпан, это значит «дальше кадров нет», а не
                // «кадр найден»: иначе конец потока терялся бы совсем.
                None if reached_end => return Ok(Advance::EndOfStream),
                None => return Ok(self.classify(pb, target_micros, tolerance_micros)),
            }
        };

        let image = rgb_frame_to_dynamic_image(&frame)?;
        self.set_current(image, Some(pts));
        Ok(self.classify(pts, target_micros, tolerance_micros))
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    pub fn length_in_seconds(&self) -> f64 {
        self.duration_seconds
    }

    /// Максимальная позиция слайдера: строго меньше `duration_seconds`, чтобы
    /// правый край попадал в полуинтервал `[0, duration)` (7.7).
    pub fn max_seek_time_seconds(&self) -> f64 {
        if self.duration_seconds <= 0.0 {
            return 0.0;
        }
        let dt = if self.frame_rate > 0.0 {
            1.0 / self.frame_rate as f64
        } else {
            0.001
        };
        (self.duration_seconds - dt).max(0.0)
    }

    pub fn current_frame(&self) -> u64 {
        self.current_frame
    }

    pub fn dynamic_image(&self) -> &DynamicImage {
        &self.color_image
    }

    pub fn total_frames(&self) -> u64 {
        self.total_frames
    }

    /// Фактический PTS текущего кадра в микросекундах от начала потока.
    pub fn current_pts_micros(&self) -> Option<i64> {
        self.current_pts_micros
    }

    /// Номинальная частота кадров (при VFR — только номинал).
    pub fn nominal_fps(&self) -> f32 {
        self.frame_rate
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
        self.lookahead = None;
        result?;
        Ok(())
    }

    /// Декодировать следующий кадр и переконвертировать его в RGB24.
    /// `None` — поток закончился (не ошибка).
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
                // Декодер опустошён и достигнут конец потока — штатный конец.
                Err(ffmpeg::Error::Eof) => return Ok(None),
                Err(e) => return Err(VideoError::Decode(e)),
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

    /// Перевод тиков потока в микросекунды с учётом ненулевого `start_time`.
    fn ticks_to_micros(&self, ticks: i64) -> i64 {
        rescale_to_micros(ticks, self.time_base_num, self.time_base_den)
            .saturating_sub(self.start_time_micros)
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
fn rgb_frame_to_dynamic_image(frame: &VideoFrame) -> Result<DynamicImage, VideoError> {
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

#[cfg(test)]
mod tests {
    use super::{Known, place_known, resolve_duration_and_frames};

    /// N7: валидный duration потока приоритетнее контейнера, `nb_frames`
    /// остаётся источником числа кадров.
    #[test]
    fn resolve_duration_prefers_stream_duration_and_frames() {
        let (duration, frames) = resolve_duration_and_frames(300, 1.0 / 30.0, 5_000_000, 240, 30.0);
        assert!((duration - 10.0).abs() < 1e-9);
        assert_eq!(frames, 240);
    }

    /// N7: `AV_NOPTS_VALUE` в duration потока и контейнера — не длительность.
    #[test]
    fn resolve_duration_ignores_av_nopts_value() {
        let (duration, frames) =
            resolve_duration_and_frames(i64::MIN, 1.0 / 30.0, i64::MIN, 0, 30.0);
        assert_eq!(duration, 0.0);
        assert_eq!(frames, 0);
    }

    /// N7: пустой `nb_frames` — число кадров оценивается по длительности и fps.
    #[test]
    fn resolve_frames_falls_back_to_duration_and_fps() {
        let (duration, frames) = resolve_duration_and_frames(0, 1.0 / 30.0, 1_000_000, 0, 29.97);
        assert!((duration - 1.0).abs() < 1e-9);
        assert_eq!(frames, 30);
    }

    /// N7: без duration потока и контейнера длительность берётся из `nb_frames`.
    #[test]
    fn resolve_duration_falls_back_to_stream_frames() {
        let (duration, frames) = resolve_duration_and_frames(0, 1.0 / 30.0, 0, 90, 30.0);
        assert!((duration - 3.0).abs() < 1e-9);
        assert_eq!(frames, 90);
    }

    /// N13: запасной кадр позже цели не должен вытеснять текущий из выбора.
    #[test]
    fn current_frame_stays_a_candidate_next_to_a_later_lookahead() {
        // Текущий 100, запасной 133, цель 113 — ближайший по-прежнему текущий.
        assert_eq!(place_known(Some(100), Some(133), 113), (Some(Known::Current), true));
        // Цель ровно на текущем кадре: он «снизу» с нулевым расстоянием.
        assert_eq!(place_known(Some(100), Some(133), 100), (Some(Known::Current), true));
    }

    #[test]
    fn lookahead_before_the_target_replaces_the_current_frame() {
        // Запасной ближе к цели, чем текущий, и тоже до неё.
        assert_eq!(place_known(Some(100), Some(133), 150), (Some(Known::Lookahead), false));
    }

    #[test]
    fn without_lookahead_only_the_current_frame_is_known() {
        assert_eq!(place_known(Some(100), None, 150), (Some(Known::Current), false));
        // После сика текущего кадра нет, а кадр позже цели кандидатом «снизу» не бывает.
        assert_eq!(place_known(None, None, 150), (None, false));
        assert_eq!(place_known(Some(200), None, 150), (None, false));
    }
}
