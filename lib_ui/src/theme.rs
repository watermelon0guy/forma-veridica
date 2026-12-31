//! Инженерная дизайн-система Forma Veridica («Тёплый вольфрам»):
//! цветовые токены Dark / Light, настраиваемые акцентные цвета,
//! типографика IBM Plex Sans + IBM Plex Mono и прецизионные UI-контролы.

use std::ops::RangeInclusive;
use std::sync::Arc;

use eframe::egui::{
    self, Align, Color32, Context, CornerRadius, DragValue, FontData, FontDefinitions, FontFamily,
    FontId, Frame, Id, Layout, Margin, Response, RichText, Sense, Stroke, StrokeKind, Style,
    TextStyle, Ui, Vec2, Visuals, pos2, vec2,
};
use lib_cv::calibration::QualityStatus;
use serde::{Deserialize, Serialize};

/// Семейство полужирного пропорционального шрифта (IBM Plex Sans SemiBold).
pub const FONT_SEMIBOLD: &str = "semibold";
/// Семейство полужирного моноширинного шрифта (IBM Plex Mono SemiBold).
pub const FONT_MONO_SEMIBOLD: &str = "mono_semibold";

const PLEX_SANS_REGULAR: &[u8] = include_bytes!("../assets/fonts/IBMPlexSans-Regular.ttf");
const PLEX_SANS_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/IBMPlexSans-SemiBold.ttf");
const PLEX_MONO_REGULAR: &[u8] = include_bytes!("../assets/fonts/IBMPlexMono-Regular.ttf");
const PLEX_MONO_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/IBMPlexMono-SemiBold.ttf");

/// Переключаемый режим темы оформления.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
}

impl ThemeMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::Dark => Self::Light,
            Self::Light => Self::Dark,
        }
    }

    pub fn palette(self) -> Palette {
        self.palette_with_accent(AccentPreset::default())
    }

    pub fn palette_with_accent(self, accent: AccentPreset) -> Palette {
        Palette::for_theme(self, accent)
    }
}

/// Настраиваемые инженерные акцентные цвета (откалиброваны под Dark и Light).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccentPreset {
    /// Приглушённая инструментальная латунь (акцент по умолчанию).
    #[default]
    Brass,
    /// Спокойная прусская сталь.
    Steel,
    /// Глубокий бензиново-бирюзовый (petrol).
    Petrol,
    /// Приглушённый хромовый зелёный (шалфей).
    Sage,
    /// Окисленная медь.
    Copper,
}

impl AccentPreset {
    pub const ALL: [Self; 5] = [
        Self::Brass,
        Self::Steel,
        Self::Petrol,
        Self::Sage,
        Self::Copper,
    ];

    pub fn label_ru(self) -> &'static str {
        match self {
            Self::Brass => "Латунь",
            Self::Steel => "Сталь",
            Self::Petrol => "Петрол",
            Self::Sage => "Шалфей",
            Self::Copper => "Медь",
        }
    }

    /// Основной цвет образца для кнопки-переключателя в шапке.
    pub fn swatch_color(self, mode: ThemeMode) -> Color32 {
        self.tokens(mode).0
    }

    /// Возвращает `(accent, accent_fill, accent_hover, accent_soft, accent_on)`.
    fn tokens(self, mode: ThemeMode) -> (Color32, Color32, Color32, Color32, Color32) {
        match (self, mode) {
            (Self::Brass, ThemeMode::Dark) => (
                Color32::from_rgb(207, 145, 58),
                Color32::from_rgb(166, 111, 34),
                Color32::from_rgb(186, 125, 40),
                Color32::from_rgba_unmultiplied(207, 145, 58, 36),
                Color32::from_rgb(252, 250, 246),
            ),
            (Self::Brass, ThemeMode::Light) => (
                Color32::from_rgb(156, 100, 22),
                Color32::from_rgb(156, 100, 22),
                Color32::from_rgb(133, 84, 16),
                Color32::from_rgba_unmultiplied(156, 100, 22, 26),
                Color32::WHITE,
            ),
            (Self::Steel, ThemeMode::Dark) => (
                Color32::from_rgb(99, 150, 201),
                Color32::from_rgb(55, 101, 150),
                Color32::from_rgb(68, 117, 168),
                Color32::from_rgba_unmultiplied(99, 150, 201, 36),
                Color32::from_rgb(246, 249, 252),
            ),
            (Self::Steel, ThemeMode::Light) => (
                Color32::from_rgb(44, 92, 143),
                Color32::from_rgb(44, 92, 143),
                Color32::from_rgb(34, 75, 120),
                Color32::from_rgba_unmultiplied(44, 92, 143, 26),
                Color32::WHITE,
            ),
            (Self::Petrol, ThemeMode::Dark) => (
                Color32::from_rgb(69, 156, 174),
                Color32::from_rgb(38, 111, 126),
                Color32::from_rgb(46, 128, 145),
                Color32::from_rgba_unmultiplied(69, 156, 174, 36),
                Color32::from_rgb(244, 250, 251),
            ),
            (Self::Petrol, ThemeMode::Light) => (
                Color32::from_rgb(29, 100, 115),
                Color32::from_rgb(29, 100, 115),
                Color32::from_rgb(21, 82, 95),
                Color32::from_rgba_unmultiplied(29, 100, 115, 26),
                Color32::WHITE,
            ),
            (Self::Sage, ThemeMode::Dark) => (
                Color32::from_rgb(105, 168, 126),
                Color32::from_rgb(56, 117, 78),
                Color32::from_rgb(67, 135, 92),
                Color32::from_rgba_unmultiplied(105, 168, 126, 36),
                Color32::from_rgb(245, 250, 246),
            ),
            (Self::Sage, ThemeMode::Light) => (
                Color32::from_rgb(43, 107, 70),
                Color32::from_rgb(43, 107, 70),
                Color32::from_rgb(33, 87, 56),
                Color32::from_rgba_unmultiplied(43, 107, 70, 26),
                Color32::WHITE,
            ),
            (Self::Copper, ThemeMode::Dark) => (
                Color32::from_rgb(207, 114, 94),
                Color32::from_rgb(161, 74, 56),
                Color32::from_rgb(181, 86, 66),
                Color32::from_rgba_unmultiplied(207, 114, 94, 36),
                Color32::from_rgb(252, 247, 245),
            ),
            (Self::Copper, ThemeMode::Light) => (
                Color32::from_rgb(164, 62, 44),
                Color32::from_rgb(164, 62, 44),
                Color32::from_rgb(140, 50, 34),
                Color32::from_rgba_unmultiplied(164, 62, 44, 26),
                Color32::WHITE,
            ),
        }
    }
}

/// Семантическая палитра цветов для одной темы и выбранного акцента.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub mode: ThemeMode,
    pub accent_preset: AccentPreset,
    /// Самый глубокий фон под 3D-сценой и видео-холстом.
    pub bg_canvas: Color32,
    /// Фон панелей навигации, инспектора и центральной подложки.
    pub bg_panel: Color32,
    /// Фон карточек, групп настроек и активных сегментов.
    pub bg_card: Color32,
    /// Фон полей ввода и вторичных кнопок.
    pub bg_input: Color32,
    /// Утопленный фон треков (сегментированные переключатели, канавки слайдеров).
    pub bg_track: Color32,
    /// Состояние hover для кнопок и строк.
    pub bg_hover: Color32,
    /// Состояние нажатия / активного элемента.
    pub bg_active: Color32,
    /// Тонкая 1px структурная граница и разделители.
    pub border_subtle: Color32,
    /// Выраженная граница инпутов и выделенных блоков.
    pub border_strong: Color32,
    /// Основной читаемый текст.
    pub text_primary: Color32,
    /// Вторичный текст подписей.
    pub text_secondary: Color32,
    /// Приглушённый текст подсказок и метаданных.
    pub text_muted: Color32,
    /// Основной инструментальный акцент (линии, индикаторы, текст).
    pub accent: Color32,
    /// Заливка главной кнопки действия (гарантированный контраст с `accent_on`).
    pub accent_fill: Color32,
    pub accent_hover: Color32,
    pub accent_soft: Color32,
    pub accent_on: Color32,
    /// Семантические статусы.
    pub ok: Color32,
    pub ok_soft: Color32,
    pub warn: Color32,
    pub warn_soft: Color32,
    pub err: Color32,
    pub err_soft: Color32,
    /// Сетка координат 3D-сцены.
    pub grid_minor: Color32,
    pub grid_major: Color32,
}

impl Palette {
    /// Строит палитру для заданного режима (Dark / Light) и акцентного пресета.
    pub fn for_theme(mode: ThemeMode, accent_preset: AccentPreset) -> Self {
        let (accent, accent_fill, accent_hover, accent_soft, accent_on) =
            accent_preset.tokens(mode);
        match mode {
            ThemeMode::Dark => Self {
                mode,
                accent_preset,
                // Тёплый вольфрам: глубокий угольный нейтрал без синевы.
                bg_canvas: Color32::from_rgb(18, 17, 16),
                bg_panel: Color32::from_rgb(28, 27, 25),
                bg_card: Color32::from_rgb(36, 35, 32),
                bg_input: Color32::from_rgb(46, 44, 40),
                bg_track: Color32::from_rgb(21, 20, 18),
                bg_hover: Color32::from_rgb(54, 51, 46),
                bg_active: Color32::from_rgb(64, 60, 54),
                border_subtle: Color32::from_rgb(50, 48, 43),
                border_strong: Color32::from_rgb(72, 68, 61),
                text_primary: Color32::from_rgb(234, 230, 223),
                text_secondary: Color32::from_rgb(166, 159, 149),
                text_muted: Color32::from_rgb(124, 117, 108),
                accent,
                accent_fill,
                accent_hover,
                accent_soft,
                accent_on,
                ok: Color32::from_rgb(108, 163, 104),
                ok_soft: Color32::from_rgba_unmultiplied(108, 163, 104, 30),
                warn: Color32::from_rgb(212, 156, 70),
                warn_soft: Color32::from_rgba_unmultiplied(212, 156, 70, 32),
                err: Color32::from_rgb(207, 98, 85),
                err_soft: Color32::from_rgba_unmultiplied(207, 98, 85, 32),
                grid_minor: Color32::from_rgb(34, 32, 29),
                grid_major: Color32::from_rgb(56, 52, 46),
            },
            ThemeMode::Light => Self {
                mode,
                accent_preset,
                // Каменный чертёж: тёплый матовый серый без кремовости и синевы.
                bg_canvas: Color32::from_rgb(228, 226, 220),
                bg_panel: Color32::from_rgb(239, 237, 232),
                bg_card: Color32::from_rgb(250, 249, 246),
                bg_input: Color32::from_rgb(255, 255, 255),
                bg_track: Color32::from_rgb(225, 222, 215),
                bg_hover: Color32::from_rgb(232, 229, 222),
                bg_active: Color32::from_rgb(218, 214, 206),
                border_subtle: Color32::from_rgb(210, 206, 197),
                border_strong: Color32::from_rgb(180, 174, 163),
                text_primary: Color32::from_rgb(31, 29, 26),
                text_secondary: Color32::from_rgb(93, 88, 80),
                text_muted: Color32::from_rgb(125, 119, 109),
                accent,
                accent_fill,
                accent_hover,
                accent_soft,
                accent_on,
                ok: Color32::from_rgb(47, 118, 68),
                ok_soft: Color32::from_rgba_unmultiplied(47, 118, 68, 24),
                warn: Color32::from_rgb(148, 98, 20),
                warn_soft: Color32::from_rgba_unmultiplied(148, 98, 20, 26),
                err: Color32::from_rgb(179, 64, 52),
                err_soft: Color32::from_rgba_unmultiplied(179, 64, 52, 24),
                grid_minor: Color32::from_rgb(209, 206, 198),
                grid_major: Color32::from_rgb(178, 173, 163),
            },
        }
    }

    /// Тёмная тема («Тёплый вольфрам») с акцентом по умолчанию.
    pub fn dark() -> Self {
        Self::for_theme(ThemeMode::Dark, AccentPreset::default())
    }

    /// Светлая тема («Каменный чертёж») с акцентом по умолчанию.
    pub fn light() -> Self {
        Self::for_theme(ThemeMode::Light, AccentPreset::default())
    }

    /// Цвет камеры по её индексу `0..N` (приглушённая различимая инженерная палитра).
    pub fn camera_color(&self, index: usize) -> Color32 {
        const DARK_CAMS: [Color32; 8] = [
            Color32::from_rgb(207, 145, 58),  // латунь
            Color32::from_rgb(107, 153, 184), // сталь
            Color32::from_rgb(108, 163, 104), // шалфей
            Color32::from_rgb(196, 116, 104), // терракота/медь
            Color32::from_rgb(154, 134, 189), // слива
            Color32::from_rgb(92, 168, 162),  // бирюза-петрол
            Color32::from_rgb(186, 168, 92),  // охра
            Color32::from_rgb(194, 126, 154), // розовый кварц
        ];
        const LIGHT_CAMS: [Color32; 8] = [
            Color32::from_rgb(156, 100, 22),
            Color32::from_rgb(46, 103, 133),
            Color32::from_rgb(54, 120, 68),
            Color32::from_rgb(164, 62, 44),
            Color32::from_rgb(106, 78, 153),
            Color32::from_rgb(29, 108, 115),
            Color32::from_rgb(138, 114, 24),
            Color32::from_rgb(152, 64, 100),
        ];
        match self.mode {
            ThemeMode::Dark => DARK_CAMS[index % DARK_CAMS.len()],
            ThemeMode::Light => LIGHT_CAMS[index % LIGHT_CAMS.len()],
        }
    }

    pub fn quality_colors(&self, status: QualityStatus) -> (Color32, Color32) {
        match status {
            QualityStatus::Ok => (self.ok, self.ok_soft),
            QualityStatus::Warn => (self.warn, self.warn_soft),
            QualityStatus::Fail => (self.err, self.err_soft),
        }
    }
}

/// Вшивает IBM Plex Sans + IBM Plex Mono в контекст egui один раз при старте.
pub fn install_fonts(ctx: &Context) {
    let mut fonts = FontDefinitions::default();

    fonts.font_data.insert(
        "ibm_plex_sans".to_owned(),
        Arc::new(FontData::from_static(PLEX_SANS_REGULAR)),
    );
    fonts.font_data.insert(
        "ibm_plex_sans_semibold".to_owned(),
        Arc::new(FontData::from_static(PLEX_SANS_SEMIBOLD)),
    );
    fonts.font_data.insert(
        "ibm_plex_mono".to_owned(),
        Arc::new(FontData::from_static(PLEX_MONO_REGULAR)),
    );
    fonts.font_data.insert(
        "ibm_plex_mono_semibold".to_owned(),
        Arc::new(FontData::from_static(PLEX_MONO_SEMIBOLD)),
    );

    if let Some(family) = fonts.families.get_mut(&FontFamily::Proportional) {
        family.insert(0, "ibm_plex_sans".to_owned());
    }
    if let Some(family) = fonts.families.get_mut(&FontFamily::Monospace) {
        family.insert(0, "ibm_plex_mono".to_owned());
    }

    let mut semibold_chain = vec!["ibm_plex_sans_semibold".to_owned(), "ibm_plex_sans".to_owned()];
    if let Some(default_prop) = fonts.families.get(&FontFamily::Proportional) {
        for name in default_prop {
            if name != "ibm_plex_sans" {
                semibold_chain.push(name.clone());
            }
        }
    }
    fonts
        .families
        .insert(FontFamily::Name(FONT_SEMIBOLD.into()), semibold_chain);

    let mut mono_sb_chain = vec!["ibm_plex_mono_semibold".to_owned(), "ibm_plex_mono".to_owned()];
    if let Some(default_mono) = fonts.families.get(&FontFamily::Monospace) {
        for name in default_mono {
            if name != "ibm_plex_mono" {
                mono_sb_chain.push(name.clone());
            }
        }
    }
    fonts
        .families
        .insert(FontFamily::Name(FONT_MONO_SEMIBOLD.into()), mono_sb_chain);

    ctx.set_fonts(fonts);
}

/// Применяет визуальную тему, акцентный цвет и типографическую шкалу к контексту egui.
pub fn apply_theme(ctx: &Context, mode: ThemeMode, accent: AccentPreset) {
    let p = Palette::for_theme(mode, accent);
    let mut visuals = match mode {
        ThemeMode::Dark => Visuals::dark(),
        ThemeMode::Light => Visuals::light(),
    };

    visuals.override_text_color = Some(p.text_primary);
    visuals.panel_fill = p.bg_panel;
    visuals.window_fill = p.bg_card;
    visuals.faint_bg_color = p.bg_card;
    visuals.extreme_bg_color = p.bg_track;
    visuals.window_stroke = Stroke::new(1.0, p.border_strong);
    visuals.window_corner_radius = CornerRadius::ZERO;
    visuals.menu_corner_radius = CornerRadius::ZERO;
    visuals.selection.bg_fill = p.accent_soft;
    visuals.selection.stroke = Stroke::new(1.0, p.accent);
    visuals.slider_trailing_fill = true;
    visuals.hyperlink_color = p.accent;
    visuals.warn_fg_color = p.warn;
    visuals.error_fg_color = p.err;

    let radius_ctrl = CornerRadius::ZERO;
    visuals.widgets.noninteractive.bg_fill = p.bg_panel;
    visuals.widgets.noninteractive.weak_bg_fill = p.bg_card;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.border_subtle);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.noninteractive.corner_radius = radius_ctrl;

    visuals.widgets.inactive.bg_fill = p.bg_input;
    visuals.widgets.inactive.weak_bg_fill = p.bg_input;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border_subtle);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.inactive.corner_radius = radius_ctrl;

    visuals.widgets.hovered.bg_fill = p.bg_hover;
    visuals.widgets.hovered.weak_bg_fill = p.bg_hover;
    // Акцентная рамка делает hover заметным и у стандартных виджетов egui.
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.hovered.corner_radius = radius_ctrl;
    visuals.widgets.hovered.expansion = 0.0;

    visuals.widgets.active.bg_fill = p.bg_active;
    visuals.widgets.active.weak_bg_fill = p.bg_active;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.active.corner_radius = radius_ctrl;
    visuals.widgets.active.expansion = 0.0;

    visuals.widgets.open.bg_fill = p.bg_hover;
    visuals.widgets.open.weak_bg_fill = p.bg_hover;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.open.corner_radius = radius_ctrl;

    let mut style = Style {
        visuals,
        ..Style::default()
    };
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(9.0, 4.0);
    style.spacing.window_margin = Margin::same(12);
    style.spacing.menu_margin = Margin::same(6);
    style.spacing.indent = 12.0;
    style.spacing.interact_size = Vec2::new(32.0, 24.0);
    style.spacing.slider_rail_height = 3.0;
    style.spacing.scroll.bar_width = 6.0;

    let sb_family = FontFamily::Name(FONT_SEMIBOLD.into());
    style
        .text_styles
        .insert(TextStyle::Heading, FontId::new(17.0, sb_family));
    style
        .text_styles
        .insert(TextStyle::Body, FontId::new(13.0, FontFamily::Proportional));
    style
        .text_styles
        .insert(TextStyle::Button, FontId::new(12.5, FontFamily::Proportional));
    style
        .text_styles
        .insert(TextStyle::Small, FontId::new(11.5, FontFamily::Proportional));
    style
        .text_styles
        .insert(TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace));

    let egui_theme = match mode {
        ThemeMode::Dark => egui::Theme::Dark,
        ThemeMode::Light => egui::Theme::Light,
    };
    ctx.set_theme(egui_theme);
    ctx.set_style_of(egui_theme, style);
}

// --- Типографические хелперы ---

pub fn font_semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FONT_SEMIBOLD.into()))
}

pub fn font_mono(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

pub fn font_mono_semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FONT_MONO_SEMIBOLD.into()))
}

pub fn heading(text: impl Into<String>, p: &Palette) -> RichText {
    RichText::new(text)
        .font(font_semibold(17.0))
        .color(p.text_primary)
}

pub fn card_title(text: impl Into<String>, p: &Palette) -> RichText {
    RichText::new(text)
        .font(font_semibold(13.0))
        .color(p.text_primary)
}

pub fn muted(text: impl Into<String>, p: &Palette) -> RichText {
    RichText::new(text).size(12.0).color(p.text_secondary)
}

pub fn caption(text: impl Into<String>, p: &Palette) -> RichText {
    RichText::new(text).size(11.0).color(p.text_muted)
}

pub fn mono(text: impl Into<String>, p: &Palette) -> RichText {
    RichText::new(text)
        .font(font_mono(12.0))
        .color(p.text_primary)
}

pub fn mono_muted(text: impl Into<String>, p: &Palette) -> RichText {
    RichText::new(text)
        .font(font_mono(11.5))
        .color(p.text_secondary)
}

// --- Инженерные графические примитивы (пунктир, точечная сетка, угловые риски) ---

/// Горизонтальная пунктирная линия на `Painter`.
pub fn draw_dashed_hline(
    painter: &egui::Painter,
    x0: f32,
    x1: f32,
    y: f32,
    stroke: Stroke,
    dash: f32,
    gap: f32,
) {
    let step = (dash + gap).max(1.0);
    let mut x = x0;
    while x < x1 {
        let seg_end = (x + dash).min(x1);
        painter.line_segment([pos2(x, y), pos2(seg_end, y)], stroke);
        x += step;
    }
}

/// Вертикальная пунктирная линия на `Painter`.
pub fn draw_dashed_vline(
    painter: &egui::Painter,
    x: f32,
    y0: f32,
    y1: f32,
    stroke: Stroke,
    dash: f32,
    gap: f32,
) {
    let step = (dash + gap).max(1.0);
    let mut y = y0;
    while y < y1 {
        let seg_end = (y + dash).min(y1);
        painter.line_segment([pos2(x, y), pos2(x, seg_end)], stroke);
        y += step;
    }
}

/// Точечная инженерная сетка внутри прямоугольника `rect` (как графики на vals.ai).
pub fn draw_dot_grid(
    painter: &egui::Painter,
    rect: egui::Rect,
    step: f32,
    dot_size: f32,
    color: Color32,
) {
    let step = step.max(6.0);
    let half = dot_size * 0.5;
    let mut y = rect.top() + step * 0.5;
    while y < rect.bottom() - 2.0 {
        let mut x = rect.left() + step * 0.5;
        while x < rect.right() - 2.0 {
            let r = egui::Rect::from_min_max(pos2(x - half, y - half), pos2(x + half, y + half));
            painter.rect_filled(r, CornerRadius::ZERO, color);
            x += step;
        }
        y += step;
    }
}

/// Тонкие угловые прицельные риски (L-уголки) по четырём углам прямоугольника.
pub fn draw_corner_ticks(painter: &egui::Painter, rect: egui::Rect, len: f32, color: Color32) {
    let s = Stroke::new(1.0, color);
    let l = rect.left() + 1.0;
    let r = rect.right() - 1.0;
    let t = rect.top() + 1.0;
    let b = rect.bottom() - 1.0;
    // Верх-лево.
    painter.line_segment([pos2(l, t), pos2(l + len, t)], s);
    painter.line_segment([pos2(l, t), pos2(l, t + len)], s);
    // Верх-право.
    painter.line_segment([pos2(r - len, t), pos2(r, t)], s);
    painter.line_segment([pos2(r, t), pos2(r, t + len)], s);
    // Низ-лево.
    painter.line_segment([pos2(l, b), pos2(l + len, b)], s);
    painter.line_segment([pos2(l, b - len), pos2(l, b)], s);
    // Низ-право.
    painter.line_segment([pos2(r - len, b), pos2(r, b)], s);
    painter.line_segment([pos2(r, b - len), pos2(r, b)], s);
}

/// Горизонтальный пунктирный разделитель на всю доступную ширину.
pub fn dashed_separator(ui: &mut Ui, p: &Palette) {
    let w = ui.available_width().max(24.0);
    let (rect, _) = ui.allocate_exact_size(vec2(w, 8.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        draw_dashed_hline(
            ui.painter(),
            rect.left(),
            rect.right(),
            rect.center().y,
            Stroke::new(1.0, p.border_subtle),
            3.0,
            3.0,
        );
    }
}

// --- Строгие переиспользуемые контейнеры и контролы ---

/// Чистый инженерный блок с 1px рамкой и острыми углами (0px).
pub fn card<R>(ui: &mut Ui, p: &Palette, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    Frame::new()
        .fill(p.bg_card)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::same(11))
        .show(ui, add_contents)
        .inner
}

/// Компактный блок (8px отступ) для плотных списков, паспорта и слотов камер.
pub fn card_compact<R>(ui: &mut Ui, p: &Palette, add_contents: impl FnOnce(&mut Ui) -> R) -> R {
    Frame::new()
        .fill(p.bg_card)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::same(8))
        .show(ui, add_contents)
        .inner
}

/// Баннер с левой 3px цветной полоской (для прогресса, ошибок и предупреждений).
pub fn accent_banner<R>(
    ui: &mut Ui,
    p: &Palette,
    bar_color: Color32,
    fill: Color32,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> R {
    let inner_resp = Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin {
            left: 13,
            right: 11,
            top: 8,
            bottom: 8,
        })
        .show(ui, add_contents);
    let r = inner_resp.response.rect;
    let bar = egui::Rect::from_min_max(r.left_top(), pos2(r.left() + 3.0, r.bottom()));
    ui.painter().rect_filled(bar, CornerRadius::ZERO, bar_color);
    inner_resp.inner
}

/// Вертикальная 3x11px цветная риска камеры (вместо круглых точек).
pub fn camera_bar(ui: &mut Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(vec2(3.0, 11.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter()
            .rect_filled(rect, CornerRadius::ZERO, color);
    }
}

/// Цвета одного состояния кнопки.
#[derive(Clone, Copy)]
struct ButtonStateColors {
    fill: Color32,
    border: Color32,
    fg: Color32,
}

/// Набор цветов состояний кнопки для `styled_button`.
#[derive(Clone, Copy)]
struct ButtonColors {
    idle: ButtonStateColors,
    hover: ButtonStateColors,
    active: ButtonStateColors,
    disabled: ButtonStateColors,
}

impl ButtonColors {
    fn primary(p: &Palette) -> Self {
        Self {
            idle: ButtonStateColors {
                fill: p.accent_fill,
                border: p.accent,
                fg: p.accent_on,
            },
            hover: ButtonStateColors {
                fill: p.accent_hover,
                border: p.accent_on,
                fg: p.accent_on,
            },
            active: ButtonStateColors {
                fill: match p.mode {
                    ThemeMode::Dark => p.accent_fill.gamma_multiply(0.82),
                    ThemeMode::Light => p.accent_hover.gamma_multiply(0.85),
                },
                border: p.accent_on,
                fg: p.accent_on,
            },
            disabled: ButtonStateColors {
                fill: p.bg_input,
                border: p.border_strong,
                fg: p.text_primary,
            },
        }
    }

    fn secondary(p: &Palette) -> Self {
        let idle = ButtonStateColors {
            fill: p.bg_input,
            border: p.border_strong,
            fg: p.text_primary,
        };
        Self {
            idle,
            hover: ButtonStateColors {
                fill: p.bg_hover,
                border: p.accent,
                fg: p.text_primary,
            },
            active: ButtonStateColors {
                fill: p.bg_active,
                border: p.accent,
                fg: p.text_primary,
            },
            disabled: idle,
        }
    }

    fn danger(p: &Palette) -> Self {
        let idle = ButtonStateColors {
            fill: p.err_soft,
            border: p.err,
            fg: p.err,
        };
        Self {
            idle,
            hover: ButtonStateColors {
                fill: match p.mode {
                    ThemeMode::Dark => p.err.gamma_multiply(0.70),
                    ThemeMode::Light => p.err,
                },
                border: p.err,
                fg: p.accent_on,
            },
            active: ButtonStateColors {
                fill: match p.mode {
                    ThemeMode::Dark => p.err.gamma_multiply(0.55),
                    ThemeMode::Light => p.err.gamma_multiply(0.82),
                },
                border: p.err,
                fg: p.accent_on,
            },
            disabled: idle,
        }
    }

    fn compact(p: &Palette, fill_idle: Color32) -> Self {
        let idle = ButtonStateColors {
            fill: fill_idle,
            border: p.border_subtle,
            fg: p.text_primary,
        };
        Self {
            idle,
            hover: ButtonStateColors {
                fill: p.bg_hover,
                border: p.accent,
                fg: p.text_primary,
            },
            active: ButtonStateColors {
                fill: p.bg_active,
                border: p.accent,
                fg: p.text_primary,
            },
            disabled: idle,
        }
    }
}

/// Единый рендер кнопки с прямым рисованием через `Painter` и `StrokeKind::Inside`.
/// Состояние определяется по `Response`, поэтому hover/active не подавляются
/// явными `.fill()` / `.stroke()`, как это происходит у `egui::Button`.
fn styled_button(
    ui: &mut Ui,
    label: &str,
    font: FontId,
    min_size: Vec2,
    pad_x: f32,
    enabled: bool,
    colors: ButtonColors,
) -> Response {
    if !enabled && ui.is_enabled() {
        // Явно отключённая кнопка: egui сам применит disabled_alpha и вернёт
        // Response с enabled() == false, сохранив on_disabled_hover_text.
        return ui
            .add_enabled_ui(false, |ui| {
                styled_button_body(ui, label, font, min_size, pad_x, false, colors)
            })
            .inner;
    }
    styled_button_body(ui, label, font, min_size, pad_x, enabled, colors)
}

fn styled_button_body(
    ui: &mut Ui,
    label: &str,
    font: FontId,
    min_size: Vec2,
    pad_x: f32,
    enabled: bool,
    colors: ButtonColors,
) -> Response {
    let interactive = enabled && ui.is_enabled();
    // Отключённая кнопка не должна перехватывать клики и показывать hover.
    let sense = if interactive {
        Sense::click()
    } else {
        Sense::hover()
    };
    // Цвет текста задаём при отрисовке: PLACEHOLDER в galley заменяется painter.galley.
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, Color32::PLACEHOLDER);
    let desired = vec2((galley.size().x + pad_x).max(min_size.x), min_size.y);
    let (rect, response) = ui.allocate_exact_size(desired, sense);
    if ui.is_rect_visible(rect) {
        let state = if !interactive {
            colors.disabled
        } else if response.is_pointer_button_down_on() {
            colors.active
        } else if response.hovered() {
            colors.hover
        } else {
            colors.idle
        };
        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::ZERO,
            state.fill,
            Stroke::new(1.0, state.border),
            StrokeKind::Inside,
        );
        let text_pos = pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        );
        painter.galley(text_pos, galley, state.fg);
    }
    let widget_enabled = ui.is_enabled();
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::Role::Button, widget_enabled, label)
    });
    if interactive {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    }
}

/// Основная акцентная кнопка (одна главная точка действия на экране).
pub fn primary_button(ui: &mut Ui, p: &Palette, label: &str, enabled: bool) -> Response {
    styled_button(
        ui,
        label,
        font_semibold(12.5),
        vec2(0.0, 28.0),
        20.0,
        enabled,
        ButtonColors::primary(p),
    )
}

/// Полноширинная главная кнопка запуска (для правого инспектора).
pub fn primary_button_full(ui: &mut Ui, p: &Palette, label: &str, enabled: bool) -> Response {
    let min_width = ui.available_width();
    styled_button(
        ui,
        label,
        font_semibold(13.0),
        vec2(min_width, 32.0),
        20.0,
        enabled,
        ButtonColors::primary(p),
    )
}

/// Спокойная вторичная кнопка.
pub fn secondary_button(ui: &mut Ui, p: &Palette, label: &str) -> Response {
    styled_button(
        ui,
        label,
        FontId::proportional(12.0),
        vec2(0.0, 26.0),
        18.0,
        true,
        ButtonColors::secondary(p),
    )
}

/// Кнопка опасного / отменяющего действия (отмена, очистка).
pub fn danger_button(ui: &mut Ui, p: &Palette, label: &str) -> Response {
    styled_button(
        ui,
        label,
        font_semibold(12.0),
        vec2(0.0, 26.0),
        18.0,
        true,
        ButtonColors::danger(p),
    )
}

/// Компактная кнопка с тем же чётким hover/active откликом, что у вторичных кнопок.
/// `min_size` задаёт минимальные габариты, `fill_idle` — фон в покое.
pub fn compact_button(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    font: FontId,
    min_size: Vec2,
    fill_idle: Color32,
) -> Response {
    styled_button(
        ui,
        label,
        font,
        min_size,
        18.0,
        true,
        ButtonColors::compact(p, fill_idle),
    )
}

/// Строгий прямоугольный маркер статуса с левой 2px полоской (вместо круглых пилюль).
pub fn status_tag(ui: &mut Ui, fg: Color32, bg: Color32, text: &str) {
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font_semibold(11.0), fg);
    let pad_l = 8.0;
    let pad_r = 7.0;
    let width = pad_l + pad_r + galley.size().x;
    let height = (galley.size().y + 6.0).max(20.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), Sense::hover());
    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        painter.rect_filled(rect, CornerRadius::ZERO, bg);
        let bar = egui::Rect::from_min_max(rect.left_top(), pos2(rect.left() + 2.0, rect.bottom()));
        painter.rect_filled(bar, CornerRadius::ZERO, fg);
        let text_pos = pos2(
            rect.left() + pad_l,
            rect.center().y - galley.size().y * 0.5,
        );
        painter.galley(text_pos, galley, fg);
    }
}

/// Псевдоним для обратной совместимости (рисует строгий `status_tag`).
pub fn pill_badge(ui: &mut Ui, fg: Color32, bg: Color32, text: &str) {
    status_tag(ui, fg, bg, text);
}

/// Контейнер на 100% доступной центральной области с холстом.
pub fn full_canvas_frame(
    ui: &mut Ui,
    p: &Palette,
    margin: i8,
    add_contents: impl FnOnce(&mut Ui, Vec2),
) {
    let avail = ui.available_size();
    let target_size = Vec2::new(avail.x.max(120.0), avail.y.max(120.0));
    let pad = margin as f32 * 2.0;
    let inner_size = Vec2::new((target_size.x - pad).max(40.0), (target_size.y - pad).max(40.0));

    Frame::new()
        .fill(p.bg_canvas)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::same(margin))
        .show(ui, |ui| {
            ui.set_min_size(inner_size);
            ui.set_max_size(inner_size);
            add_contents(ui, inner_size);
        });
}

/// Пустое состояние на всю центральную область с ровным центрированием контента.
pub fn full_canvas_placeholder(
    ui: &mut Ui,
    p: &Palette,
    max_content_width: f32,
    add_contents: impl FnOnce(&mut Ui),
) {
    full_canvas_frame(ui, p, 0, |ui, inner| {
        let outer = ui.max_rect();
        let painter = ui.painter_at(outer);
        draw_dot_grid(&painter, outer, 20.0, 1.4, p.grid_minor);
        draw_corner_ticks(&painter, outer.shrink(10.0), 10.0, p.border_strong);
        ui.allocate_ui_with_layout(inner, Layout::top_down(Align::Center), |ui| {
            let top_pad = (inner.y * 0.34).max(16.0);
            ui.add_space(top_pad);
            ui.allocate_ui_with_layout(
                Vec2::new(max_content_width.min(inner.x - 48.0), inner.y - top_pad),
                Layout::top_down(Align::Center),
                add_contents,
            );
        });
    });
}

/// Утопленный общий трек для группы сегментированных кнопок (`segment_button`).
pub fn segmented_track<R>(
    ui: &mut Ui,
    p: &Palette,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> R {
    Frame::new()
        .fill(p.bg_track)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                add_contents(ui)
            })
            .inner
        })
        .inner
}

/// Сегментированная кнопка переключателя внутри `segmented_track`.
pub fn segment_button(ui: &mut Ui, p: &Palette, selected: bool, label: &str) -> Response {
    let enabled = ui.is_enabled();
    let font = if selected {
        font_semibold(12.0)
    } else {
        FontId::proportional(12.0)
    };
    // Измеряем ширину по SemiBold, чтобы кнопки не «прыгали» при переключении.
    let measure_w = ui
        .painter()
        .layout_no_wrap(
            label.to_owned(),
            font_semibold(12.0),
            Color32::PLACEHOLDER,
        )
        .size()
        .x;
    // Цвет текста применяем при отрисовке, иначе он запекается в galley.
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, Color32::PLACEHOLDER);
    let desired = vec2(measure_w + 16.0, 22.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());
    if ui.is_rect_visible(rect) {
        let pressed = enabled && response.is_pointer_button_down_on();
        let hovered = enabled && response.hovered();
        let painter = ui.painter();
        if pressed {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_active,
                Stroke::new(1.0, p.accent),
                StrokeKind::Inside,
            );
        } else if selected {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_card,
                Stroke::new(1.0, p.border_strong),
                StrokeKind::Inside,
            );
        } else if hovered {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_hover,
                Stroke::new(1.0, p.border_strong),
                StrokeKind::Inside,
            );
        }
        let text_color = if !enabled {
            p.text_muted
        } else if selected || hovered || pressed {
            p.text_primary
        } else {
            p.text_secondary
        };
        let text_pos = pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        );
        painter.galley(text_pos, galley, text_color);
    }
    if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    }
}

/// Плоский переключатель-чип для слоёв отображения (3D-вьюпорт, ROI, детекция мишени).
pub fn toggle_chip(ui: &mut Ui, p: &Palette, value: &mut bool, label: &str) -> Response {
    let enabled = ui.is_enabled();
    let selected = *value;
    let font = if selected {
        font_semibold(11.5)
    } else {
        FontId::proportional(11.5)
    };
    // Фиксируем ширину по SemiBold, чтобы тулбар не дёргался при переключении слоёв.
    let measure_w = ui
        .painter()
        .layout_no_wrap(
            label.to_owned(),
            font_semibold(11.5),
            Color32::PLACEHOLDER,
        )
        .size()
        .x;
    // Цвет текста применяем при отрисовке, иначе он запекается в galley.
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font, Color32::PLACEHOLDER);
    let desired = vec2(measure_w + 14.0, 22.0);
    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click());
    if response.clicked() {
        *value = !*value;
        response.mark_changed();
    }
    if ui.is_rect_visible(rect) {
        let active = *value;
        let pressed = enabled && response.is_pointer_button_down_on();
        let hovered = enabled && response.hovered();
        let painter = ui.painter();
        if pressed {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_active,
                Stroke::new(1.0, p.accent),
                StrokeKind::Inside,
            );
        } else if active {
            // На hover активного чипа подкладываем bg_hover под полупрозрачный accent_soft,
            // чтобы фон стал чуть ярче без введения нового цветового токена.
            if hovered {
                painter.rect_filled(rect, CornerRadius::ZERO, p.bg_hover);
            }
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.accent_soft,
                Stroke::new(1.0, p.accent),
                StrokeKind::Inside,
            );
        } else if hovered {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_hover,
                Stroke::new(1.0, p.accent),
                StrokeKind::Inside,
            );
        } else {
            painter.rect(
                rect,
                CornerRadius::ZERO,
                p.bg_card,
                Stroke::new(1.0, p.border_subtle),
                StrokeKind::Inside,
            );
        }
        let text_color = if active || hovered || pressed {
            p.text_primary
        } else {
            p.text_secondary
        };
        let text_pos = pos2(
            rect.center().x - galley.size().x * 0.5,
            rect.center().y - galley.size().y * 0.5,
        );
        painter.galley(text_pos, galley, text_color);
    }
    if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    }
}

/// Прецизионный горизонтальный ползунок (3px дорожка + 4x13px риска-бегунок).
pub fn precision_slider_f64(
    ui: &mut Ui,
    p: &Palette,
    value: &mut f64,
    range: RangeInclusive<f64>,
    width: f32,
) -> Response {
    let desired = vec2(width.max(48.0), 20.0);
    let (rect, mut response) = ui.allocate_exact_size(desired, Sense::click_and_drag());
    let enabled = ui.is_enabled();
    let min_v = *range.start();
    let max_v = *range.end();
    let span = (max_v - min_v).max(1e-12);

    let pad_x = 4.0;
    let rail_left = rect.left() + pad_x;
    let rail_right = (rect.right() - pad_x).max(rail_left + 1.0);
    let rail_w = rail_right - rail_left;

    if enabled
        && (response.dragged() || response.drag_stopped() || response.clicked())
        && let Some(ptr) = response.interact_pointer_pos()
    {
        let t = ((ptr.x - rail_left) / rail_w).clamp(0.0, 1.0) as f64;
        let new_val = (min_v + t * span).clamp(min_v, max_v);
        if (new_val - *value).abs() > 1e-12 {
            *value = new_val;
            response.mark_changed();
        }
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let t = ((*value - min_v) / span).clamp(0.0, 1.0) as f32;
        let cy = rect.center().y;
        let thumb_x = rail_left + t * rail_w;

        // Канавка дорожки.
        let rail_rect = egui::Rect::from_min_max(
            pos2(rail_left, cy - 1.5),
            pos2(rail_right, cy + 1.5),
        );
        painter.rect_filled(rail_rect, CornerRadius::ZERO, p.border_strong);

        // Активная часть слева от бегунка.
        if t > 0.001 {
            let fill_color = if enabled { p.accent } else { p.text_muted };
            let active_rect = egui::Rect::from_min_max(
                pos2(rail_left, cy - 1.5),
                pos2(thumb_x, cy + 1.5),
            );
            painter.rect_filled(active_rect, CornerRadius::ZERO, fill_color);
        }

        // Чёткая вертикальная риска-бегунок.
        let hovered_or_drag = enabled && (response.hovered() || response.dragged());
        let thumb_w = if hovered_or_drag { 5.0 } else { 4.0 };
        let thumb_h = if hovered_or_drag { 14.0 } else { 12.0 };
        let thumb_rect = egui::Rect::from_center_size(pos2(thumb_x, cy), vec2(thumb_w, thumb_h));
        let thumb_fill = if !enabled {
            p.text_muted
        } else if response.dragged() {
            p.accent
        } else {
            p.text_primary
        };
        painter.rect(
            thumb_rect,
            CornerRadius::ZERO,
            thumb_fill,
            Stroke::new(1.0, p.bg_canvas),
            StrokeKind::Outside,
        );
    }

    response
}

pub fn precision_slider_f32(
    ui: &mut Ui,
    p: &Palette,
    value: &mut f32,
    range: RangeInclusive<f32>,
    width: f32,
) -> Response {
    let mut v = *value as f64;
    let resp = precision_slider_f64(ui, p, &mut v, (*range.start() as f64)..=(*range.end() as f64), width);
    if resp.changed() {
        *value = v as f32;
    }
    resp
}

pub fn precision_slider_usize(
    ui: &mut Ui,
    p: &Palette,
    value: &mut usize,
    range: RangeInclusive<usize>,
    width: f32,
) -> Response {
    let mut v = *value as f64;
    let mut resp = precision_slider_f64(
        ui,
        p,
        &mut v,
        (*range.start() as f64)..=(*range.end() as f64),
        width,
    );
    let rounded = (v.round() as usize).clamp(*range.start(), *range.end());
    if rounded != *value {
        *value = rounded;
        resp.mark_changed();
    }
    resp
}

/// Строка инспектора с подписью, тонким прецизионным ползунком и числовым полем справа.
pub fn precision_slider_row_f64(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    value: &mut f64,
    range: RangeInclusive<f64>,
    speed: f64,
    suffix: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(muted(label, p));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let dv = ui.add_sized(
                vec2(64.0, 22.0),
                DragValue::new(value)
                    .range(range.clone())
                    .speed(speed)
                    .suffix(suffix),
            );
            if dv.changed() {
                changed = true;
            }
            let sw = (ui.available_width() - 8.0).clamp(54.0, 120.0);
            if precision_slider_f64(ui, p, value, range, sw).changed() {
                changed = true;
            }
        });
    });
    changed
}

pub fn precision_slider_row_f32(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    speed: f64,
    suffix: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(muted(label, p));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let dv = ui.add_sized(
                vec2(64.0, 22.0),
                DragValue::new(value)
                    .range(range.clone())
                    .speed(speed)
                    .suffix(suffix),
            );
            if dv.changed() {
                changed = true;
            }
            let sw = (ui.available_width() - 8.0).clamp(54.0, 120.0);
            if precision_slider_f32(ui, p, value, range, sw).changed() {
                changed = true;
            }
        });
    });
    changed
}

pub fn precision_slider_row_u32(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    value: &mut u32,
    range: RangeInclusive<u32>,
    suffix: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(muted(label, p));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let dv = ui.add_sized(
                vec2(64.0, 22.0),
                DragValue::new(value).range(range.clone()).suffix(suffix),
            );
            if dv.changed() {
                changed = true;
            }
            let sw = (ui.available_width() - 8.0).clamp(54.0, 120.0);
            let mut v = *value as f64;
            let s_resp = precision_slider_f64(
                ui,
                p,
                &mut v,
                (*range.start() as f64)..=(*range.end() as f64),
                sw,
            );
            let rounded = (v.round() as u32).clamp(*range.start(), *range.end());
            if s_resp.changed() && rounded != *value {
                *value = rounded;
                changed = true;
            }
        });
    });
    changed
}

pub fn precision_slider_row_usize(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    value: &mut usize,
    range: RangeInclusive<usize>,
    suffix: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(muted(label, p));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let dv = ui.add_sized(
                vec2(64.0, 22.0),
                DragValue::new(value).range(range.clone()).suffix(suffix),
            );
            if dv.changed() {
                changed = true;
            }
            let sw = (ui.available_width() - 8.0).clamp(54.0, 120.0);
            if precision_slider_usize(ui, p, value, range, sw).changed() {
                changed = true;
            }
        });
    });
    changed
}

/// Строгая раскрывающаяся секция с векторным шевроном и тонкой направляющей линией.
pub fn collapsing_section<R>(
    ui: &mut Ui,
    p: &Palette,
    id_salt: impl egui::AsIdSalt,
    title: &str,
    default_open: bool,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> Option<R> {
    let id = ui.make_persistent_id(id_salt);
    let mut open = ui
        .ctx()
        .data_mut(|d| *d.get_persisted_mut_or(id, default_open));

    let width = ui.available_width().max(100.0);
    let (rect, response) = ui.allocate_exact_size(vec2(width, 24.0), Sense::click());
    if response.clicked() {
        open = !open;
        ui.ctx().data_mut(|d| d.insert_persisted(id, open));
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        if response.hovered() {
            painter.rect_filled(rect, CornerRadius::ZERO, p.bg_hover);
        }
        // Геометрический шеврон: `>` закрыто, `v` открыто.
        let cx = rect.left() + 8.0;
        let cy = rect.center().y;
        let chev_color = if open { p.accent } else { p.text_muted };
        let stroke = Stroke::new(1.3, chev_color);
        if open {
            painter.line_segment([pos2(cx - 3.5, cy - 1.5), pos2(cx, cy + 2.5)], stroke);
            painter.line_segment([pos2(cx, cy + 2.5), pos2(cx + 3.5, cy - 1.5)], stroke);
        } else {
            painter.line_segment([pos2(cx - 1.5, cy - 3.5), pos2(cx + 2.5, cy)], stroke);
            painter.line_segment([pos2(cx + 2.5, cy), pos2(cx - 1.5, cy + 3.5)], stroke);
        }
        let fg = if open || response.hovered() {
            p.text_primary
        } else {
            p.text_secondary
        };
        let galley = painter.layout_no_wrap(
            title.to_owned(),
            if open {
                font_semibold(12.0)
            } else {
                FontId::proportional(12.0)
            },
            fg,
        );
        painter.galley(
            pos2(rect.left() + 18.0, cy - galley.size().y * 0.5),
            galley,
            fg,
        );
    }

    if !open {
        return None;
    }

    let inner = ui.horizontal(|ui| {
        ui.add_space(7.0);
        let resp = ui.vertical(|ui| {
            ui.set_width((width - 14.0).max(80.0));
            ui.add_space(2.0);
            let r = add_contents(ui);
            ui.add_space(4.0);
            r
        });
        let r = resp.response.rect;
        draw_dashed_vline(
            ui.painter(),
            r.left() - 6.0,
            r.top() + 2.0,
            r.bottom() - 4.0,
            Stroke::new(1.0, p.border_subtle),
            2.0,
            3.0,
        );
        resp.inner
    });
    Some(inner.inner)
}

/// Строка «подпись слева — моноширинное значение справа».
pub fn kv_row(ui: &mut Ui, p: &Palette, key: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(muted(key, p));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(mono(value, p));
        });
    });
}

/// Ячейка единой метрической ленты (`metric_strip`).
pub struct MetricCell<'a> {
    pub label: &'a str,
    pub value: &'a str,
    pub sub: Option<&'a str>,
    pub accent: Option<Color32>,
}

/// Монолитная горизонтальная метрическая лента с вертикальными 1px разделителями
/// (заменяет россыпь одинаковых скруглённых KPI-карточек).
pub fn metric_strip(ui: &mut Ui, p: &Palette, cells: &[MetricCell<'_>]) {
    if cells.is_empty() {
        return;
    }
    Frame::new()
        .fill(p.bg_card)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::ZERO)
        .show(ui, |ui| {
            let n = cells.len();
            let total_w = ui.available_width().max((n as f32) * 120.0);
            ui.set_width(total_w);
            ui.columns(n, |cols| {
                for (i, (col, cell)) in cols.iter_mut().zip(cells.iter()).enumerate() {
                    let resp = Frame::new()
                        .inner_margin(Margin::symmetric(12, 9))
                        .show(col, |ui| {
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 2.0;
                                ui.label(caption(cell.label, p));
                                ui.label(
                                    RichText::new(cell.value)
                                        .font(font_mono_semibold(16.0))
                                        .color(cell.accent.unwrap_or(p.text_primary)),
                                );
                                if let Some(sub) = cell.sub {
                                    ui.label(caption(sub, p));
                                }
                            });
                        })
                        .response;
                    if i > 0 {
                        let r = resp.rect;
                        draw_dashed_vline(
                            col.painter(),
                            r.left(),
                            r.top() + 4.0,
                            r.bottom() - 4.0,
                            Stroke::new(1.0, p.border_subtle),
                            3.0,
                            3.0,
                        );
                    }
                }
            });
        });
}

/// KPI-плитка с заголовком, крупным моноширинным значением и опциональной подписью.
pub fn metric_tile(
    ui: &mut Ui,
    p: &Palette,
    label: &str,
    value: &str,
    sub: Option<&str>,
    accent_color: Option<Color32>,
) {
    Frame::new()
        .fill(p.bg_card)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(12, 9))
        .show(ui, |ui| {
            ui.set_min_width(126.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(caption(label, p));
                ui.label(
                    RichText::new(value)
                        .font(font_mono_semibold(16.0))
                        .color(accent_color.unwrap_or(p.text_primary)),
                );
                if let Some(sub) = sub {
                    ui.label(caption(sub, p));
                }
            });
        });
}

/// Строка заголовка секции в инспекторе (Sentence Case SemiBold + тонкая линия справа)
/// с опциональным счётчиком изменённых параметров.
pub fn inspector_section_label(ui: &mut Ui, p: &Palette, title: &str, modified_count: usize) {
    let width = ui.available_width().max(80.0);
    let height = 18.0;
    let (rect, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }
    let painter = ui.painter();
    let title_galley =
        painter.layout_no_wrap(title.to_owned(), font_semibold(12.0), p.text_secondary);
    let cy = rect.center().y;
    painter.galley(
        pos2(rect.left(), cy - title_galley.size().y * 0.5),
        title_galley.clone(),
        p.text_secondary,
    );

    let mut line_right = rect.right();
    if modified_count > 0 {
        let badge_text = format!("изм. {modified_count}");
        let badge_galley =
            painter.layout_no_wrap(badge_text, font_mono(10.5), p.accent);
        let bw = badge_galley.size().x + 10.0;
        let bh = 16.0;
        let badge_rect = egui::Rect::from_min_size(
            pos2(rect.right() - bw, cy - bh * 0.5),
            vec2(bw, bh),
        );
        painter.rect_filled(badge_rect, CornerRadius::ZERO, p.accent_soft);
        painter.galley(
            pos2(
                badge_rect.left() + 5.0,
                badge_rect.center().y - badge_galley.size().y * 0.5,
            ),
            badge_galley,
            p.accent,
        );
        line_right = badge_rect.left() - 8.0;
    }

    let line_left = rect.left() + title_galley.size().x + 8.0;
    if line_right > line_left + 8.0 {
        draw_dashed_hline(
            painter,
            line_left,
            line_right,
            cy,
            Stroke::new(1.0, p.border_subtle),
            3.0,
            3.0,
        );
    }
}

/// Строка с ID для вспомогательных виджетов.
#[allow(dead_code)]
fn _keep_id_import(_: Id) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Относительная яркость sRGB-канала для расчёта контраста WCAG.
    fn relative_luminance(color: Color32) -> f32 {
        fn channel(value: u8) -> f32 {
            let v = value as f32 / 255.0;
            if v <= 0.03928 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        }
        0.2126 * channel(color.r())
            + 0.7152 * channel(color.g())
            + 0.0722 * channel(color.b())
    }

    /// Контраст двух цветов по формуле WCAG.
    fn contrast_ratio(a: Color32, b: Color32) -> f32 {
        let la = relative_luminance(a);
        let lb = relative_luminance(b);
        (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
    }

    #[test]
    fn all_accents_build_distinct_palettes_in_both_modes() {
        for mode in [ThemeMode::Dark, ThemeMode::Light] {
            let mut accents = Vec::new();
            for preset in AccentPreset::ALL {
                let p = mode.palette_with_accent(preset);
                assert_eq!(p.mode, mode);
                assert_eq!(p.accent_preset, preset);
                assert_eq!(p.accent, preset.swatch_color(mode));
                assert_ne!(p.accent_fill, p.accent_on);
                assert!(
                    !accents.contains(&p.accent),
                    "дублируется цвет акцента {:?} в {:?}",
                    preset,
                    mode
                );
                accents.push(p.accent);
            }
        }
    }

    #[test]
    fn hover_tokens_and_theme_strokes_differ_from_idle() {
        for mode in [ThemeMode::Dark, ThemeMode::Light] {
            for preset in AccentPreset::ALL {
                let p = mode.palette_with_accent(preset);
                assert_ne!(
                    p.accent_hover, p.accent_fill,
                    "accent_hover совпал с accent_fill ({mode:?}, {preset:?})"
                );
                assert_ne!(
                    p.bg_hover, p.bg_input,
                    "bg_hover совпал с bg_input ({mode:?}, {preset:?})"
                );
                assert_ne!(
                    p.bg_active, p.bg_hover,
                    "bg_active совпал с bg_hover ({mode:?}, {preset:?})"
                );

                let ctx = Context::default();
                apply_theme(&ctx, mode, preset);
                let theme = match mode {
                    ThemeMode::Dark => egui::Theme::Dark,
                    ThemeMode::Light => egui::Theme::Light,
                };
                let style = ctx.style_of(theme);
                assert_ne!(
                    style.visuals.widgets.hovered.bg_stroke,
                    style.visuals.widgets.inactive.bg_stroke,
                    "рамка hover совпала с рамкой покоя ({mode:?}, {preset:?})"
                );
                assert_eq!(
                    style.visuals.widgets.hovered.bg_stroke.color,
                    p.accent,
                    "рамка hover должна использовать акцент ({mode:?}, {preset:?})"
                );
            }
        }
    }

    #[test]
    fn active_primary_and_danger_states_keep_contrast() {
        for mode in [ThemeMode::Dark, ThemeMode::Light] {
            for preset in AccentPreset::ALL {
                let p = mode.palette_with_accent(preset);

                let primary = ButtonColors::primary(&p);
                let idle_contrast = contrast_ratio(primary.idle.fg, primary.idle.fill);
                let active_contrast = contrast_ratio(primary.active.fg, primary.active.fill);
                assert!(
                    active_contrast >= 4.5,
                    "низкий контраст primary active: {active_contrast:.2} ({mode:?}, {preset:?})"
                );
                assert!(
                    active_contrast >= idle_contrast,
                    "контраст primary active просел относительно покоя: {active_contrast:.2} < {idle_contrast:.2} ({mode:?}, {preset:?})"
                );

                let danger = ButtonColors::danger(&p);
                for (state_name, state) in [
                    ("hover", danger.hover),
                    ("active", danger.active),
                ] {
                    let ratio = contrast_ratio(state.fg, state.fill);
                    assert!(
                        ratio >= 5.5,
                        "низкий контраст danger {state_name}: {ratio:.2} ({mode:?}, {preset:?})"
                    );
                }
                assert_eq!(danger.hover.fg, p.accent_on);
                assert_eq!(danger.active.fg, p.accent_on);
            }
        }
    }

    #[test]
    fn disabled_styled_button_returns_disabled_response() {
        let ctx = Context::default();
        install_fonts(&ctx);
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::pos2(0.0, 0.0),
                vec2(320.0, 160.0),
            )),
            ..Default::default()
        };
        let mut primary_enabled = None;
        let mut secondary_enabled = None;
        let mut danger_enabled = None;
        let output = ctx.run_ui(input, |ui| {
            let p = Palette::dark();
            primary_enabled = Some(primary_button(ui, &p, "Недоступно", false).enabled());
            ui.add_enabled_ui(false, |ui| {
                secondary_enabled = Some(secondary_button(ui, &p, "Вторичная").enabled());
                danger_enabled = Some(danger_button(ui, &p, "Отмена").enabled());
            });
        });
        output.drop_without_applying_deltas();
        assert_eq!(primary_enabled, Some(false));
        assert_eq!(secondary_enabled, Some(false));
        assert_eq!(danger_enabled, Some(false));
    }
}
