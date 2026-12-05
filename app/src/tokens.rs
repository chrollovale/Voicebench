use crate::egui::{Color32, Context, CornerRadius, Stroke, Style, Visuals};

#[derive(Clone, Copy)]
pub struct Palette {
    pub canvas: Color32,
    pub sidebar: Color32,
    pub chrome: Color32,
    pub paper: Color32,
    pub paper_subtle: Color32,
    pub ink: Color32,
    pub ink_secondary: Color32,
    pub border: Color32,
    pub accent: Color32,
    pub accent_soft: Color32,
    pub accent_ink: Color32,
    pub warning: Color32,
    pub warning_bg: Color32,
    pub error: Color32,
    pub error_bg: Color32,
    pub success: Color32,
}

pub const SPACE_1: f32 = 4.0;
pub const SPACE_2: f32 = 8.0;
pub const SPACE_3: f32 = 12.0;
pub const SPACE_4: f32 = 16.0;
pub const SPACE_5: f32 = 24.0;
pub const SPACE_6: f32 = 32.0;

pub const RADIUS_CONTROL: u8 = 10;
pub const RADIUS_CARD: u8 = 16;
pub const RADIUS_HERO: u8 = 22;

pub fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            canvas: rgb(22, 20, 27),
            sidebar: rgb(29, 26, 36),
            chrome: rgb(37, 33, 45),
            paper: rgb(39, 35, 45),
            paper_subtle: rgb(46, 42, 53),
            ink: rgb(242, 238, 247),
            ink_secondary: rgb(193, 185, 203),
            border: rgb(67, 60, 77),
            accent: rgb(198, 174, 244),
            accent_soft: rgb(57, 48, 71),
            accent_ink: rgb(39, 29, 52),
            warning: rgb(246, 207, 139),
            warning_bg: rgb(63, 48, 32),
            error: rgb(255, 173, 170),
            error_bg: rgb(62, 37, 41),
            success: rgb(151, 214, 174),
        }
    } else {
        Palette {
            canvas: rgb(243, 241, 247),
            sidebar: rgb(235, 232, 240),
            chrome: rgb(250, 248, 252),
            paper: rgb(255, 253, 248),
            paper_subtle: rgb(249, 246, 240),
            ink: rgb(34, 31, 41),
            ink_secondary: rgb(87, 81, 99),
            border: rgb(216, 211, 223),
            accent: rgb(92, 68, 139),
            accent_soft: rgb(235, 229, 244),
            accent_ink: rgb(255, 253, 250),
            warning: rgb(107, 72, 24),
            warning_bg: rgb(248, 239, 219),
            error: rgb(126, 44, 49),
            error_bg: rgb(249, 234, 231),
            success: rgb(39, 103, 66),
        }
    }
}

pub fn apply(ctx: &Context, dark: bool) {
    let p = palette(dark);
    let theme = if dark {
        crate::egui::Theme::Dark
    } else {
        crate::egui::Theme::Light
    };
    let mut style: Style = (*ctx.style_of(theme)).clone();
    let mut visuals = if dark {
        Visuals::dark()
    } else {
        Visuals::light()
    };
    visuals.dark_mode = dark;
    visuals.override_text_color = Some(p.ink);
    visuals.weak_text_color = Some(p.ink_secondary);
    visuals.hyperlink_color = p.accent;
    visuals.warn_fg_color = p.warning;
    visuals.error_fg_color = p.error;
    visuals.panel_fill = p.canvas;
    visuals.window_fill = p.paper;
    visuals.extreme_bg_color = p.paper;
    visuals.faint_bg_color = p.chrome;
    visuals.text_edit_bg_color = Some(p.paper);
    visuals.window_stroke = Stroke::new(1.0, p.border);
    visuals.window_corner_radius = CornerRadius::same(RADIUS_CARD);
    visuals.selection.bg_fill = p.accent_soft;
    visuals.selection.stroke = Stroke::new(1.0, p.accent);
    visuals.disabled_alpha = 0.72;

    visuals.widgets.noninteractive.fg_stroke.color = p.ink;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
    visuals.widgets.noninteractive.weak_bg_fill = p.canvas;

    visuals.widgets.inactive.fg_stroke.color = p.ink;
    visuals.widgets.inactive.bg_fill = p.paper_subtle;
    visuals.widgets.inactive.weak_bg_fill = p.chrome;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(RADIUS_CONTROL);

    visuals.widgets.hovered.fg_stroke.color = p.ink;
    visuals.widgets.hovered.bg_fill = p.accent_soft;
    visuals.widgets.hovered.weak_bg_fill = p.accent_soft;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(RADIUS_CONTROL);

    visuals.widgets.active.fg_stroke.color = p.ink;
    visuals.widgets.active.bg_fill = p.accent_soft;
    visuals.widgets.active.weak_bg_fill = p.accent_soft;
    visuals.widgets.active.bg_stroke = Stroke::new(1.5, p.accent);
    visuals.widgets.active.corner_radius = CornerRadius::same(RADIUS_CONTROL);

    visuals.widgets.open.fg_stroke.color = p.ink;
    visuals.widgets.open.bg_fill = p.accent_soft;
    visuals.widgets.open.weak_bg_fill = p.accent_soft;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.open.corner_radius = CornerRadius::same(RADIUS_CONTROL);

    style.visuals = visuals;
    style.spacing.item_spacing = crate::egui::vec2(SPACE_3, SPACE_3);
    style.spacing.button_padding = crate::egui::vec2(SPACE_4, SPACE_2);
    style.spacing.interact_size = crate::egui::vec2(44.0, 44.0);
    ctx.set_style_of(theme, style);
    ctx.set_theme(theme);
}

const fn rgb(r: u8, g: u8, b: u8) -> Color32 {
    Color32::from_rgb(r, g, b)
}
