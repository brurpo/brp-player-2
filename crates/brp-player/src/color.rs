//! OpenColorIO in the player (DESIGN.md §7d): the four choices (input, display, view,
//! output), each Auto, Default (Settings) or picked; the configs, loaded on first use;
//! and the window's conversion, built off the interface thread.

use brp_media::{ColorInfo, MediaInfo, Transfer};
use brp_ocio::auto::{self, Media, OutputTarget, Screen};
use brp_ocio::{Entry, Library, Target};
use crossbeam_channel::Receiver;
use std::sync::Arc;

/// A choice in the Color panel.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Pick<T> {
    /// From the file, the screen, the export format.
    Auto,
    /// The default set in Settings (Auto when none is set).
    Default,
    Manual(T),
}

/// What the window and the export use, resolved.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Resolved {
    pub input: Entry,
    pub display: Entry,
    pub view: String,
}

pub struct Ocio {
    pub enabled: bool,
    pub input: Pick<Entry>,
    pub display: Pick<Entry>,
    pub view: Pick<String>,
    pub output: Pick<OutputTarget>,
    lib: Option<Arc<Library>>,
    /// The user's config file (loaded with the others).
    custom: Option<std::path::PathBuf>,
    loading: Option<Receiver<Library>>,
    /// The conversion shown, and one being built.
    shown: Option<u64>,
    building: Option<(u64, Receiver<anyhow::Result<brp_render::OcioSetup>>)>,
    pub error: Option<String>,
}

/// The Color panel as a project keeps it: ids as in Settings (None: Auto), and the
/// config of one's own the choices need.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OcioState {
    pub enabled: bool,
    pub input: Option<String>,
    pub display: Option<String>,
    pub view: Option<String>,
    pub output: Option<String>,
    pub config: Option<String>,
}

/// Settings' default for an output: "display:<entry id>" or "space:<entry id>".
pub fn output_id(t: &OutputTarget) -> String {
    match t {
        OutputTarget::Display(e) => format!("display:{}", e.id()),
        OutputTarget::DisplayView(e, v) => format!("view:{}|{v}", e.id()),
        OutputTarget::Space(e) => format!("space:{}", e.id()),
    }
}

/// From `output_id` ("view:<display id>|<view>" for a display with its own view).
pub fn output_from_id(s: &str) -> Option<OutputTarget> {
    if let Some(r) = s.strip_prefix("display:") {
        return Entry::from_id(r).map(OutputTarget::Display);
    }
    if let Some(r) = s.strip_prefix("view:") {
        let (d, v) = r.rsplit_once('|')?;
        return Entry::from_id(d).map(|e| OutputTarget::DisplayView(e, v.to_string()));
    }
    s.strip_prefix("space:").and_then(Entry::from_id).map(OutputTarget::Space)
}

/// How a file's colour reads for OCIO.
pub fn media_of(info: &MediaInfo) -> Media {
    let c: &ColorInfo = &info.color;
    match c.transfer {
        Transfer::Pq => Media::Pq,
        Transfer::Hlg => Media::Hlg,
        Transfer::Linear => Media::Linear { bt2020: c.primaries == brp_media::Primaries::Bt2020 },
        Transfer::Sdr if c.matrix == brp_media::Matrix::Rgb || info.container == "image sequence" || info.frame_count_hint <= 1 => Media::SrgbImage,
        Transfer::Sdr => Media::SdrVideo,
    }
}

/// Where OCIO's configs are: `ocio/` next to the executable.
pub fn config_dir() -> std::path::PathBuf {
    std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("ocio"))).unwrap_or_else(|| "ocio".into())
}

impl Ocio {
    /// Off, each choice Default when the settings have a default for it.
    pub fn new(s: &crate::settings::Settings) -> Ocio {
        Ocio {
            enabled: false,
            input: if s.ocio_input.is_some() { Pick::Default } else { Pick::Auto },
            display: if s.ocio_display.is_some() { Pick::Default } else { Pick::Auto },
            view: if s.ocio_view.is_some() { Pick::Default } else { Pick::Auto },
            output: if s.ocio_output.is_some() { Pick::Default } else { Pick::Auto },
            lib: None,
            custom: s.ocio_custom.as_ref().map(std::path::PathBuf::from),
            loading: None,
            shown: None,
            building: None,
            error: None,
        }
    }

    /// Back to what `new` gives (a new video): the configs loaded stay. True if it was
    /// on.
    pub fn reset(&mut self, s: &crate::settings::Settings) -> bool {
        let on = self.enabled;
        let d = Ocio::new(s);
        (self.enabled, self.input, self.display, self.view, self.output, self.error) = (false, d.input, d.display, d.view, d.output, None);
        on
    }

    /// The choices as a project keeps them: ids, None for Auto. "(Default)" is kept as
    /// what it stands for now, so the project looks the same where (or when) the
    /// defaults are others.
    pub fn state(&self, s: &crate::settings::Settings) -> OcioState {
        fn id<T>(p: &Pick<T>, default: &Option<String>, f: impl Fn(&T) -> String) -> Option<String> {
            match p {
                Pick::Auto => None,
                Pick::Default => default.clone(),
                Pick::Manual(v) => Some(f(v)),
            }
        }
        let mut o = OcioState {
            enabled: self.enabled,
            input: id(&self.input, &s.ocio_input, Entry::id),
            display: id(&self.display, &s.ocio_display, Entry::id),
            view: id(&self.view, &s.ocio_view, String::clone),
            output: id(&self.output, &s.ocio_output, output_id),
            config: None,
        };
        // A config of one's own only when a choice comes from it.
        let custom = |x: &Option<String>| x.as_deref().is_some_and(|x| x.starts_with("custom:") || x.split_once(':').is_some_and(|(_, e)| e.starts_with("custom:")));
        if [&o.input, &o.display, &o.output].into_iter().any(custom) {
            o.config = s.ocio_custom.clone();
        }
        o
    }

    /// Set the choices from a project's (`state`). An id that cannot be read: Auto.
    pub fn restore(&mut self, o: &OcioState) {
        fn pick<T>(x: &Option<String>, f: impl Fn(&str) -> Option<T>) -> Pick<T> {
            x.as_deref().and_then(f).map_or(Pick::Auto, Pick::Manual)
        }
        self.enabled = o.enabled;
        self.input = pick(&o.input, Entry::from_id);
        self.display = pick(&o.display, Entry::from_id);
        self.view = pick(&o.view, |v| Some(v.to_string()));
        self.output = pick(&o.output, output_from_id);
        self.error = None;
    }

    /// Choices the loaded configs do not have (they fall back to Auto).
    pub fn missing(&self, lib: &Library) -> Vec<String> {
        let mut v = Vec::new();
        if let Pick::Manual(e) = &self.input {
            if !lib.has_space(e) {
                v.push(e.label());
            }
        }
        if let Pick::Manual(e) = &self.display {
            match &self.view {
                _ if !lib.has_display(e) => v.push(e.label()),
                Pick::Manual(n) if !lib.views(e).contains(n) => v.push(format!("{} / {n}", e.label())),
                _ => {}
            }
        }
        if let Pick::Manual(t) = &self.output {
            match t {
                OutputTarget::Display(e) if !lib.has_display(e) => v.push(e.label()),
                OutputTarget::DisplayView(e, n) if !lib.views(e).contains(n) => v.push(format!("{} / {n}", e.label())),
                OutputTarget::Space(e) if !lib.has_space(e) => v.push(e.label()),
                _ => {}
            }
        }
        v.dedup();
        v
    }

    /// The configs, once loaded (loading starts on the first call).
    pub fn library(&mut self) -> Option<Arc<Library>> {
        if self.lib.is_none() {
            match &self.loading {
                None => {
                    let custom = self.custom.clone();
                    let (tx, rx) = crossbeam_channel::bounded(1);
                    let _ = std::thread::Builder::new().name("brp-ocio-load".into()).spawn(move || {
                        let _ = tx.send(Library::load(&config_dir(), custom.as_deref()));
                    });
                    self.loading = Some(rx);
                }
                Some(rx) => {
                    if let Ok(l) = rx.try_recv() {
                        self.lib = Some(Arc::new(l));
                        self.loading = None;
                    }
                }
            }
        }
        self.lib.clone()
    }

    /// Use the config file `path` (None: none) besides the shipped ones: the configs
    /// load again, and the window's conversion is made again.
    pub fn set_custom(&mut self, path: Option<std::path::PathBuf>) {
        self.custom = path;
        self.lib = None;
        self.loading = None;
        self.shown = None;
        self.building = None;
        self.error = None;
    }

    /// The window dropped its conversion (OCIO off): the next `update` with OCIO on
    /// builds and sends it again.
    pub fn window_off(&mut self) {
        self.shown = None;
    }

    /// Still loading the configs or building the conversion.
    pub fn busy(&self) -> bool {
        self.loading.is_some() || self.building.is_some()
    }

    /// The input, display and view for `media` on `screen`.
    pub fn resolve(&self, lib: &Library, s: &crate::settings::Settings, media: Media, screen: Screen) -> Option<Resolved> {
        let def = |o: &Option<String>| o.as_deref().and_then(Entry::from_id);
        let input = match &self.input {
            Pick::Manual(e) if lib.has_space(e) => Some(e.clone()),
            Pick::Default => def(&s.ocio_input).filter(|e| lib.has_space(e)),
            _ => None,
        }
        .or_else(|| auto::input(lib, media))?;
        let display = match &self.display {
            Pick::Manual(e) if lib.has_display(e) => Some(e.clone()),
            Pick::Default => def(&s.ocio_display).filter(|e| lib.has_display(e)),
            _ => None,
        }
        .or_else(|| auto::display(lib, screen))?;
        let view = match &self.view {
            Pick::Manual(v) => auto::view_named(lib, &display, v, media),
            Pick::Default => match &s.ocio_view {
                Some(v) => auto::view_named(lib, &display, v, media),
                None => auto::view(lib, &display, media),
            },
            Pick::Auto => auto::view(lib, &display, media),
        }?;
        Some(Resolved { input, display, view })
    }

    /// The output target for an export of kind `kind`.
    pub fn resolve_output(&self, lib: &Library, s: &crate::settings::Settings, kind: auto::Output) -> Option<OutputTarget> {
        let ok = |t: &OutputTarget| match t {
            OutputTarget::Display(e) => lib.has_display(e),
            OutputTarget::DisplayView(e, v) => lib.views(e).contains(v),
            OutputTarget::Space(e) => lib.has_space(e),
        };
        match &self.output {
            Pick::Manual(t) if ok(t) => Some(t.clone()),
            Pick::Default => s.ocio_output.as_deref().and_then(output_from_id).filter(ok),
            _ => None,
        }
        .or_else(|| auto::output(lib, kind))
    }

    /// Keep the window's conversion up to date (each frame): None when off or not
    /// ready yet.
    pub fn update(&mut self, s: &crate::settings::Settings, info: Option<&MediaInfo>, screen: Screen) -> Option<brp_render::OcioSetup> {
        if !self.enabled {
            self.shown = None;
            return None;
        }
        let lib = self.library()?;
        let media = info.map(media_of).unwrap_or(Media::SdrVideo);
        let Some(r) = self.resolve(&lib, s, media, screen) else {
            self.error = Some("no colour space for this file in the configs".into());
            return None;
        };
        // The file's colour: the split for effects decodes the effect chain's pictures
        // with it (DESIGN.md §7d).
        let color = info.map(|i| i.color);
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            r.hash(&mut h);
            format!("{color:?}").hash(&mut h);
            h.finish()
        };
        if let Some((k, rx)) = &self.building {
            if let Ok(res) = rx.try_recv() {
                let k = *k;
                self.building = None;
                match res {
                    Ok(setup) => {
                        self.shown = Some(k);
                        self.error = None;
                        return Some(setup);
                    }
                    Err(e) => {
                        log::error!("OCIO: {e:#}");
                        self.error = Some(format!("{:#}", friendly(e)));
                        self.shown = Some(k);
                    }
                }
            }
        }
        let pending = self.building.as_ref().map(|(k, _)| *k);
        if self.shown != Some(key) && pending != Some(key) {
            let (tx, rx) = crossbeam_channel::bounded(1);
            let lib2 = lib.clone();
            let r2 = r.clone();
            let _ = std::thread::Builder::new().name("brp-ocio-build".into()).spawn(move || {
                let t = std::time::Instant::now();
                let res = build_setup(&lib2, &r2, key, color);
                log::info!("OCIO {} -> {} / {}: built in {:?}", r2.input.label(), r2.display.label(), r2.view, t.elapsed());
                let _ = tx.send(res);
            });
            self.building = Some((key, rx));
        }
        None
    }
}

/// OCIO's GLSL and textures as the renderer takes them.
pub fn to_render(s: brp_ocio::Shader) -> brp_render::OcioShader {
    brp_render::OcioShader {
        glsl: s.glsl,
        textures: s
            .textures
            .into_iter()
            .map(|t| brp_render::OcioTexture { binding: t.binding, dims: t.dims, w: t.w, h: t.h, d: t.d, channels: t.channels, linear: t.linear, data: t.data })
            .collect(),
        from_source: None,
    }
}

/// OCIO's input transform (to the effects' working space, linear Rec.2020) and the
/// rest of the conversion from there, decoding the effect chain's pictures (in the
/// file's own encoding `color`) first (DESIGN.md §7d).
fn split_shaders(src: &brp_ocio::Config, input: &str, dst: &brp_ocio::Config, target: Target<'_>, to_xyz: bool, color: &ColorInfo, set: u32) -> anyhow::Result<(brp_render::OcioShader, brp_render::OcioShader)> {
    use brp_ocio::Part;
    let pre = brp_ocio::shader_part(src, input, dst, target, false, Part::In, set, 1)?;
    let post = brp_ocio::shader_part(src, input, dst, target, to_xyz, Part::Out, set, 1)?;
    anyhow::ensure!(pre.uniforms == 0 && post.uniforms == 0, "this conversion has dynamic parameters (not supported)");
    let mut post = to_render(post);
    post.from_source = Some(brp_render::workspace::SourceColor::of(color));
    Ok((to_render(pre), post))
}

fn build_setup(lib: &Library, r: &Resolved, key: u64, color: Option<ColorInfo>) -> anyhow::Result<brp_render::OcioSetup> {
    let src = lib.get(r.input.source).ok_or_else(|| anyhow::anyhow!("config not loaded"))?;
    let dst = lib.get(r.display.source).ok_or_else(|| anyhow::anyhow!("config not loaded"))?;
    let target = Target::Display { display: &r.display.name, view: &r.view };
    let direct = brp_ocio::shader(src, &r.input.name, dst, target, false, brp_render::ocio::OCIO_SET, 1)?;
    let xyz = brp_ocio::shader(src, &r.input.name, dst, target, true, brp_render::ocio::OCIO_SET, 1)?;
    anyhow::ensure!(direct.uniforms == 0 && xyz.uniforms == 0, "this conversion has dynamic parameters (not supported)");
    let hdr_display = matches!(auto::encoding(lib, &r.display, true), auto::Encoding::Pq | auto::Encoding::Hlg);
    // With effects: split at the effects' working space. When it cannot be (a data
    // input, a config without interchange roles) effects work on the player's own
    // decoding of the file, as without OCIO.
    let split = color.and_then(|c| {
        let r2 = (|| -> anyhow::Result<brp_render::OcioSplit> {
            let (pre, direct) = split_shaders(src, &r.input.name, dst, target, false, &c, brp_render::ocio::OCIO_SET)?;
            let (_, xyz) = split_shaders(src, &r.input.name, dst, target, true, &c, brp_render::ocio::OCIO_SET)?;
            Ok(brp_render::OcioSplit { pre, direct, xyz })
        })();
        r2.map_err(|e| log::warn!("OCIO: effects keep the player's decoding: {e:#}")).ok()
    });
    Ok(brp_render::OcioSetup { direct: to_render(direct), xyz: to_render(xyz), hdr_display, split, key })
}

/// The export's OCIO (DESIGN.md §7d): the file's colour space through the output
/// target (and the view, for a display), and how the output file is tagged.
#[derive(Clone)]
pub struct ExportOcio {
    /// The conversion of each exported picture: the whole one, or with `pre` its
    /// second half (from the file's own encoding of OCIO's linear light).
    pub shader: brp_render::OcioShader,
    /// The same on the CPU (`--verify`), from what `shader` takes: with `pre`, the
    /// player's linear light (`brp_render::workspace::SourceColor::source_to_linear`
    /// of the picture first, `shader.from_source`).
    pub cpu: Arc<brp_ocio::Cpu>,
    /// With effects: OCIO's input transform, run on the decoded frames before the
    /// stack (DESIGN.md §7d).
    pub pre: Option<brp_render::OcioShader>,
    pub encoding: auto::Encoding,
    pub label: String,
}

/// What an export of kind `kind` writes with OCIO on: the target and its conversion.
#[allow(clippy::too_many_arguments)]
/// `effects`: the export has effects; the conversion is then split at their working
/// space, as in the window (DESIGN.md §7d).
pub fn export_ocio(lib: &Library, o: &OcioChoices, s: &crate::settings::Settings, info: &MediaInfo, kind: auto::Output, effects: bool) -> anyhow::Result<ExportOcio> {
    let media = media_of(info);
    let probe = Ocio { enabled: true, input: o.input.clone(), display: o.display.clone(), view: o.view.clone(), output: o.output.clone(), lib: None, custom: None, loading: None, shown: None, building: None, error: None };
    // The view is the window's (resolved on the output display when it is one).
    let r = probe.resolve(lib, s, media, Screen::Sdr).ok_or_else(|| anyhow::anyhow!("no OCIO colour space for this file"))?;
    let target = probe.resolve_output(lib, s, kind).ok_or_else(|| anyhow::anyhow!("no OCIO output for this format"))?;
    let src = lib.get(r.input.source).ok_or_else(|| anyhow::anyhow!("config not loaded"))?;
    // With effects, split as the window does (a failure: the whole conversion, effects
    // on the player's decoding).
    let split = |dst: &brp_ocio::Config, t: Target<'_>| -> Option<(brp_render::OcioShader, brp_render::OcioShader, brp_ocio::Cpu)> {
        if !effects {
            return None;
        }
        let r2 = (|| -> anyhow::Result<_> {
            let (pre, post) = split_shaders(src, &r.input.name, dst, t, false, &info.color, 1)?;
            let cpu = brp_ocio::Cpu::part(src, &r.input.name, dst, t, false, brp_ocio::Part::Out)?;
            Ok((pre, post, cpu))
        })();
        r2.map_err(|e| log::warn!("export: OCIO not split for effects: {e:#}")).ok()
    };
    let whole = |dst: &brp_ocio::Config, t: Target<'_>| -> anyhow::Result<(brp_render::OcioShader, brp_ocio::Cpu)> {
        let sh = brp_ocio::shader(src, &r.input.name, dst, t, false, 1, 1)?;
        anyhow::ensure!(sh.uniforms == 0, "this conversion has dynamic parameters (not supported)");
        Ok((to_render(sh), brp_ocio::Cpu::new(src, &r.input.name, dst, t, false)?))
    };
    let mut pre = None;
    let (shader, cpu, encoding, label) = match &target {
        OutputTarget::Display(d) | OutputTarget::DisplayView(d, _) => {
            let view = match (&target, &o.view) {
                (OutputTarget::DisplayView(_, v), _) => Some(v.clone()),
                (_, Pick::Auto) => auto::view(lib, d, media),
                _ => auto::view_named(lib, d, &r.view, media),
            }
            .ok_or_else(|| anyhow::anyhow!("display {} has no views", d.label()))?;
            let dst = lib.get(d.source).ok_or_else(|| anyhow::anyhow!("config not loaded"))?;
            let t = Target::Display { display: &d.name, view: &view };
            let (sh, cpu) = match split(dst, t) {
                Some((p, post, cpu)) => {
                    pre = Some(p);
                    (post, cpu)
                }
                None => whole(dst, t)?,
            };
            (sh, cpu, auto::encoding(lib, d, true), format!("{} → {} / {view}", r.input.label(), d.label()))
        }
        OutputTarget::Space(c) => {
            let dst = lib.get(c.source).ok_or_else(|| anyhow::anyhow!("config not loaded"))?;
            let t = Target::Space(&c.name);
            let (sh, cpu) = match split(dst, t) {
                Some((p, post, cpu)) => {
                    pre = Some(p);
                    (post, cpu)
                }
                None => whole(dst, t)?,
            };
            (sh, cpu, auto::encoding(lib, c, false), format!("{} → {}", r.input.label(), c.label()))
        }
    };
    let label = if pre.is_some() { format!("{label} (split for effects)") } else { label };
    Ok(ExportOcio { shader, cpu: Arc::new(cpu), pre, encoding, label })

}

/// The Color panel's choices, as an export takes them.
#[derive(Clone, Debug)]
pub struct OcioChoices {
    pub input: Pick<Entry>,
    pub display: Pick<Entry>,
    pub view: Pick<String>,
    pub output: Pick<OutputTarget>,
}

impl Ocio {
    pub fn choices(&self) -> OcioChoices {
        OcioChoices { input: self.input.clone(), display: self.display.clone(), view: self.view.clone(), output: self.output.clone() }
    }

    /// The configs if already loaded (does not start loading).
    pub fn loaded(&self) -> Option<Arc<Library>> {
        self.lib.clone()
    }
}

/// OCIO's errors as the panel shows them: the one about mixing configs explained.
pub fn friendly(e: anyhow::Error) -> anyhow::Error {
    let m = format!("{e:#}");
    if m.contains("interchange") {
        return anyhow::anyhow!("These two configs cannot be mixed: one has no interchange roles (aces_interchange, cie_xyz_d65_interchange), as older configs often do. Pick the input, display and output from the same config. (OCIO: {m})");
    }
    e
}
