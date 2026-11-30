//! Projects (`.brpproj`): a video with its effects, OpenColorIO choices, In/Out,
//! position, EXR layer and deinterlacing, in a JSON file (DESIGN.md §9b). This is the
//! file itself; `session` opens and saves them in the player window.
//!
//! The video (and an OCIO config of one's own) is kept by absolute path and relative to
//! the project's folder, so a project moved along with its video still finds it.

use crate::color::OcioState;
use crate::i18n::Lang;
use crate::player::DeintMode;
use crate::settings::{deint_from_name, deint_name};
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};

pub const EXT: &str = "brpproj";
/// Format version written. Files of a later one are refused; unknown keys are ignored.
pub const VERSION: u64 = 1;

/// A file a project refers to: as it was, and from the project's folder.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FileRef {
    pub path: String,
    pub relative: Option<String>,
}

impl FileRef {
    pub fn new(path: &str) -> FileRef {
        FileRef { path: path.to_string(), relative: None }
    }

    fn to_json(&self, dir: &Path) -> Value {
        json!({ "path": self.path, "relative": relative(&self.path, dir) })
    }

    fn from_json(v: &Value) -> Option<FileRef> {
        Some(FileRef { path: v["path"].as_str()?.to_string(), relative: v["relative"].as_str().map(str::to_string) })
    }

    /// Where the file is now: the original place, else the same place relative to the
    /// project (in `dir`), else next to the project. None: not found.
    pub fn find(&self, dir: &Path) -> Option<String> {
        if media_exists(&self.path) {
            return Some(self.path.clone());
        }
        let rel = self.relative.as_ref().map(|r| plain(&dir.join(r)));
        let beside = file_name(&self.path).map(|n| dir.join(n));
        [rel, beside].into_iter().flatten().map(|p| p.to_string_lossy().into_owned()).find(|p| media_exists(p))
    }
}

/// The last part of a path, whichever separators it has.
pub fn file_name(path: &str) -> Option<&str> {
    path.rsplit(['/', '\\']).next().filter(|n| !n.is_empty())
}

/// `path` can be opened as media: a file, a folder (image sequence), an FFmpeg pattern
/// in an existing folder, or an address.
fn media_exists(path: &str) -> bool {
    let p = Path::new(path);
    p.exists() || path.contains("://") || (path.contains('%') && p.parent().is_some_and(Path::is_dir))
}

/// `path` with its "." and ".." worked out (without touching the disk).
fn plain(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            c => out.push(c),
        }
    }
    out
}

/// `path` from the folder `dir`, with "/" separators. None: on another drive.
fn relative(path: &str, dir: &Path) -> Option<String> {
    if path.contains("://") {
        return None;
    }
    let abs = |p: &Path| std::path::absolute(p).ok().map(|p| plain(&p));
    let (to, from) = (abs(Path::new(path))?, abs(dir)?);
    let (a, b): (Vec<Component>, Vec<Component>) = (to.components().collect(), from.components().collect());
    let same = |x: &Component, y: &Component| if cfg!(windows) { x.as_os_str().eq_ignore_ascii_case(y.as_os_str()) } else { x == y };
    let n = a.iter().zip(&b).take_while(|(x, y)| same(x, y)).count();
    if !a[..n].iter().any(|c| matches!(c, Component::RootDir)) {
        return None;
    }
    let up = b[n..].iter().map(|_| "..".to_string());
    let down = a[n..].iter().map(|c| c.as_os_str().to_string_lossy().into_owned());
    Some(up.chain(down).collect::<Vec<_>>().join("/"))
}

/// The two paths are the same file as written (case ignored on Windows).
pub fn same_path(a: &str, b: &str) -> bool {
    let norm = |p: &str| std::path::absolute(p).map(|p| plain(&p)).unwrap_or_else(|_| p.into());
    let (a, b) = (norm(a), norm(b));
    if cfg!(windows) { a.as_os_str().eq_ignore_ascii_case(b.as_os_str()) } else { a == b }
}

/// `path` names a project file.
pub fn is_project(path: &str) -> bool {
    Path::new(path).extension().is_some_and(|e| e.eq_ignore_ascii_case(EXT))
}

/// Why a project could not be read.
#[derive(Debug, PartialEq)]
pub enum LoadError {
    /// The file cannot be read (gone, no permission).
    Read(String),
    /// Damaged, or cut short.
    Corrupt(String),
    /// JSON, but no project.
    NotProject,
    /// Made by a later version of the player (its format version).
    Newer(u64),
}

impl LoadError {
    pub fn text(&self, l: Lang) -> String {
        match self {
            LoadError::Read(e) => format!("{}\n{e}", l.t("proj_unreadable")),
            LoadError::Corrupt(e) => format!("{}\n{e}", l.t("proj_corrupt")),
            LoadError::NotProject => l.t("proj_not_project").to_string(),
            LoadError::Newer(_) => l.t("proj_newer").to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Project {
    pub video: FileRef,
    /// EXR: the layer shown.
    pub layer: Option<String>,
    /// The stack as presets keep it (`Effects::to_json`), and all of it switched off.
    pub effects: Vec<Value>,
    pub bypass: bool,
    pub ocio: OcioState,
    /// Where `ocio.config` is (as loaded).
    pub config: Option<FileRef>,
    /// In and Out frames (None: the clip's own start and end).
    pub in_point: Option<i64>,
    pub out_point: Option<i64>,
    pub position: i64,
    /// Deinterlacing, and to field rate.
    pub deint: Option<(DeintMode, bool)>,
    /// A restart's own state (`session`): project files have none.
    pub session: Option<Value>,
}

impl Project {
    /// The same but for what is no change to save: the position, and where files are
    /// from the project.
    pub fn same_work(&self, o: &Project) -> bool {
        let key = |p: &Project| Project { position: 0, config: None, session: None, video: FileRef::new(&p.video.path), ..p.clone() };
        key(self) == key(o)
    }

    /// The file's contents, for a project in the folder `dir`.
    pub fn to_json(&self, dir: &Path) -> Value {
        let o = &self.ocio;
        let mut v = json!({
            "brp_project": VERSION,
            "app": env!("CARGO_PKG_VERSION"),
            "video": self.video.to_json(dir),
            "layer": self.layer,
            "effects": self.effects,
            "effects_off": self.bypass,
            "ocio": {
                "enabled": o.enabled,
                "input": o.input,
                "display": o.display,
                "view": o.view,
                "output": o.output,
                "config": o.config.as_ref().map(|c| FileRef::new(c).to_json(dir)),
            },
            "in": self.in_point,
            "out": self.out_point,
            "position": self.position,
        });
        if let Some((m, field_rate)) = self.deint {
            v["deinterlace"] = deint_name(m).into();
            v["field_rate"] = field_rate.into();
        }
        if let Some(s) = &self.session {
            v["session"] = s.clone();
        }
        v
    }

    pub fn from_json(v: &Value) -> Result<Project, LoadError> {
        match v["brp_project"].as_u64() {
            None | Some(0) => return Err(LoadError::NotProject),
            Some(n) if n > VERSION => return Err(LoadError::Newer(n)),
            Some(_) => {}
        }
        let video = FileRef::from_json(&v["video"]).filter(|f| !f.path.is_empty()).ok_or_else(|| LoadError::Corrupt("video".into()))?;
        let effects = match &v["effects"] {
            Value::Null => Vec::new(),
            e => e.as_array().cloned().ok_or_else(|| LoadError::Corrupt("effects".into()))?,
        };
        let o = &v["ocio"];
        let s = |v: &Value| v.as_str().filter(|s| !s.is_empty()).map(str::to_string);
        let config = FileRef::from_json(&o["config"]);
        Ok(Project {
            video,
            layer: s(&v["layer"]),
            effects,
            bypass: v["effects_off"].as_bool().unwrap_or(false),
            ocio: OcioState {
                enabled: o["enabled"].as_bool().unwrap_or(false),
                input: s(&o["input"]),
                display: s(&o["display"]),
                view: s(&o["view"]),
                output: s(&o["output"]),
                config: config.as_ref().map(|c| c.path.clone()),
            },
            config,
            in_point: v["in"].as_i64().filter(|f| *f >= 0),
            out_point: v["out"].as_i64().filter(|f| *f >= 0),
            position: v["position"].as_i64().unwrap_or(0).max(0),
            deint: v["deinterlace"].as_str().map(|m| (deint_from_name(Some(m)), v["field_rate"].as_bool().unwrap_or(true))),
            session: v.get("session").cloned(),
        })
    }

    pub fn load(path: &Path) -> Result<Project, LoadError> {
        let bytes = std::fs::read(path).map_err(|e| LoadError::Read(e.to_string()))?;
        // Windows' editors may put a BOM before it.
        let text = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
        Project::from_json(&serde_json::from_slice(text).map_err(|e| LoadError::Corrupt(e.to_string()))?)
    }

    /// Write the project: whole into a file next to it, which then takes its place, so
    /// a failure halfway leaves the previous one as it was.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        use std::io::Write;
        let text = serde_json::to_string_pretty(&self.to_json(&folder(path)))?;
        let mut name = path.file_name().unwrap_or_default().to_os_string();
        name.push(format!(".{}.tmp", std::process::id()));
        let tmp = path.with_file_name(name);
        let write = || -> std::io::Result<()> {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(text.as_bytes())?;
            f.sync_all()?;
            drop(f);
            std::fs::rename(&tmp, path)
        };
        write().inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
    }
}

/// The folder a project is in.
pub fn folder(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    abs.parent().map(Path::to_path_buf).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::AiKind;
    use crate::color::{Ocio, Pick};
    use crate::effects::Effects;
    use crate::settings::Settings;

    /// An empty folder of this test's own.
    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("brp-project-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn touch(p: &Path) -> String {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"x").unwrap();
        p.to_string_lossy().into_owned()
    }

    fn sample(video: &str) -> Project {
        let mut fx = Effects::default();
        fx.add_ai(AiKind::Denoise);
        let id = fx.add_ai(AiKind::Upscale);
        fx.list.iter_mut().find(|e| e.spec.id == id).unwrap().spec.enabled = false;
        fx.list[0].spec.params[0] = 0.375;
        Project {
            video: FileRef::new(video),
            layer: Some("ViewLayer.Combined".into()),
            effects: fx.to_json(),
            bypass: true,
            ocio: OcioState {
                enabled: true,
                input: Some("maya:ACEScg".into()),
                display: Some("ocio:sRGB - Display".into()),
                view: Some("ACES 2.0 - SDR 100 nits (Rec.709)".into()),
                output: Some("view:blender:sRGB|AgX".into()),
                config: None,
            },
            config: None,
            in_point: Some(12),
            out_point: Some(340),
            position: 57,
            deint: Some((DeintMode::Bwdif, false)),
            session: None,
        }
    }

    /// Everything saved comes back; saving again replaces the file and leaves no other.
    #[test]
    fn saved_project_comes_back() {
        let d = dir("roundtrip");
        let video = touch(&d.join("clip ação.mov"));
        let path = d.join("a.brpproj");
        std::fs::write(&path, "old").unwrap();
        let p = sample(&video);
        p.save(&path).unwrap();
        p.save(&path).unwrap();
        let q = Project::load(&path).unwrap();
        assert_eq!(q, Project { video: FileRef { path: video, relative: Some("clip ação.mov".into()) }, ..p.clone() });
        assert!(p.same_work(&q));
        assert!(!p.same_work(&Project { bypass: false, ..q.clone() }));
        assert!(p.same_work(&Project { position: 99, ..q }));
        let names: Vec<_> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names.len(), 2, "{names:?}");
        // The stack itself: kinds, order, on/off, parameters.
        let mut fx = Effects::default();
        assert!(fx.load_json(&p.effects).is_empty());
        assert_eq!(fx.to_json(), p.effects);
        assert!(!fx.list[1].spec.enabled);
        assert_eq!(fx.list[0].spec.params[0], 0.375);
        let _ = std::fs::remove_dir_all(d);
    }

    /// A save that cannot be done leaves what was there, and nothing else.
    #[test]
    fn failed_save_keeps_the_old_file() {
        let d = dir("atomic");
        // A folder in the file's place: the last step (taking its place) fails.
        let path = d.join("a.brpproj");
        touch(&path.join("inside"));
        assert!(sample("x.mov").save(&path).is_err());
        assert!(path.join("inside").exists());
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(d);
    }

    /// The video: where it was; then (moved with the project) relative to it; then next
    /// to the project; else it is missing and is asked for. Relinked and saved, it is
    /// found.
    #[test]
    fn video_is_found_missing_or_relinked() {
        let d = dir("relink");
        let video = touch(&d.join("show/media/clip.mov"));
        let path = d.join("show/projects/a.brpproj");
        touch(&path);
        sample(&video).save(&path).unwrap();
        let p = Project::load(&path).unwrap();
        assert_eq!(p.video.relative.as_deref(), Some("../media/clip.mov"));
        assert_eq!(p.video.find(&folder(&path)), Some(video));
        // The whole folder moved.
        std::fs::rename(d.join("show"), d.join("moved")).unwrap();
        let path = d.join("moved/projects/a.brpproj");
        let p = Project::load(&path).unwrap();
        let found = p.video.find(&folder(&path)).unwrap();
        assert!(same_path(&found, &d.join("moved/media/clip.mov").to_string_lossy()), "{found}");
        // Only the video moved: missing.
        std::fs::rename(d.join("moved/media"), d.join("away")).unwrap();
        assert_eq!(p.video.find(&folder(&path)), None);
        // Put next to the project.
        let beside = touch(&d.join("moved/projects/clip.mov"));
        assert!(same_path(&p.video.find(&folder(&path)).unwrap(), &beside));
        std::fs::remove_file(&beside).unwrap();
        // Relinked: a change to save; saved, found where it is now.
        let now = d.join("away/clip.mov").to_string_lossy().into_owned();
        let relinked = Project { video: FileRef::new(&now), ..p.clone() };
        assert!(!relinked.same_work(&p));
        relinked.save(&path).unwrap();
        let p = Project::load(&path).unwrap();
        assert_eq!(p.video.find(&folder(&path)), Some(now));
        assert_eq!(p.video.relative.as_deref(), Some("../../away/clip.mov"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn relative_paths() {
        if cfg!(windows) {
            assert_eq!(relative("C:\\a\\b\\v.mp4", Path::new("C:\\a\\b")).as_deref(), Some("v.mp4"));
            assert_eq!(relative("C:\\A\\x\\v.mp4", Path::new("c:\\a\\b\\c")).as_deref(), Some("../../x/v.mp4"));
            assert_eq!(relative("D:\\v.mp4", Path::new("C:\\a")), None);
            assert_eq!(relative("\\\\server\\share\\v.mp4", Path::new("C:\\a")), None);
            assert!(same_path("C:\\a\\..\\V.mp4", "c:/v.mp4"));
        }
        assert_eq!(relative("http://host/v.mp4", Path::new("C:\\a")), None);
        assert_eq!(file_name("C:\\a/b\\v.mp4"), Some("v.mp4"));
        assert!(is_project("C:/a.BRPPROJ") && !is_project("a.json"));
    }

    /// Damaged files, other JSON and later versions each say what is wrong.
    #[test]
    fn bad_files_are_told_apart() {
        let d = dir("bad");
        let f = d.join("a.brpproj");
        let load = |text: &str| {
            std::fs::write(&f, text).unwrap();
            Project::load(&f)
        };
        let good = serde_json::to_string(&sample("C:/v.mp4").to_json(&d)).unwrap();
        assert!(load(&format!("\u{feff}{good}")).is_ok());
        assert!(matches!(load(&good[..good.len() / 2]), Err(LoadError::Corrupt(_))));
        assert!(matches!(load(""), Err(LoadError::Corrupt(_))));
        assert_eq!(load("{\"brp_effects\":1,\"effects\":[]}"), Err(LoadError::NotProject));
        assert_eq!(load("[1]"), Err(LoadError::NotProject));
        assert_eq!(load(&good.replace("\"brp_project\":1", "\"brp_project\":2")), Err(LoadError::Newer(2)));
        assert!(matches!(load("{\"brp_project\":1}"), Err(LoadError::Corrupt(_))));
        assert!(matches!(load("{\"brp_project\":1,\"video\":{\"path\":\"a\"},\"effects\":3}"), Err(LoadError::Corrupt(_))));
        // Only the video: the rest as for a new one; unknown keys are ignored.
        let p = load("{\"brp_project\":1,\"video\":{\"path\":\"a\"},\"new_thing\":{}}").unwrap();
        assert!(p.effects.is_empty() && p.ocio == OcioState::default() && p.in_point.is_none() && p.deint.is_none());
        std::fs::remove_file(&f).unwrap();
        assert!(matches!(Project::load(&f), Err(LoadError::Read(_))));
        for l in [Lang::En, Lang::Pt] {
            for e in [LoadError::Read("x".into()), LoadError::Corrupt("x".into()), LoadError::NotProject, LoadError::Newer(2)] {
                assert!(e.text(l).len() > 10);
            }
        }
        let _ = std::fs::remove_dir_all(d);
    }

    /// Effects that are gone are named and the rest loads.
    #[test]
    fn missing_effects_are_named() {
        let mut with = vec![json!({ "file": "Gone_for_sure_1.glsl", "path": "C:/nowhere/Gone_for_sure_1.glsl", "enabled": true, "params": {} })];
        with.extend(sample("a").effects);
        with.push(json!({ "ai": "not-an-ai-effect" }));
        let mut fx = Effects::default();
        assert_eq!(fx.load_json(&with), ["Gone_for_sure_1.glsl", "not-an-ai-effect"]);
        assert_eq!(fx.list.len(), 2);
    }

    /// A new video: no effects (undo brings them back) and OCIO off, its choices as at
    /// start.
    #[test]
    fn new_video_resets_effects_and_ocio() {
        let mut fx = Effects::default();
        fx.load_json(&sample("a").effects);
        fx.set_bypass(true);
        fx.dirty = false;
        assert!(fx.reset());
        assert!(fx.list.is_empty() && !fx.bypass && fx.dirty && fx.selected.is_none());
        assert!(!fx.reset());
        fx.undo();
        assert_eq!(fx.list.len(), 2);

        let s = Settings { ocio_input: Some("maya:ACEScg".into()), ..Default::default() };
        let mut o = Ocio::new(&s);
        o.restore(&sample("a").ocio);
        assert!(o.enabled && matches!(o.view, Pick::Manual(_)));
        assert!(o.reset(&s));
        assert!(!o.enabled && o.input == Pick::Default && o.display == Pick::Auto && o.view == Pick::Auto && o.output == Pick::Auto);
        assert!(!o.reset(&s));
    }

    /// OCIO choices come back as they were; "(Default)" as what it stood for; a config
    /// of one's own is kept only when a choice uses it.
    #[test]
    fn ocio_choices_come_back() {
        let s = Settings { ocio_input: Some("maya:ACEScg".into()), ocio_custom: Some("C:/my.ocio".into()), ..Default::default() };
        let mut o = Ocio::new(&s);
        o.enabled = true;
        let st = o.state(&s);
        assert_eq!(st, OcioState { enabled: true, input: Some("maya:ACEScg".into()), ..Default::default() });
        let mut o2 = Ocio::new(&Settings::default());
        o2.restore(&st);
        assert_eq!(o2.state(&Settings::default()), st);
        for out in ["view:custom:sRGB|AgX", "space:custom:Linear", "display:custom:sRGB"] {
            o2.restore(&OcioState { enabled: true, output: Some(out.into()), ..Default::default() });
            assert!(matches!(o2.output, Pick::Manual(_)));
            assert_eq!(o2.state(&s).config.as_deref(), Some("C:/my.ocio"), "{out}");
        }
        o2.restore(&OcioState { input: Some("nonsense".into()), output: Some("view:x".into()), ..Default::default() });
        assert!(o2.input == Pick::Auto && o2.output == Pick::Auto);
    }

    #[test]
    fn deint_names() {
        for m in [DeintMode::Auto, DeintMode::Off, DeintMode::Best, DeintMode::Nnedi, DeintMode::Bwdif] {
            assert_eq!(deint_from_name(Some(deint_name(m))), m);
        }
    }
}
