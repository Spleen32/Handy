//! Speaker labels for file transcripts: who spoke when (diarization, with the
//! Sortformer model loaded in Handy's process on CPU, or a meeting transcript
//! such as Teams' .vtt), matched to the transcript's timed words to make
//! lines like "Speaker 1: ...".

pub mod vtt;

use anyhow::{anyhow, Result};
use log::info;
use serde::{Deserialize, Serialize};
use specta::Type;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::Instant;

use transcribe_cpp::{
    Backend, DiarizeExtension, DiarizeOptions, DiarizeSessionOptions, Model, ModelOptions,
    SortformerDiarizeOptions, SortformerPreset,
};

use crate::audio_toolkit::cpu_engine::init_cpu_backends;

/// A piece of transcript text (usually one word) with its place on the
/// recording's timeline, in milliseconds from the start of the file.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedText {
    pub t0_ms: i64,
    pub t1_ms: i64,
    pub text: String,
}

/// One stretch of time in which one speaker talks. `speaker` is 1-based.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Turn {
    pub t0_ms: i64,
    pub t1_ms: i64,
    pub speaker: u32,
}

/// One line of a speaker-labelled transcript: a caption-sized stretch of
/// one speaker's talk. Consecutive lines of one speaker read as one
/// paragraph. `speaker` is 1-based, numbered in order of first appearance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct SpeakerLine {
    pub speaker: u32,
    /// When the line starts, in milliseconds from the start of the file.
    pub start_ms: i64,
    /// When it ends; 0 for lines saved before end times were kept.
    #[serde(default)]
    pub end_ms: i64,
    pub text: String,
}

/// A pause longer than this starts a new line.
const LINE_PAUSE_MS: i64 = 1500;
/// A line this long ends at the next sentence end…
const LINE_SENTENCE_MS: i64 = 6000;
/// …and one this long ends at the next word.
const LINE_MAX_MS: i64 = 15000;

/// Whether `piece`, by the same speaker, continues `line` rather than
/// starting a new one.
fn continues(line: &SpeakerLine, piece: &TimedText) -> bool {
    let long = piece.t0_ms - line.start_ms;
    let sentence_ended = line
        .text
        .trim_end()
        .ends_with(['.', '?', '!', '\u{3002}', '\u{ff1f}', '\u{ff01}']);
    piece.t0_ms - line.end_ms <= LINE_PAUSE_MS
        && long < LINE_MAX_MS
        && !(long >= LINE_SENTENCE_MS && sentence_ended)
}

/// Who spoke when, with the speakers' names when known.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeakerTurns {
    /// Sorted by start time.
    pub turns: Vec<Turn>,
    /// Names by the turns' speaker numbers.
    pub names: BTreeMap<u32, String>,
    /// Whether the turns come from another clock (a meeting transcript) and
    /// may need shifting to line up with the recording.
    pub align: bool,
}

/// Who spoke when in 16 kHz mono `pcm`, using the diarization model at
/// `model_path`. Turns come back sorted by start time.
pub fn diarize(model_path: &Path, pcm: &[f32]) -> Result<Vec<Turn>> {
    init_cpu_backends()?;
    let started = Instant::now();
    let model = Model::load_with(
        model_path,
        &ModelOptions {
            backend: Backend::Cpu,
            device: None,
            ..Default::default()
        },
    )
    .map_err(|e| anyhow!("Failed to load the speaker model: {e}"))?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8) as i32)
        .unwrap_or(0);
    let mut session = model
        .diarize_session_with(&DiarizeSessionOptions { n_threads: threads })
        .map_err(|e| anyhow!("Model is not a speaker model: {e}"))?;
    let options = DiarizeOptions {
        family: Some(DiarizeExtension::Sortformer(SortformerDiarizeOptions {
            // The offline operating point: it hears ~30 s ahead, which a
            // whole file allows.
            preset: Some(SortformerPreset::VeryHighLatency),
        })),
    };
    let segments = session
        .run(pcm, &options)
        .map_err(|e| anyhow!("Speaker detection failed: {e}"))?;
    let mut turns: Vec<Turn> = segments
        .into_iter()
        .filter(|s| s.t1_ms > s.t0_ms && s.speaker_id > 0)
        .map(|s| Turn {
            t0_ms: s.t0_ms,
            t1_ms: s.t1_ms,
            speaker: s.speaker_id as u32,
        })
        .collect();
    turns.sort_by_key(|t| (t.t0_ms, t.t1_ms));
    info!(
        "Found {} speaker turns in {:.1}s of audio in {:.1}s",
        turns.len(),
        pcm.len() as f64 / 16_000.0,
        started.elapsed().as_secs_f64()
    );
    Ok(turns)
}

/// The speaker heard most during `[t0, t1]`, or `None` when nobody is.
fn speaker_during(turns: &[Turn], t0: i64, t1: i64) -> Option<u32> {
    let mut heard: HashMap<u32, i64> = HashMap::new();
    for turn in turns {
        let overlap = t1.min(turn.t1_ms) - t0.max(turn.t0_ms);
        // A zero-length word still counts when it sits inside a turn.
        if overlap > 0 || (t0 == t1 && turn.t0_ms <= t0 && t0 <= turn.t1_ms) {
            *heard.entry(turn.speaker).or_default() += overlap.max(1);
        }
    }
    heard
        .into_iter()
        .max_by_key(|&(speaker, ms)| (ms, std::cmp::Reverse(speaker)))
        .map(|(speaker, _)| speaker)
}

/// The speaker whose turn is closest in time to `[t0, t1]`.
fn nearest_speaker(turns: &[Turn], t0: i64, t1: i64) -> Option<u32> {
    turns
        .iter()
        .min_by_key(|turn| {
            if turn.t1_ms < t0 {
                t0 - turn.t1_ms
            } else if turn.t0_ms > t1 {
                turn.t0_ms - t1
            } else {
                0
            }
        })
        .map(|turn| turn.speaker)
}

/// Give each timed piece of text a speaker from `who`, and join runs of the
/// same speaker into lines; returns them with the speakers' names. Meeting
/// transcript turns are first shifted to line up with the recording.
pub fn assign(
    pieces: &[TimedText],
    who: &SpeakerTurns,
) -> (Vec<SpeakerLine>, BTreeMap<u32, String>) {
    let shifted;
    let turns = if who.align {
        let offset = vtt::best_offset(pieces, &who.turns);
        info!("Meeting transcript lines up with the recording at {offset} ms");
        shifted = who
            .turns
            .iter()
            .map(|t| Turn {
                t0_ms: t.t0_ms + offset,
                t1_ms: t.t1_ms + offset,
                speaker: t.speaker,
            })
            .collect::<Vec<_>>();
        &shifted
    } else {
        &who.turns
    };
    let (lines, renumbered) = label_renumbered(pieces, turns);
    let names = renumbered
        .into_iter()
        .filter_map(|(original, new)| Some((new, who.names.get(&original)?.clone())))
        .collect();
    (lines, names)
}

/// Give each timed piece of text a speaker, and join runs of the same
/// speaker into lines. Speakers are renumbered 1, 2, 3… in the order they
/// first speak. Empty when there are no turns to go by.
#[cfg(test)]
fn label(pieces: &[TimedText], turns: &[Turn]) -> Vec<SpeakerLine> {
    label_renumbered(pieces, turns).0
}

/// [`label`], with the map from the turns' speaker numbers to the lines'.
fn label_renumbered(pieces: &[TimedText], turns: &[Turn]) -> (Vec<SpeakerLine>, HashMap<u32, u32>) {
    if turns.is_empty() {
        return (Vec::new(), HashMap::new());
    }
    // Pieces with their own leading spaces (Whisper's " word") are joined
    // as they are; otherwise with a space between them.
    let spaced = pieces
        .iter()
        .any(|p| p.text.starts_with(char::is_whitespace));

    let mut renumbered: HashMap<u32, u32> = HashMap::new();
    let mut lines: Vec<SpeakerLine> = Vec::new();
    let mut previous: Option<u32> = None;
    for piece in pieces {
        if piece.text.trim().is_empty() {
            continue;
        }
        // In a pause, the last speaker is still talking until someone
        // else is heard.
        let model_speaker = speaker_during(turns, piece.t0_ms, piece.t1_ms)
            .or(previous)
            .or_else(|| nearest_speaker(turns, piece.t0_ms, piece.t1_ms))
            .unwrap_or(1);
        previous = Some(model_speaker);
        let next = renumbered.len() as u32 + 1;
        let speaker = *renumbered.entry(model_speaker).or_insert(next);

        match lines.last_mut() {
            Some(line) if line.speaker == speaker && continues(line, piece) => {
                if !spaced {
                    line.text.push(' ');
                }
                line.text.push_str(&piece.text);
                line.end_ms = line.end_ms.max(piece.t1_ms);
            }
            _ => lines.push(SpeakerLine {
                speaker,
                start_ms: piece.t0_ms,
                end_ms: piece.t1_ms.max(piece.t0_ms),
                text: piece.text.clone(),
            }),
        }
    }
    for line in &mut lines {
        line.text = line.text.trim().to_string();
    }
    (lines, renumbered)
}

/// The display name of `speaker`: the name the user gave, else "Speaker N".
pub fn speaker_name(names: &BTreeMap<u32, String>, speaker: u32) -> String {
    names
        .get(&speaker)
        .map(|n| n.trim())
        .filter(|n| !n.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("Speaker {speaker}"))
}

/// The transcript as text, one "Name: words" paragraph each time the
/// speaker changes.
pub fn render(lines: &[SpeakerLine], names: &BTreeMap<u32, String>) -> String {
    let mut paragraphs: Vec<(u32, String)> = Vec::new();
    for line in lines.iter().filter(|line| !line.text.is_empty()) {
        match paragraphs.last_mut() {
            Some((speaker, text)) if *speaker == line.speaker => {
                text.push(' ');
                text.push_str(&line.text);
            }
            _ => paragraphs.push((line.speaker, line.text.clone())),
        }
    }
    paragraphs
        .into_iter()
        .map(|(speaker, text)| format!("{}: {}", speaker_name(names, speaker), text))
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// `HH:MM:SS.mmm`, as WebVTT writes times.
fn vtt_time(ms: i64) -> String {
    let ms = ms.max(0);
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// The transcript as a WebVTT file: one cue per line, with the speaker's
/// name as its voice (`<v Name>`), as Teams writes them. A line saved
/// without an end time ends where the next one starts.
pub fn to_vtt(lines: &[SpeakerLine], names: &BTreeMap<u32, String>) -> String {
    let lines: Vec<&SpeakerLine> = lines.iter().filter(|l| !l.text.is_empty()).collect();
    let mut vtt = String::from("WEBVTT\n");
    for (i, line) in lines.iter().enumerate() {
        let end = if line.end_ms > line.start_ms {
            line.end_ms
        } else {
            lines
                .get(i + 1)
                .map(|next| next.start_ms)
                .filter(|&next| next > line.start_ms)
                .unwrap_or(line.start_ms + 3000)
        };
        // Cue text can't hold "-->" or a raw "<" / "&".
        let escape = |s: &str| {
            s.replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
        };
        vtt.push_str(&format!(
            "\n{}\n{} --> {}\n<v {}>{}</v>\n",
            i + 1,
            vtt_time(line.start_ms),
            vtt_time(end),
            escape(&speaker_name(names, line.speaker)),
            escape(&line.text)
        ));
    }
    vtt
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(t0_ms: i64, t1_ms: i64, text: &str) -> TimedText {
        TimedText {
            t0_ms,
            t1_ms,
            text: text.to_string(),
        }
    }

    fn turn(t0_ms: i64, t1_ms: i64, speaker: u32) -> Turn {
        Turn {
            t0_ms,
            t1_ms,
            speaker,
        }
    }

    /// Runs the real speaker model on a recording. Opt in with
    /// `HANDY_DIARIZER_MODEL` (a Sortformer .gguf) and `HANDY_DIARIZE_WAV`
    /// (16 kHz mono WAV), then `cargo test diarizes_a_real_recording -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn diarizes_a_real_recording() {
        let model = std::env::var("HANDY_DIARIZER_MODEL").expect("HANDY_DIARIZER_MODEL");
        let wav = std::env::var("HANDY_DIARIZE_WAV").expect("HANDY_DIARIZE_WAV");
        let pcm = crate::audio_toolkit::read_wav_samples(&wav).expect("read wav");
        let turns = diarize(Path::new(&model), &pcm).expect("diarize");
        for t in &turns {
            println!("{:>7} - {:>7} ms  speaker {}", t.t0_ms, t.t1_ms, t.speaker);
        }
        assert!(!turns.is_empty());
    }

    #[test]
    fn words_go_to_whoever_is_speaking() {
        let pieces = [
            word(0, 400, " Hello"),
            word(400, 900, " there."),
            word(1200, 1500, " Hi,"),
            word(1500, 1900, " Dana."),
        ];
        let turns = [turn(0, 1000, 3), turn(1100, 2000, 1)];
        let lines = label(&pieces, &turns);
        assert_eq!(
            lines,
            vec![
                SpeakerLine {
                    speaker: 1,
                    start_ms: 0,
                    end_ms: 900,
                    text: "Hello there.".into()
                },
                SpeakerLine {
                    speaker: 2,
                    start_ms: 1200,
                    end_ms: 1900,
                    text: "Hi, Dana.".into()
                },
            ]
        );
    }

    #[test]
    fn a_word_in_a_pause_stays_with_the_last_speaker() {
        let pieces = [word(0, 500, " Yes"), word(1800, 2300, " okay")];
        let turns = [turn(0, 600, 2), turn(5000, 6000, 1)];
        let lines = label(&pieces, &turns);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].text, "Yes okay");
    }

    #[test]
    fn a_word_spanning_two_turns_goes_to_the_one_heard_longer() {
        let pieces = [word(900, 1300, " overlap")];
        let turns = [turn(0, 1000, 1), turn(1000, 2000, 2)];
        // 100 ms of speaker 1, 300 ms of speaker 2: renumbered to 1 as the
        // first to speak in the transcript.
        let lines = label(&pieces, &turns);
        assert_eq!(lines[0].speaker, 1);
        assert_eq!(speaker_during(&turns, 900, 1300), Some(2));
    }

    #[test]
    fn pieces_without_leading_spaces_are_joined_with_spaces() {
        let pieces = [word(0, 100, "good"), word(100, 200, "morning")];
        let lines = label(&pieces, &[turn(0, 300, 1)]);
        assert_eq!(lines[0].text, "good morning");
    }

    #[test]
    fn no_turns_means_no_labels() {
        assert!(label(&[word(0, 100, " hi")], &[]).is_empty());
    }

    fn line(speaker: u32, start_ms: i64, end_ms: i64, text: &str) -> SpeakerLine {
        SpeakerLine {
            speaker,
            start_ms,
            end_ms,
            text: text.into(),
        }
    }

    #[test]
    fn long_talk_is_split_into_caption_lines_at_sentences_and_pauses() {
        let pieces = [
            word(0, 3000, " One two three."),
            word(3000, 6500, " Four five six."),
            // A sentence ended past 6 s: a new line.
            word(6600, 7000, " Seven"),
            // A long pause: a new line.
            word(9000, 9500, " eight."),
        ];
        let lines = label(&pieces, &[turn(0, 10_000, 1)]);
        let spans: Vec<_> = lines.iter().map(|l| (l.start_ms, l.end_ms)).collect();
        assert_eq!(spans, vec![(0, 6500), (6600, 7000), (9000, 9500)]);
        // Still one paragraph on screen.
        assert_eq!(
            render(&lines, &BTreeMap::new()),
            "Speaker 1: One two three. Four five six. Seven eight."
        );
    }

    #[test]
    fn render_uses_given_names_and_falls_back() {
        let lines = vec![line(1, 0, 800, "Hi."), line(2, 900, 1500, "Hello.")];
        let mut names = BTreeMap::new();
        names.insert(1, "Dana".to_string());
        names.insert(2, "  ".to_string());
        assert_eq!(render(&lines, &names), "Dana: Hi.\n\nSpeaker 2: Hello.");
    }

    #[test]
    fn writes_a_vtt_that_reads_back() {
        let lines = vec![
            line(1, 18_620, 24_620, "With the reservation setting."),
            line(2, 3_725_180, 3_725_580, "Yeah <sure> & fine."),
            // Saved before end times: ends where the next line starts.
            line(1, 3_726_000, 0, "Okay."),
            line(2, 3_728_000, 0, "Bye."),
        ];
        let mut names = BTreeMap::new();
        names.insert(1, "Spider Man".to_string());
        let vtt = to_vtt(&lines, &names);
        assert!(vtt.starts_with("WEBVTT\n\n1\n00:00:18.620 --> 00:00:24.620\n<v Spider Man>With the reservation setting.</v>\n"));
        assert!(vtt.contains(
            "01:02:05.180 --> 01:02:05.580\n<v Speaker 2>Yeah &lt;sure&gt; &amp; fine.</v>"
        ));
        assert!(vtt.contains("01:02:06.000 --> 01:02:08.000\n<v Spider Man>Okay.</v>"));
        assert!(vtt.contains("01:02:08.000 --> 01:02:11.000\n<v Speaker 2>Bye.</v>"));

        let cues = vtt::parse(&vtt).unwrap();
        assert_eq!(cues.len(), 4);
        assert_eq!(cues[0].name, "Spider Man");
        assert_eq!((cues[1].start_ms, cues[1].end_ms), (3_725_180, 3_725_580));
    }
}
