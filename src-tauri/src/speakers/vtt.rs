//! Meeting transcripts (WebVTT, as Teams and others export them) as a source
//! of who spoke when: any number of speakers, by their real names.

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::{SpeakerTurns, TimedText, Turn};

/// One cue of a meeting transcript: who talked, from when to when (ms from
/// the start of the transcript).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptCue {
    pub start_ms: i64,
    pub end_ms: i64,
    pub name: String,
}

/// `HH:MM:SS.mmm` or `MM:SS.mmm` (a comma also accepted) in milliseconds.
fn parse_time(text: &str) -> Option<i64> {
    let text = text.trim().replace(',', ".");
    let (clock, fraction) = text.split_once('.').unwrap_or((&text, "0"));
    let parts: Vec<i64> = clock
        .split(':')
        .map(|p| p.parse::<i64>().ok())
        .collect::<Option<_>>()?;
    let seconds = match parts.as_slice() {
        [h, m, s] => h * 3600 + m * 60 + s,
        [m, s] => m * 60 + s,
        _ => return None,
    };
    // ".5" is 500 ms, ".05" 50 ms, ".123456" 123 ms.
    let digits: String = fraction.chars().take(3).collect();
    if !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let ms = format!("{digits:0<3}").parse::<i64>().ok()?;
    Some(seconds * 1000 + ms)
}

/// The speaker of a cue's text: a `<v Name>` voice tag (with or without
/// classes, as in `<v.loud Name>`), else a leading `Name:`.
fn speaker_of(text: &str) -> Option<String> {
    if let Some(start) = text.find("<v") {
        let rest = &text[start + 2..];
        let end = rest.find('>')?;
        let tag = &rest[..end];
        // Skip `.class.class`, then the space before the name.
        let name = tag
            .trim_start_matches(|c: char| c != ' ' && c != '\t')
            .trim();
        return (!name.is_empty()).then(|| name.to_string());
    }
    let (name, _) = text.split_once(':')?;
    let name = name.trim();
    (!name.is_empty() && name.chars().count() <= 60 && !name.contains('<'))
        .then(|| name.to_string())
}

/// The cues of a WebVTT transcript that name a speaker, sorted by start time.
pub fn parse(content: &str) -> Result<Vec<TranscriptCue>> {
    let content = content.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    if !content.trim_start().starts_with("WEBVTT") {
        return Err(anyhow!("This isn't a WebVTT (.vtt) transcript"));
    }
    let mut cues = Vec::new();
    for block in content.split("\n\n") {
        let mut lines = block.lines().skip_while(|line| !line.contains("-->"));
        let Some(timing) = lines.next() else {
            continue;
        };
        let (start, end) = timing.split_once("-->").unwrap_or_default();
        // Cue settings ("align:start ...") may follow the end time.
        let end = end.split_whitespace().next().unwrap_or_default();
        let (Some(start_ms), Some(end_ms)) = (parse_time(start), parse_time(end)) else {
            continue;
        };
        let text = lines.collect::<Vec<_>>().join(" ");
        if let Some(name) = speaker_of(&text) {
            if end_ms > start_ms {
                cues.push(TranscriptCue {
                    start_ms,
                    end_ms,
                    name,
                });
            }
        }
    }
    if cues.is_empty() {
        return Err(anyhow!(
            "The transcript names no speakers (no <v Name> or \"Name:\" lines)"
        ));
    }
    cues.sort_by_key(|c| (c.start_ms, c.end_ms));
    Ok(cues)
}

/// The cues as speaker turns, one speaker number per name in the order they
/// first speak.
pub fn speaker_turns(cues: &[TranscriptCue]) -> SpeakerTurns {
    let mut numbers: BTreeMap<String, u32> = BTreeMap::new();
    let mut names: BTreeMap<u32, String> = BTreeMap::new();
    let mut turns = Vec::with_capacity(cues.len());
    for cue in cues {
        let speaker = match numbers.get(&cue.name) {
            Some(&n) => n,
            None => {
                let n = numbers.len() as u32 + 1;
                numbers.insert(cue.name.clone(), n);
                names.insert(n, cue.name.clone());
                n
            }
        };
        turns.push(Turn {
            t0_ms: cue.start_ms,
            t1_ms: cue.end_ms,
            speaker,
        });
    }
    turns.sort_by_key(|t| (t.t0_ms, t.t1_ms));
    SpeakerTurns {
        turns,
        names,
        align: true,
    }
}

/// Time steps the alignment works in.
const STEP_MS: i64 = 100;
/// How far apart the transcript's and the recording's clocks may be.
const MAX_OFFSET_MS: i64 = 5 * 60 * 1000;

/// Milliseconds to add to the turns' times so they line up best with the
/// timed words (speech in both at the same moments). 0 unless another
/// offset lines up clearly better: the clocks usually agree.
pub fn best_offset(pieces: &[TimedText], turns: &[Turn]) -> i64 {
    let Some(end) = pieces
        .iter()
        .map(|p| p.t1_ms)
        .chain(turns.iter().map(|t| t.t1_ms))
        .max()
    else {
        return 0;
    };
    let max_shift = (MAX_OFFSET_MS / STEP_MS) as usize;
    // Turns are drawn with room on both sides for shifting.
    let len = (end / STEP_MS) as usize + 1;
    let mut talk = vec![false; len + 2 * max_shift];
    for t in turns {
        let from = (t.t0_ms.max(0) / STEP_MS) as usize;
        let to = (t.t1_ms.max(0) / STEP_MS) as usize;
        for slot in &mut talk[from + max_shift..=to.min(len - 1) + max_shift] {
            *slot = true;
        }
    }
    // The steps where a word is being said.
    let mut speech: Vec<usize> = Vec::new();
    for p in pieces {
        let from = (p.t0_ms.max(0) / STEP_MS) as usize;
        let to = (p.t1_ms.max(0) / STEP_MS) as usize;
        speech.extend(from..=to.min(len - 1));
    }
    speech.sort_unstable();
    speech.dedup();
    if speech.is_empty() {
        return 0;
    }

    // Shifting the turns later by `s` steps: the turn at step i now sits
    // at i + s, so a word at step w meets the turn drawn at w - s.
    let score = |s: isize| -> usize {
        speech
            .iter()
            .filter(|&&w| talk[(w as isize + max_shift as isize - s) as usize])
            .count()
    };
    let unshifted = score(0);
    let best_of = |shifts: &mut dyn Iterator<Item = isize>| {
        shifts
            .map(|s| (s, score(s)))
            .max_by_key(|&(s, n)| (n, std::cmp::Reverse(s.abs())))
            .unwrap_or((0, unshifted))
    };
    // Whole seconds first, then every step around the best second.
    let limit = max_shift as isize;
    let coarse = 1000 / STEP_MS as isize;
    let (around, _) = best_of(&mut (-limit..=limit).step_by(coarse as usize));
    let (best_shift, best) =
        best_of(&mut ((around - coarse).max(-limit)..=(around + coarse).min(limit)));
    // Only move when it explains clearly more of the speech.
    if best_shift != 0 && best * 10 > unshifted * 11 + speech.len() / 20 {
        best_shift as i64 * STEP_MS
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shaped like a Teams export: ids, out-of-order and overlapping cues,
    /// and text over two lines.
    const TEAMS: &str = "WEBVTT\r\n\r\n\
64cfbeaf-cc32-43ff-b0fb-bae7d4d3d205/12-0\r\n\
00:00:18.620 --> 00:00:24.620\r\n\
<v Spider Man>With the reservation setting,\r\n\
changing it to manual, Automatic.</v>\r\n\r\n\
64cfbeaf-cc32-43ff-b0fb-bae7d4d3d205/11-0\r\n\
00:00:25.180 --> 00:00:25.580\r\n\
<v Peter Parker>Yeah.</v>\r\n\r\n\
64cfbeaf-cc32-43ff-b0fb-bae7d4d3d205/25-0\r\n\
00:01:04.380 --> 00:01:07.820\r\n\
<v Spider Man>for that quantity of the item. Yeah.</v>\r\n\r\n\
64cfbeaf-cc32-43ff-b0fb-bae7d4d3d205/24-0\r\n\
00:01:04.380 --> 00:01:05.180\r\n\
<v Peter Parker>Automatic.</v>\r\n";

    #[test]
    fn reads_a_teams_transcript() {
        let cues = parse(TEAMS).unwrap();
        let rows: Vec<_> = cues
            .iter()
            .map(|c| (c.start_ms, c.end_ms, c.name.as_str()))
            .collect();
        assert_eq!(
            rows,
            vec![
                (18_620, 24_620, "Spider Man"),
                (25_180, 25_580, "Peter Parker"),
                (64_380, 65_180, "Peter Parker"),
                (64_380, 67_820, "Spider Man"),
            ]
        );
        let who = speaker_turns(&cues);
        assert_eq!(who.names.get(&1).map(String::as_str), Some("Spider Man"));
        assert_eq!(who.names.get(&2).map(String::as_str), Some("Peter Parker"));
        assert!(who.align);
    }

    #[test]
    fn reads_other_vtt_styles() {
        let vtt = "\u{feff}WEBVTT\n\n1\n01:02.5 --> 01:04,25 align:start\nDana: Hello there\n\n\
2\n00:01:05.000 --> 00:01:06.000\n<v.loud Sam Lee>Hi</v>\n\nNOTE no speaker\n\n\
00:01:07.000 --> 00:01:08.000\njust words\n";
        let cues = parse(vtt).unwrap();
        assert_eq!(
            cues,
            vec![
                TranscriptCue {
                    start_ms: 62_500,
                    end_ms: 64_250,
                    name: "Dana".into()
                },
                TranscriptCue {
                    start_ms: 65_000,
                    end_ms: 66_000,
                    name: "Sam Lee".into()
                },
            ]
        );
    }

    #[test]
    fn rejects_files_that_are_not_transcripts() {
        assert!(parse("hello").is_err());
        assert!(parse("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nno names\n").is_err());
    }

    fn piece(t0_ms: i64, t1_ms: i64) -> TimedText {
        TimedText {
            t0_ms,
            t1_ms,
            text: " w".into(),
        }
    }

    /// Bursts of speech at irregular times, so only one offset fits.
    fn bursts() -> Vec<(i64, i64)> {
        vec![
            (1_000, 3_000),
            (4_500, 9_000),
            (11_000, 11_800),
            (15_000, 21_000),
            (24_000, 25_500),
            (30_000, 38_000),
        ]
    }

    #[test]
    fn finds_how_far_the_transcript_clock_is_off() {
        let pieces: Vec<_> = bursts()
            .iter()
            .map(|&(a, b)| piece(a + 42_000, b + 42_000))
            .collect();
        let turns: Vec<_> = bursts()
            .iter()
            .map(|&(a, b)| Turn {
                t0_ms: a,
                t1_ms: b,
                speaker: 1,
            })
            .collect();
        assert_eq!(best_offset(&pieces, &turns), 42_000);
    }

    #[test]
    fn keeps_clocks_that_already_agree() {
        let pieces: Vec<_> = bursts().iter().map(|&(a, b)| piece(a, b)).collect();
        let turns: Vec<_> = bursts()
            .iter()
            .map(|&(a, b)| Turn {
                t0_ms: a,
                t1_ms: b,
                speaker: 1,
            })
            .collect();
        assert_eq!(best_offset(&pieces, &turns), 0);
    }
}
