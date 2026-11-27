import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { Users } from "lucide-react";
import { commands, type HistoryEntry } from "@/bindings";
import { notify } from "@/stores/noticeStore";

interface SpeakerNameInputProps {
  entryId: number;
  speaker: number;
  name: string;
}

/** One speaker's name; saved when the field loses focus or on Enter. */
const SpeakerNameInput: React.FC<SpeakerNameInputProps> = ({
  entryId,
  speaker,
  name,
}) => {
  const { t } = useTranslation();
  const [value, setValue] = useState(name);
  const fallback = t("settings.history.speakers.defaultName", {
    number: speaker,
  });

  // Follow a rename that came from elsewhere.
  useEffect(() => setValue(name), [name]);

  const save = async () => {
    if (value.trim() === name.trim()) return;
    const result = await commands.renameHistorySpeaker(entryId, speaker, value);
    if (result.status === "error") {
      setValue(name);
      notify({ title: t("settings.history.speakers.renameError") });
    }
  };

  return (
    <input
      type="text"
      value={value}
      placeholder={fallback}
      aria-label={t("settings.history.speakers.rename", { name: fallback })}
      title={t("settings.history.speakers.rename", { name: fallback })}
      onChange={(e) => setValue(e.target.value)}
      onBlur={() => void save()}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
        if (e.key === "Escape") {
          setValue(name);
          e.currentTarget.blur();
        }
      }}
      className="w-32 rounded-md border border-line bg-transparent px-2 py-0.5 text-xs text-text placeholder:text-ink-3 focus:outline-none focus:border-logo-primary"
    />
  );
};

/** The speakers of a speaker-labelled transcript, each renamable. */
export const SpeakerNames: React.FC<{ entry: HistoryEntry }> = ({ entry }) => {
  const { t } = useTranslation();
  const lines = entry.speaker_lines ?? [];
  if (lines.length === 0) return null;
  const speakers = [...new Set(lines.map((line) => line.speaker))].sort(
    (a, b) => a - b,
  );
  const names = entry.speaker_names ?? {};

  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="flex items-center gap-1 text-xs text-ink-3">
        <Users width={14} height={14} />
        {t("settings.history.speakers.label")}
      </span>
      {speakers.map((speaker) => (
        <SpeakerNameInput
          key={speaker}
          entryId={entry.id}
          speaker={speaker}
          name={names[speaker] ?? ""}
        />
      ))}
    </div>
  );
};
