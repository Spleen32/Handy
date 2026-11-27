import React from "react";
import { useTranslation } from "react-i18next";
import { open } from "@tauri-apps/plugin-dialog";
import { FileText, X } from "lucide-react";
import { commands, type HistoryEntry } from "@/bindings";
import { notify } from "@/stores/noticeStore";

/**
 * For a file entry: attach a meeting transcript (a Teams .vtt) whose
 * speakers, by name, label this transcript; or show and remove the one
 * attached. Either way the entry is transcribed again.
 */
export const MeetingTranscript: React.FC<{ entry: HistoryEntry }> = ({
  entry,
}) => {
  const { t } = useTranslation();

  const attach = async () => {
    const selected = await open({
      multiple: false,
      directory: false,
      filters: [
        {
          name: t("settings.history.meetingTranscript.files"),
          extensions: ["vtt"],
        },
      ],
    });
    if (!selected || Array.isArray(selected)) return;
    const result = await commands.attachMeetingTranscript(entry.id, selected);
    if (result.status === "error") {
      notify({
        title: t("settings.history.meetingTranscript.attachError"),
        detail: result.error,
      });
    }
  };

  const detach = async () => {
    const result = await commands.detachMeetingTranscript(entry.id);
    if (result.status === "error") {
      notify({ title: result.error });
    }
  };

  if (entry.meeting_transcript_name) {
    return (
      <div className="flex items-center gap-1 text-xs text-ink-3 min-w-0">
        <FileText width={14} height={14} className="shrink-0" />
        <span className="truncate" title={entry.meeting_transcript_name}>
          {t("settings.history.meetingTranscript.using", {
            name: entry.meeting_transcript_name,
          })}
        </span>
        <button
          type="button"
          onClick={() => void detach()}
          title={t("settings.history.meetingTranscript.remove")}
          aria-label={t("settings.history.meetingTranscript.remove")}
          className="grid size-[20px] shrink-0 cursor-pointer place-items-center rounded-[6px] hover:bg-line hover:text-text"
        >
          <X width={13} height={13} />
        </button>
      </div>
    );
  }

  return (
    <button
      type="button"
      onClick={() => void attach()}
      title={t("settings.history.meetingTranscript.hint")}
      className="flex items-center gap-1 text-xs font-medium text-ink-3 hover:text-logo-primary cursor-pointer"
    >
      <FileText width={14} height={14} />
      {t("settings.history.meetingTranscript.add")}
    </button>
  );
};
