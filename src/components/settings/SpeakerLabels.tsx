import React, { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { listen } from "@tauri-apps/api/event";
import { commands } from "@/bindings";
import { useModelStore } from "@/stores/modelStore";
import { SettingContainer } from "../ui/SettingContainer";
import { Switch } from "../ui/Switch";
import { ProgressRing } from "../shared/ProgressRing";
import { useSettings } from "../../hooks/useSettings";

/** Download id of the speaker model (`DIARIZER_ID` in Rust). */
export const DIARIZER_ID = "speaker-diarizer";

interface SpeakerLabelsProps {
  descriptionMode?: "tooltip" | "inline";
  grouped?: boolean;
}

/** Turns speaker labels on for file transcripts, downloading the speaker model on first use. */
export const SpeakerLabels: React.FC<SpeakerLabelsProps> = ({
  descriptionMode = "tooltip",
  grouped = false,
}) => {
  const { t } = useTranslation();
  const { getSetting, updateSetting, isUpdating } = useSettings();
  const enabled = getSetting("speaker_labels") ?? false;
  const [downloaded, setDownloaded] = useState<boolean | null>(null);
  const [starting, setStarting] = useState(false);
  const progress = useModelStore(
    (state) => state.downloadProgress[DIARIZER_ID],
  );

  const refresh = useCallback(
    () => commands.isDiarizerDownloaded().then(setDownloaded),
    [],
  );

  useEffect(() => {
    refresh();
    const unlisten = listen("model-download-complete", refresh);
    return () => {
      unlisten.then((stop) => stop());
    };
  }, [refresh]);

  const onChange = async (on: boolean) => {
    await updateSetting("speaker_labels", on);
    if (on && !downloaded) {
      setStarting(true);
      try {
        // Failure notices come from the model store's download-failed listener.
        await commands.downloadDiarizer();
      } finally {
        setStarting(false);
      }
      await refresh();
    }
  };

  const downloading = starting || progress !== undefined;
  const percent = Math.round(progress?.percentage ?? 0);

  return (
    <SettingContainer
      title={t("settings.advanced.speakerLabels.title")}
      description={t("settings.advanced.speakerLabels.description")}
      descriptionMode={descriptionMode}
      grouped={grouped}
    >
      <span className="flex items-center gap-2">
        {enabled && downloading && (
          <span
            role="status"
            className="flex items-center gap-1.5 text-xs tabular-nums whitespace-nowrap text-ink-3"
          >
            <ProgressRing size={14} value={percent / 100} />
            {percent}%
          </span>
        )}
        {enabled && !downloading && downloaded === false && (
          <span className="text-xs whitespace-nowrap text-ink-3">
            {t("settings.advanced.speakerLabels.notDownloaded")}
          </span>
        )}
        <Switch
          checked={enabled}
          onChange={onChange}
          disabled={isUpdating("speaker_labels")}
          ariaLabel={t("settings.advanced.speakerLabels.title")}
        />
      </span>
    </SettingContainer>
  );
};
